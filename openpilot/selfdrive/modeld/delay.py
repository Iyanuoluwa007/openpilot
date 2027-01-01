"""Springbok's result is older than that of the small model (vision 86 ms, policy 27 ms) and comes at 10 Hz. Consumers expect 20 Hz and an image age of 50 ms.

Every result makes two modelV2 messages, 50 ms apart. message() is the only place that decides what is in them.
"""
import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.drive_helpers import get_curvature_from_plan
from openpilot.selfdrive.modeld.constants import ModelConstants, Plan

T_IDXS = np.array(ModelConstants.T_IDXS)
X_IDXS = np.array(ModelConstants.X_IDXS)
STOCK_AGE = DT_MDL     # s, age of the image that the consumers of modelV2 are made for
MAX_AGE = 0.3          # s, a result that is older than this is not sent at all
MIN_SPEED = 1.0        # m/s, below it nothing is moved
MIN_LEAD_PROB = 0.5    # as radard


def _sample(y: np.ndarray, t: np.ndarray, slope_end: np.ndarray) -> np.ndarray:
  """y(t) between the points of the plan; behind the last one it goes on with slope_end"""
  out = np.stack([np.interp(t, T_IDXS, y[:, i]) for i in range(y.shape[1])], axis=1)
  return out + np.maximum(t - T_IDXS[-1], 0.)[:, None] * slope_end


def move(outputs: dict[str, np.ndarray], s: float, v_ego: float) -> dict[str, np.ndarray]:
  """The parsed outputs as they would look s seconds later if the car follows the plan and every lead keeps its acceleration. Standing still: unchanged.
  Positions are in the car's frame at the time of the image, velocities, accelerations and rates in its frame at each time of the plan."""
  plan = outputs['plan'][0]
  if s <= 0. or v_ego < MIN_SPEED or plan[0, Plan.VELOCITY][0] < MIN_SPEED or not np.isfinite(plan).all():
    return outputs
  out = dict(outputs)
  t = T_IDXS + s
  zero = np.zeros(3)
  pos = _sample(plan[:, Plan.POSITION], t, plan[-1, Plan.VELOCITY] * np.array([1., 0., 0.]))
  euler = _sample(plan[:, Plan.T_FROM_CURRENT_EULER], t, zero)
  # the car at s; the plan does not start exactly at 0
  start = np.array([np.interp(s, T_IDXS, plan[:, i] - plan[0, i]) for i in (0, 1, 2)])
  yaw = np.interp(s, T_IDXS, plan[:, 11] - plan[0, 11])
  c, sn = np.cos(yaw), np.sin(yaw)

  def to_new_frame(x, y):
    dx, dy = x - start[0], y - start[1]
    return c * dx + sn * dy, -sn * dx + c * dy

  new = plan.copy()
  new[:, 0], new[:, 1] = to_new_frame(pos[:, 0], pos[:, 1])
  new[:, 2] = pos[:, 2] - start[2]
  new[:, Plan.VELOCITY] = _sample(plan[:, Plan.VELOCITY], t, zero)
  new[:, Plan.ACCELERATION] = _sample(plan[:, Plan.ACCELERATION], t, zero)
  new[:, Plan.T_FROM_CURRENT_EULER] = euler
  new[:, 11] -= yaw
  new[:, Plan.ORIENTATION_RATE] = _sample(plan[:, Plan.ORIENTATION_RATE], t, zero)
  out['plan'] = new[None]

  # lines at fixed distances, [1, n, 33, (y, z)]
  for name in ('lane_lines', 'road_edges'):
    lines = outputs[name].copy()
    for line in lines[0]:
      x, y = to_new_frame(X_IDXS, line[:, 0])
      if np.all(np.diff(x) > 0):
        line[:, 0] = np.interp(X_IDXS, x, y)
        line[:, 1] = np.interp(X_IDXS, x, line[:, 1])
    out[name] = lines

  # leads [1, 3, 6, (x, y, v, a)], lead i is the one in LEAD_T_OFFSETS[i] seconds
  lead = outputs['lead'].copy()
  for i, prob in enumerate(outputs['lead_prob'][0]):
    if prob > MIN_LEAD_PROB:
      x, y, v, a = lead[0, i].T
      ds = np.maximum(v * s + .5 * a * s**2, 0.)  # a braking lead stops, it does not go back
      # it follows the road: the direction is that of the plan at its distance
      way = np.interp(x, np.maximum.accumulate(plan[:, 0]), plan[:, 11])
      lead[0, i, :, 0], lead[0, i, :, 1] = to_new_frame(x + ds * np.cos(way), y + ds * np.sin(way))
      lead[0, i, :, 2] = np.maximum(v + a * s, np.minimum(v, 0.))
  out['lead'] = lead
  return out


def lateral_accel_from_plan(plan: np.ndarray, action_t: float, v_ego: float) -> float:
  """what the action head's first value means (lateral acceleration at action_t), from the plan"""
  curv = get_curvature_from_plan(plan[:, Plan.T_FROM_CURRENT_EULER][:, 2], plan[:, Plan.ORIENTATION_RATE][:, 2], ModelConstants.T_IDXS, v_ego, action_t)
  return float(curv) * max(2.5, v_ego)**2


def message(outputs: dict[str, np.ndarray], age: float, v_ego: float, lat_action_t: float, later: float) -> dict[str, np.ndarray]:
  """The outputs for one message. age: of the image when the message is sent; later: seconds since the first message of this result (0: this is the first);
  lat_action_t: the lateral action_t the model was asked for. The action itself is for the time of the first message, its acceleration stays:
  neither the action head nor the plan knows how it changes within 50 ms."""
  out = move(outputs, age - STOCK_AGE, v_ego)
  if later > 0. and v_ego >= MIN_SPEED:
    plan = outputs['plan'][0]
    action = outputs['action'].copy()
    action[0, 0] += lateral_accel_from_plan(plan, lat_action_t + later, v_ego) - lateral_accel_from_plan(plan, lat_action_t, v_ego)
    out = out | {'action': action}
  return out
