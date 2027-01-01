"""The small heads behind Springbok's features, in float on the CPU: lane lines, road edges, meta, desire_pred, pose, calibration.

They see one vector, the mean of the features over the 32 places: 3.6 M multiplications, 3 ms, while the GPU runs the policy.
In int8 on the DSP they lost most of their accuracy.
"""
import numpy as np

HEADS = ('lane_lines', 'lane_lines_prob', 'road_edges', 'meta', 'desire_pred', 'pose', 'wide_from_device_euler', 'road_transform')  # in the model's order


def gelu(x: np.ndarray) -> np.ndarray:
  """the tanh form, as in the model"""
  return .5 * x * (1 + np.tanh(np.float32(.7978845608) * (x + np.float32(.044715) * x * x * x)))


class VisionHeads:
  def __init__(self, arrays: dict[str, np.ndarray]):
    self.w = {k.removeprefix('heads.'): np.array(v) for k, v in arrays.items() if k.startswith('heads.')}

  def _mlp(self, name: str, x: np.ndarray) -> np.ndarray:
    w = self.w
    y = x - x.mean()
    y = y / np.sqrt(np.square(y).mean() + 1e-5) * w[f'{name}.norm.weight'] + w[f'{name}.norm.bias']
    return x + w[f'{name}.c_proj.weight'] @ gelu(w[f'{name}.c_fc.weight'] @ y)

  def _final(self, name: str, x: np.ndarray) -> np.ndarray:
    return (self.w[f'{name}.weight'] @ x + self.w[f'{name}.bias'])[None]

  def __call__(self, features: np.ndarray) -> dict[str, np.ndarray]:
    """[32, 512] float32, -> the slices of the model's output before the parser, [1, n]"""
    x = self._mlp('mlp2', self._mlp('mlp1', features.reshape(32, 512).mean(0)))
    return {name: self._final('pose', self._mlp('pose_mlp', x)) * self.w['pose.scale'] if name == 'pose' else self._final(name, x) for name in HEADS}
