"""Springbok's vision on the DSP, in a process of its own: only the end of a process gives the DSP's memory and its VTCM back."""
import ctypes
import mmap
import multiprocessing
import os
import signal
import time
from typing import Any, NamedTuple

import numpy as np
from setproctitle import setproctitle

from openpilot.common.realtime import config_realtime_process
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.modeld.helpers import load_arrays

INPUT_SHAPE = (128, 256, 24)  # uint8, channels: narrow 0.2 s ago, narrow now, wide 0.2 s ago, wide now
INPUT_BYTES = 128 * 256 * 24
OUTPUT_BYTES = 32 * 512 * 2  # uint16
SLOTS = 4
READY_TIMEOUT = 20.
RUN_TIMEOUT = 0.5
PR_SET_PDEATHSIG = 1


class VisionError(Exception):
  pass


class VisionResult(NamedTuple):
  tag: Any              # what came with the image
  raw: np.ndarray       # [32, 512] uint16 with one scale and zero (Vision.scale, Vision.zero)
  features: np.ndarray  # the same in float32
  dsp_time: float


def _child(conn, parent: int, arrays: dict[str, np.ndarray], inputs: mmap.mmap, outputs: mmap.mmap) -> None:
  setproctitle("openpilot.selfdrive.modeld.dsp_vision")
  ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGKILL)
  signal.signal(signal.SIGINT, signal.SIG_IGN)
  if os.getppid() != parent:
    return
  try:
    from openpilot.selfdrive.modeld.dsp_client import DSP, Model
    from openpilot.selfdrive.modeld.dsp_setup import setup
    t = time.monotonic()
    s = setup()
    os.chdir(s.signature_dir)
    model = Model(DSP(s.shell), arrays["lib"].tobytes(), arrays["weights"], arrays["program"], OUTPUT_BYTES)
    fd, x = model.alloc(INPUT_BYTES)
    model.map(0, fd, len(x))
    # warm-up with a known answer: the first run is slower, and a wrong DSP must not drive
    x[:INPUT_BYTES] = arrays["test_input"]
    for _ in range(3):
      model.out[:] = 0
      model.run(0)
      if not np.array_equal(model.out, arrays["test_output"]):
        raise VisionError("the DSP computes a wrong result")
    config_realtime_process(6, 54)
    conn.send(time.monotonic() - t)

    src = [np.frombuffer(inputs, np.uint8, INPUT_BYTES, i * INPUT_BYTES) for i in range(SLOTS)]
    dst = [np.frombuffer(outputs, np.uint8, OUTPUT_BYTES, i * OUTPUT_BYTES) for i in range(SLOTS)]
    k = 0
    while True:
      slot, tag = conn.recv()
      while conn.poll():  # late: only the newest image counts
        slot, tag = conn.recv()
      x[:INPUT_BYTES] = src[slot]
      us = model.run(0)
      dst[k][:] = model.out
      conn.send((k, slot, tag, us * 1e-6))
      k = (k + 1) % SLOTS
  except EOFError:
    pass
  except BaseException as e:
    conn.send(f"{type(e).__name__}: {e}")


class Vision:
  """start() before this process opens a GPU or starts a thread: it forks. put() and get() may be called from two threads."""
  def __init__(self):
    self.arrays, meta = load_arrays('springbok_vision_dsp')
    assert meta["input"] == {"shape": list(INPUT_SHAPE), "dtype": "uint8"} and meta["output"]["shape"] == [1, 32, 512] and meta["output"]["dtype"] == "uint16"
    self.scale, self.zero = meta["output"]["scale"], meta["output"]["zero"]
    self._in = mmap.mmap(-1, SLOTS * INPUT_BYTES)
    self._out = mmap.mmap(-1, SLOTS * OUTPUT_BYTES)
    self.inputs = [np.frombuffer(self._in, np.uint8, INPUT_BYTES, k * INPUT_BYTES).reshape(INPUT_SHAPE) for k in range(SLOTS)]
    ctx = multiprocessing.get_context("fork")
    self.conn, self._child_conn = ctx.Pipe()
    self.proc = ctx.Process(target=self._run, args=(os.getpid(),), daemon=True)
    self.asked: float | None = None  # time of the oldest request without an answer
    self.slot = 0

  def _run(self, parent: int) -> None:
    self.conn.close()
    _child(self._child_conn, parent, self.arrays, self._in, self._out)
    os._exit(0)

  def start(self) -> None:
    self.started = time.monotonic()
    self.proc.start()
    self._child_conn.close()  # or the end of the child would go unnoticed

  def wait_ready(self) -> None:
    left = READY_TIMEOUT - (time.monotonic() - self.started)
    if not self.conn.poll(max(left, 0.)):
      raise VisionError(f"the DSP is not ready after {READY_TIMEOUT:.0f} s")
    cloudlog.warning(f"vision ready after {self._recv():.2f} s")

  def _recv(self):
    try:
      r = self.conn.recv()
    except (EOFError, ConnectionResetError) as e:
      raise VisionError("the vision process died") from e
    if isinstance(r, str):
      raise VisionError(r)
    return r

  def next_input(self) -> np.ndarray:
    """fill it, then put()"""
    return self.inputs[self.slot]

  def put(self, tag: Any) -> None:
    if self.asked is None:
      self.asked = time.monotonic()
    try:
      self.conn.send((self.slot, tag))
    except OSError as e:
      raise VisionError("the vision process died") from e
    self.slot = (self.slot + 1) % SLOTS

  def get(self, timeout: float) -> VisionResult | None:
    """None: nothing yet. Raises when the DSP does not answer"""
    if not self.conn.poll(timeout):
      if self.asked is not None and time.monotonic() - self.asked > RUN_TIMEOUT:
        raise VisionError(f"no answer from the DSP for {RUN_TIMEOUT} s")
      return None
    k, slot, tag, dt = self._recv()
    self.asked = None if (slot + 1) % SLOTS == self.slot else time.monotonic()  # another one may be waiting
    raw = np.ndarray((32, 512), np.uint16, self._out, k * OUTPUT_BYTES).copy()
    return VisionResult(tag, raw, (raw.astype(np.float32) - self.zero) * np.float32(self.scale), dt)

  def stop(self) -> None:
    self.proc.kill()
    self.proc.join(2)
