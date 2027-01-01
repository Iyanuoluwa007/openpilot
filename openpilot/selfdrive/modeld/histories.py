"""Springbok's history of images, addressed by camera frame instead of by run. (gpu_policy.py keeps the history of the features.)

The model was trained at 20 Hz with images 4 camera frames apart. A run on every 2nd camera frame sees exactly the same images as long as the frames keep
their parity, see next_frame().
"""
import numpy as np

FRAME_STEP = 2          # camera frames between two runs: 10 Hz
CONTEXT_STEP = 4        # camera frames between the two images the model sees: 0.2 s


def next_frame(last: int | None, newest: int) -> int | None:
  """The frame to run on: the newest one that keeps the parity of the context. None: nothing new yet."""
  if last is None or newest < last:  # start, or camerad restarted
    return newest
  f = last + (newest - last) // FRAME_STEP * FRAME_STEP
  return f if f > last else None


class ImageHistory:
  """The warped images of the last frames. A missing one is replaced by the next older one, before the start by zeros, as in the model's own queues."""
  def __init__(self):
    self.images: dict[int, np.ndarray] = {}  # [128, 256, 12 = narrow, wide]

  def put(self, frame: int, warped: np.ndarray) -> None:
    if self.images and frame <= max(self.images):
      self.images = {}  # never mix two clocks
    self.images = {f: x for f, x in self.images.items() if f > frame - 2 * CONTEXT_STEP}
    self.images[frame] = np.array(warped.reshape(12, 128, 256).transpose(1, 2, 0), order='C')

  def pack(self, x: np.ndarray) -> None:
    """-> vision's input [128, 256, 24 = narrow old, narrow new, wide old, wide new]"""
    newest = max(self.images)
    old = max((f for f in self.images if f <= newest - CONTEXT_STEP), default=None)
    six = np.dtype('V6')  # the 6 channels of a camera move as one item
    for i, f in enumerate((old, newest)):
      x.view(six)[..., i::2] = np.zeros((), dtype=six) if f is None else self.images[f].view(six)
