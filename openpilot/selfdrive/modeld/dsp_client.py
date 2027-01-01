"""Host side of the DSP program in models/springbok_vision_dsp.safetensors: set up once, map every large buffer once, then one FastRPC call per run."""
import ctypes
import os
import time
from pathlib import Path

import numpy as np
from tinygrad.device import BufferSpec, Compiled
from tinygrad.helpers import mv_address, round_up
from tinygrad.runtime import ops_dsp
from tinygrad.runtime.autogen import libc, qcom_dsp as q

OK = 0x600DF00D
ERRORS = {0: "no answer", 1: "bad arguments", 2: "VTCM is taken by another process", 3: "out of memory", 4: "cannot map a buffer", 5: "bad program header",
          6: "bad op record", 7: "bad task", 8: "bad prefetch command", 9: "constants refused", 10: "cannot create threads", 11: "not set up", 12: "bad slot",
          13: "bad inputs", 14: "busy"}
INVOKE = (3 << 30) | (ctypes.sizeof(q.struct_fastrpc_ioctl_invoke_attrs) << 16) | (ord('R') << 8) | 7


class DSPError(RuntimeError):
  pass


class DSP(ops_dsp.DSPDevice):
  """tinygrad's DSP device, but the shell may be anywhere (stock: /dsp, which AGNOS 21.1 does not mount)"""
  def __init__(self, shell: Path):
    self.ion_fd = os.open('/dev/ion', os.O_RDONLY)
    Compiled.__init__(self, "DSP", ops_dsp.DSPAllocator(self), ops_dsp.DSPProgram)
    data = memoryview(bytearray(shell.read_bytes()))
    self.shell_buf = self.allocator.alloc(round_up(data.nbytes, 0x1000), BufferSpec(nolru=True)).buf
    ctypes.memmove(self.shell_buf.va_addr, mv_address(data), data.nbytes)
    self.init_dsp()
    ops_dsp.RPCListener(self).start()


class Call:
  """a FastRPC with fixed argument buffers"""
  _libc = ctypes.CDLL(None, use_errno=True)

  def __init__(self, rpc_fd: int, handle: int, ins: list[np.ndarray], outs: list[np.ndarray], fds: tuple[int, ...] = (), method: int = 2):
    bufs, n = [*ins, *outs], len(ins) + len(outs) + len(fds)
    pra = (q.union_remote_arg * n)()
    fd_arr = (ctypes.c_int32 * n)(*[-1] * len(bufs), *fds)
    attrs = (ctypes.c_uint32 * n)(*[0] * len(bufs), *[1] * len(fds))
    for i, b in enumerate(bufs):
      pra[i].buf.pv, pra[i].buf.len = ctypes.c_void_p(b.ctypes.data), b.nbytes
    inv = q.struct_fastrpc_ioctl_invoke(handle=handle, sc=(method << 24) | (len(ins) << 16) | (len(outs) << 8) | len(fds), pra=pra)
    self.fd, self.arg = rpc_fd, q.struct_fastrpc_ioctl_invoke_attrs(inv=inv, fds=fd_arr, attrs=attrs)
    self.keep = (bufs, pra, fd_arr, attrs)
    self.full, self.old = (ctypes.c_ubyte * 128)(*[255] * 128), (ctypes.c_ubyte * 128)()

  def __call__(self) -> None:
    import fcntl
    # signals wait: the driver would finish an interrupted call later, into memory that may be gone
    self._libc.pthread_sigmask(0, self.full, self.old)
    try:
      fcntl.ioctl(self.fd, INVOKE, self.arg)
    finally:
      self._libc.pthread_sigmask(2, self.old, None)


class Model:
  def __init__(self, dev: DSP, lib: bytes, weights: np.ndarray, program: np.ndarray, nout: int):
    self.dev = dev
    dev.binded_lib, dev.binded_lib_off = lib, 0
    fp = np.frombuffer(b"file:///tinylib?entry&_modver=1.0&_dom=cdsp\0", np.uint8)
    ret, err = np.zeros(2, np.int32), np.zeros(255, np.uint8)
    Call(dev.rpc_fd, 0, [np.array([len(fp), 255], np.uint32), fp], [ret, err], method=0)()
    if ret[1] < 0:
      raise DSPError(f"cannot open the library: {bytes(err).split(bytes(1))[0].decode()}")
    self.h = int(ret[0]) & 0xffffffff
    self.st, self.hdr, self.inp, self.out = np.zeros(3, np.int32), np.zeros(6, np.int32), np.zeros(0, np.uint8), np.zeros(nout, np.uint8)
    self._run = Call(dev.rpc_fd, self.h, [self.hdr, self.inp], [self.st, self.out])
    self._setup(weights, program)

  def _do(self, call: Call, what: str) -> None:
    self.st[:] = 0, 0, -1
    call()
    if int(self.st[0]) != OK:
      raise DSPError(f"{what}: {ERRORS.get(int(self.st[0]), self.st[0])} (index {self.st[2]})")

  def _setup(self, *parts: np.ndarray) -> None:
    bufs = [self.alloc(x.size) for x in parts]
    try:
      for (_, m), x in zip(bufs, parts, strict=True):
        m[:x.size] = x
      ins = [np.array([0, *[x.size for x in parts]], np.int32), np.zeros(0, np.uint8)]
      call = Call(self.dev.rpc_fd, self.h, ins, [self.st], tuple(fd for fd, _ in bufs))
      end = time.monotonic() + 1
      while True:
        try:
          self._do(call, "setup")
          break
        except PermissionError:  # the driver refuses now and then right after a process with large weights was killed
          if time.monotonic() > end:
            raise
          time.sleep(.05)
    finally:
      for fd, m in bufs:  # both, or the memory and its place in the DSP's 32-bit address space stay taken
        libc.munmap(m.ctypes.data, m.size)
        os.close(fd)

  def alloc(self, n: int) -> tuple[int, np.ndarray]:
    """-> (ION fd, the memory)"""
    n = round_up(n, 4096)
    b = q.ION_IOC_ALLOC(self.dev.ion_fd, len=n, align=0x200, heap_id_mask=1 << q.ION_SYSTEM_HEAP_ID, flags=q.ION_FLAG_CACHED)
    fd = q.ION_IOC_SHARE(self.dev.ion_fd, handle=b.handle).fd
    q.ION_IOC_FREE(self.dev.ion_fd, handle=b.handle)
    return fd, np.ctypeslib.as_array((ctypes.c_uint8 * n).from_address(libc.mmap(0, n, 3, 1, fd, 0)))

  def map(self, slot: int, fd: int, n: int) -> None:
    self._do(Call(self.dev.rpc_fd, self.h, [np.array([1, slot, n], np.int32)], [self.st], (fd,)), "map")

  def run(self, *slots: int) -> int:
    """results in self.out; -> microseconds on the DSP"""
    self.hdr[0] = 2
    self.hdr[1:1 + len(slots)] = slots
    self._do(self._run, "run")
    return int(self.st[1])
