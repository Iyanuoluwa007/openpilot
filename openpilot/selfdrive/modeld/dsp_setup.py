"""Brings up the compute DSP (cDSP) of the comma four. AGNOS 21.1 and later neither boot it nor mount its firmware partition (agnos-builder #814).

setup() may be called any number of times. It returns what the process that opens the DSP needs, or raises DSPSetupError: it never waits without a limit.
"""
import importlib.util
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path
from typing import NamedTuple

from openpilot.common.basedir import BASEDIR
from openpilot.common.swaglog import cloudlog

BOOT_NODE = Path("/sys/kernel/boot_cdsp/boot")
SUBSYSTEMS = Path("/sys/bus/msm_subsys/devices")
SERIAL = Path("/sys/devices/soc0/serial_number")
SHELL = "cdsp/fastrpc_shell_3"  # the program of a user process on the DSP; the host hands it over
STOCK_DSP_DIR = Path("/dsp")
MOUNT_DIR = Path("/tmp/dsp_firmware")
SIGNATURE_DIR = Path("/data/dsp_signature")


class DSPSetupError(Exception):
  pass


class DSPSetup(NamedTuple):
  shell: Path          # fastrpc_shell_3
  signature_dir: Path  # the DSP asks for testsig-0x<serial>.so by a relative name: the process that opens it has to run here


def _sudo(*cmd: str) -> None:
  r = subprocess.run(["sudo", "-n", *cmd], capture_output=True, text=True, timeout=10)
  if r.returncode:
    raise DSPSetupError(f"{' '.join(cmd)}: {r.stderr.strip()}")


def cdsp_state() -> str:
  for d in SUBSYSTEMS.glob("*"):
    if (d / "name").read_text().strip() == "cdsp":
      return (d / "state").read_text().strip()
  raise DSPSetupError("the kernel has no cdsp subsystem")


def boot_cdsp(timeout: float = 10.) -> None:
  if cdsp_state() == "ONLINE":
    return
  try:
    BOOT_NODE.write_text("1")
  except PermissionError:
    _sudo("sh", "-c", f"echo 1 > {BOOT_NODE}")
  end = time.monotonic() + timeout
  while (state := cdsp_state()) != "ONLINE":
    if time.monotonic() > end:
      raise DSPSetupError(f"cDSP still {state} after {timeout:.0f} s")
    time.sleep(0.02)


def dsp_partitions() -> list[str]:
  """block devices with the DSP firmware, the one of the running slot first"""
  slot = "_b" if "androidboot.slot_suffix=_b" in Path("/proc/cmdline").read_text() else "_a"
  parts = {}
  for uevent in Path("/sys/class/block").glob("sd*/uevent"):
    for line in uevent.read_text().splitlines():
      if line.startswith("PARTNAME=dsp_"):
        parts[line.removeprefix("PARTNAME=dsp")] = f"/dev/{uevent.parent.name}"
  return [parts[s] for s in sorted(parts, key=lambda s: s != slot)]


def find_shell() -> Path:
  for d in (STOCK_DSP_DIR, MOUNT_DIR):
    if (d / SHELL).is_file():
      return d / SHELL
  MOUNT_DIR.mkdir(exist_ok=True)
  errors = []
  for dev in dsp_partitions():
    try:
      _sudo("mount", "-t", "ext4", "-o", "ro,noload,nosuid,nodev", dev, str(MOUNT_DIR))
      if (MOUNT_DIR / SHELL).is_file():
        return MOUNT_DIR / SHELL
      _sudo("umount", str(MOUNT_DIR))
      errors.append(f"{dev} has no {SHELL}")
    except DSPSetupError as e:
      errors.append(str(e))
  raise DSPSetupError(f"no DSP firmware: {errors or 'no partition dsp_a or dsp_b'}")


def signature_ok(path: Path) -> bool:
  """a whole 32-bit ELF file: all of its segments and section headers are there"""
  try:
    d = path.read_bytes()
    phoff, shoff, _, _, phsize, phnum, shsize, shnum = struct.unpack_from("<IIIHHHHH", d, 28)
    ends = [sum(struct.unpack_from("<I8xI", d, phoff + i * phsize + 4)) for i in range(phnum)]  # offset + size in the file
    return d[:5] == b"\x7fELF\x01" and phnum > 0 and len(d) >= max(*ends, shoff + shnum * shsize)
  except (OSError, struct.error):
    return False


def make_signature() -> Path:
  """The DSP loads unsigned code only with a test signature for its serial number. Without it a call hangs instead of failing."""
  serial = int(SERIAL.read_text())
  path = SIGNATURE_DIR / f"testsig-0x{serial:x}.so"
  if signature_ok(path):
    return path
  src = Path(BASEDIR) / "tinygrad_repo/extra/testsig/generate_testsig.py"
  spec = importlib.util.spec_from_file_location("generate_testsig", src)
  assert spec is not None and spec.loader is not None
  gen = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(gen)
  SIGNATURE_DIR.mkdir(parents=True, exist_ok=True)
  with tempfile.TemporaryDirectory(dir=SIGNATURE_DIR) as tmp:
    made = gen._sign(serial, tmp)
    with open(made, "rb+") as f:
      os.fsync(f.fileno())
    os.replace(made, path)
  if not signature_ok(path):
    raise DSPSetupError(f"no usable signature in {path}")
  return path


def setup() -> DSPSetup:
  t = time.monotonic()
  try:
    boot_cdsp()
    shell = find_shell()
    signature = make_signature()
  except DSPSetupError:
    raise
  except Exception as e:
    raise DSPSetupError(f"{type(e).__name__}: {e}") from e
  cloudlog.warning(f"DSP ready in {time.monotonic() - t:.2f} s: {shell}, {signature.name}")
  return DSPSetup(shell, signature.parent)
