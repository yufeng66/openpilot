#!/usr/bin/env python3
# simple pandad wrapper that updates the panda first
import os
import usb1
import time
import signal
import subprocess
from pathlib import Path

from panda import Panda, PandaDFU, PandaProtocolMismatch, McuType, FW_PATH
from openpilot.common.basedir import BASEDIR
from openpilot.common.params import Params
from openpilot.common.hardware import HARDWARE
from openpilot.common.swaglog import cloudlog

from openpilot.sunnypilot.selfdrive.pandad.rivian_long_flasher import flash_rivian_long


def get_expected_signature(mcu_type: McuType) -> bytes:
  fn = os.path.join(FW_PATH, mcu_type.config.app_fn)
  return Panda.get_signature_from_firmware(fn)

def wait_for_internal_panda(timeout: float = 15.) -> bool:
  # the comma three's internal panda is on USB, it needs some time to show up again after a reset
  if HARDWARE.get_device_type() != "tici":
    return True

  usb = Path("/sys/bus/usb/devices/1-1.2")  # the internal panda's port
  deadline = time.monotonic() + timeout
  while True:
    try:
      vid = int((usb / "idVendor").read_text(), 16)
      pid = int((usb / "idProduct").read_text(), 16)
      bus = int((usb / "busnum").read_text())
      dev = int((usb / "devnum").read_text())
      supported = (vid in Panda.USB_VIDS and pid in Panda.USB_PIDS) or (vid, pid) == (0x0483, 0xdf11)  # or in DFU mode
      if supported and os.access(f"/dev/bus/usb/{bus:03d}/{dev:03d}", os.R_OK | os.W_OK):
        return True
    except (OSError, ValueError):
      pass  # not there yet
    if time.monotonic() >= deadline:
      cloudlog.warning("internal panda not found on USB")
      return False
    time.sleep(0.01)

def recover_internal_bootstub(panda: Panda, panda_serial: str) -> None:
  # the chip type is read from the panda, so get the DFU serial before it goes away
  dfu_serial = panda.get_dfu_serial()
  panda.close()

  HARDWARE.recover_internal_panda()
  if not Panda.wait_for_dfu(dfu_serial, timeout=15):
    raise RuntimeError("internal panda did not enter DFU mode")
  with PandaDFU(dfu_serial) as dfu:
    dfu.recover()

  if not Panda.wait_for_panda(panda_serial, timeout=15):
    raise RuntimeError("internal panda did not come back after flashing the bootstub")
  panda.reconnect()
  panda.flash()

def flash_panda(panda_serial: str):
  panda = Panda(panda_serial)

  # skip flashing if the detected panda is not supported
  if panda.get_type() not in Panda.SUPPORTED_DEVICES:
    cloudlog.warning(f"Panda {panda_serial} is not supported (hw_type: {panda.get_type()}), skipping flash...")
    panda.close()
    return

  fw_signature = get_expected_signature(panda.get_mcu_type())
  internal_panda = panda.is_internal()

  panda_version = "bootstub" if panda.bootstub else panda.get_version()
  panda_signature = b"" if panda.bootstub else panda.get_signature()
  cloudlog.warning(f"Panda {panda_serial} connected, version: {panda_version}, signature {panda_signature.hex()[:16]}, expected {fw_signature.hex()[:16]}")

  if panda.bootstub or panda_signature != fw_signature:
    cloudlog.info("Panda firmware out of date, update required")
    panda.flash()
    cloudlog.info("Done flashing")

  if panda.bootstub:
    bootstub_version = panda.get_version()
    cloudlog.info(f"Flashed firmware not booting, flashing development bootloader. {bootstub_version=}, {internal_panda=}")
    if internal_panda:
      recover_internal_bootstub(panda, panda_serial)
    else:
      panda.recover()
    cloudlog.info("Done flashing bootstub")

  if panda.bootstub:
    cloudlog.info("Panda still not booting, exiting")
    raise AssertionError

  panda_signature = panda.get_signature()
  if panda_signature != fw_signature:
    cloudlog.info("Version mismatch after flashing, exiting")
    raise AssertionError

  panda.close()


def check_panda_support(panda_serials: list[str]) -> list[str]:
  spi_serials = set(Panda.spi_list())
  for serial in panda_serials:
    if serial in spi_serials:
      return [serial]

  for serial in panda_serials:
    panda = Panda(serial)
    is_internal = panda.is_internal()
    panda.close()
    if is_internal:
      return [serial]

  return []


def main() -> None:
  # signal pandad to close the relay and exit
  def signal_handler(signum, frame):
    cloudlog.info(f"Caught signal {signum}, exiting")
    nonlocal do_exit
    do_exit = True
    if process is not None:
      process.send_signal(signal.SIGINT)

  process = None
  do_exit = False
  signal.signal(signal.SIGINT, signal_handler)

  # check health for lost heartbeat
  try:
    for s in Panda.list():
      with Panda(s) as p:
        health = p.health()
        if p.is_internal() and health["heartbeat_lost"]:
          Params().put_bool("PandaHeartbeatLost", True, block=True)
          cloudlog.event("heartbeat lost", deviceState=health)
  except Exception:
    cloudlog.exception("pandad.uncaught_exception")

  count = 0
  failed_searches = 0  # attempts in a row that found no internal panda
  while not do_exit:
    try:
      cloudlog.event("pandad.flash_and_connect", count=count)
      if HARDWARE.get_device_type() == "tici":
        # a plain reset is enough after a lost USB connection, flash the bootstub only if that keeps failing
        recover = failed_searches >= 3
      else:
        recover = (count % 2) == 1
      if recover:
        HARDWARE.recover_internal_panda()
      else:
        HARDWARE.reset_internal_panda()
      count += 1
      failed_searches = 0 if recover else (failed_searches + 1)
      wait_for_internal_panda()

      # Flash all Pandas in DFU mode
      for serial in PandaDFU.list():
        cloudlog.info(f"Panda in DFU mode found, flashing recovery {serial}")
        PandaDFU(serial).recover()
        time.sleep(1)
        wait_for_internal_panda()

      panda_serials = Panda.list()
      if len(panda_serials):
        # custom flasher for xnor's Rivian Longitudinal Upgrade Kit
        flash_rivian_long(panda_serials)
        # find the internal supported panda (e.g. skip external Black Panda)
        panda_serials = check_panda_support(panda_serials)

        assert len(panda_serials) == 1
        failed_searches = 0
        cloudlog.info(f"{len(panda_serials)} panda found, connecting - {panda_serials}")
        flash_panda(panda_serials[0])

        # run real pandad
        os.environ['MANAGER_DAEMON'] = 'pandad'
        # on USB there can also be an external panda, so tell pandad which one to use
        args = panda_serials if HARDWARE.get_device_type() == "tici" else []
        process = subprocess.Popen(["./pandad", *args], cwd=os.path.join(BASEDIR, "openpilot/selfdrive/pandad"))
        process.wait()
    # TODO: wrap all panda exceptions in a base panda exception
    except usb1.USBError:
      # a panda was disconnected while setting everything up. let's try again
      cloudlog.exception("Panda USB exception while setting up")
    except PandaProtocolMismatch:
      cloudlog.exception("pandad.protocol_mismatch")
    except Exception:
      cloudlog.exception("pandad.uncaught_exception")


if __name__ == "__main__":
  main()
