#!/usr/bin/env python3
# pandad.py with the comma three's USB panda, without a device
import shutil
import signal
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from panda import McuType, Panda
from openpilot.common.basedir import BASEDIR
from openpilot.selfdrive.pandad import pandad


class TestPandadTici(unittest.TestCase):
  def test_expected_signature(self):
    with patch.object(Panda, "get_signature_from_firmware", side_effect=lambda fn: fn):
      self.assertTrue(pandad.get_expected_signature(McuType.F4).endswith("/panda.bin.signed"))
      self.assertTrue(pandad.get_expected_signature(McuType.H7).endswith("/panda_h7.bin.signed"))

  def test_bootstub_recovery_order(self):
    # after the reset into DFU mode the handle is dead, the serial has to be read before
    calls = MagicMock()
    panda = calls.panda
    panda.get_type.return_value = Panda.HW_TYPE_DOS
    panda.get_mcu_type.return_value = McuType.F4
    panda.is_internal.return_value = True
    panda.get_signature.return_value = b"new"
    panda.get_dfu_serial.return_value = "dfu"
    panda.bootstub = True

    def flash():
      panda.bootstub = panda.flash.call_count < 2  # boots after the second flash
    panda.flash.side_effect = flash

    calls.Panda.return_value = panda
    calls.Panda.SUPPORTED_DEVICES = Panda.SUPPORTED_DEVICES
    calls.Panda.get_signature_from_firmware.return_value = b"new"
    with patch.object(pandad, "Panda", calls.Panda), patch.object(pandad, "PandaDFU", calls.PandaDFU), \
         patch.object(pandad, "HARDWARE", calls.HARDWARE):
      pandad.flash_panda("serial")

    names = [c[0] for c in calls.mock_calls]
    order = ["panda.get_dfu_serial", "panda.close", "HARDWARE.recover_internal_panda", "Panda.wait_for_dfu",
             "PandaDFU().__enter__().recover", "Panda.wait_for_panda", "panda.reconnect"]
    self.assertEqual([n for n in names if n in order][:len(order)], order)
    self.assertEqual(panda.flash.call_count, 2)
    self.assertNotIn("panda.recover", names)

  def _resets(self, device_type, searches):
    # runs main() with the results of the searches, returns how the panda was reset before each of them
    handlers, resets, results = {}, [], iter(searches)

    def list_pandas():
      try:
        return next(results)
      except StopIteration:
        handlers[signal.SIGINT](signal.SIGINT, None)
        return []

    with patch.object(pandad, "HARDWARE") as hardware, patch.object(pandad, "Panda") as panda, patch.object(pandad, "PandaDFU") as dfu, \
         patch.object(pandad.signal, "signal", side_effect=handlers.__setitem__), patch.object(pandad.subprocess, "Popen") as popen, \
         patch.object(pandad, "flash_panda"), patch.object(pandad, "flash_rivian_long"), patch.object(pandad, "wait_for_internal_panda"), \
         patch.object(pandad, "check_panda_support", side_effect=lambda s: [x for x in s if x == "internal"]):
      hardware.get_device_type.return_value = device_type
      hardware.reset_internal_panda.side_effect = lambda: resets.append("reset")
      hardware.recover_internal_panda.side_effect = lambda: resets.append("dfu")
      panda.list.side_effect = lambda: [] if not resets else list_pandas()  # nothing for the heartbeat check
      dfu.list.return_value = []
      pandad.main()
    return resets[:len(searches)], popen

  def test_restart_rule(self):
    found, none, external = ["internal"], [], ["external"]
    # DFU only after three searches in a row without the internal panda
    resets, _ = self._resets("tici", [none, external, none, none, none, none, none, none])
    self.assertEqual(resets, ["reset"] * 3 + ["dfu"] + ["reset"] * 3 + ["dfu"])
    # a run of pandad starts the count again
    resets, popen = self._resets("tici", [found, found, none, none, found, none, none, none, found, found])
    self.assertEqual(resets, ["reset"] * 8 + ["dfu", "reset"])
    self.assertEqual(popen.call_args.args[0], ["./pandad", "internal"])
    # the other devices alternate
    resets, popen = self._resets("mici", [found, none, none, found])
    self.assertEqual(resets, ["reset", "dfu"] * 2)
    self.assertEqual(popen.call_args.args[0], ["./pandad"])

  def test_native_power_monitor(self):
    compiler = shutil.which("clang++") or shutil.which("g++")
    if compiler is None:
      self.skipTest("C++ compiler unavailable")
    with tempfile.TemporaryDirectory() as d:
      root = Path(d)
      # the real header, reading a fake hwmon folder
      header = (Path(BASEDIR) / "openpilot/common/hardware/comma/hardware.h").read_text()
      self.assertIn("/sys/class/hwmon/", header)
      (root / "hardware.h").write_text(header.replace("/sys/class/hwmon/", f"{d}/"))
      stub = root / "openpilot/cereal/gen/cpp/log.capnp.h"
      stub.parent.mkdir(parents=True)
      stub.write_text("#pragma once\nnamespace cereal { struct InitData { enum class DeviceType { UNKNOWN, TICI, PC, TIZI, MICI }; }; }\n")
      (root / "main.cc").write_text('''#include <cstdio>
#include "hardware.h"
void cloudlog_e(int, const char *, int, const char *, const char *, ...) {}
int main() { printf("%d %d", HardwareComma::get_voltage(), HardwareComma::get_current()); }
''')
      subprocess.run([compiler, "-std=gnu++17", "-I", d, "-I", f"{BASEDIR}/openpilot", str(root / "main.cc"),
                      f"{BASEDIR}/openpilot/common/util.cc", "-o", str(root / "power"), "-lpthread"], check=True, capture_output=True)

      def read():
        return subprocess.check_output([str(root / "power")], text=True)

      self.assertEqual(read(), "0 0")  # no sensor at all
      for i, name, voltage in ((1, "other", 12100), (4, "ina231", 12600)):
        hwmon = root / f"hwmon{i}"
        hwmon.mkdir()
        (hwmon / "name").write_text(name + "\n")
        (hwmon / "in1_input").write_text(f"{voltage}\n")
        (hwmon / "curr1_input").write_text("450\n")
        self.assertEqual(read(), f"{voltage} 450")

  def test_wait_for_internal_panda(self):
    with tempfile.TemporaryDirectory() as d, patch.object(pandad, "Path", return_value=Path(d)), \
         patch.object(pandad, "HARDWARE") as hardware, patch.object(pandad.os, "access", return_value=True) as access:
      hardware.get_device_type.return_value = "tici"
      self.assertFalse(pandad.wait_for_internal_panda(timeout=0.05))
      for name, value in {"idVendor": "3801\n", "idProduct": "ddcc\n", "busnum": "1\n", "devnum": "7\n"}.items():
        (Path(d) / name).write_text(value)
      self.assertTrue(pandad.wait_for_internal_panda(timeout=0))
      access.assert_called_once_with("/dev/bus/usb/001/007", pandad.os.R_OK | pandad.os.W_OK)
      (Path(d) / "idVendor").write_text("0483\n")
      self.assertFalse(pandad.wait_for_internal_panda(timeout=0))
      (Path(d) / "idProduct").write_text("df11\n")
      self.assertTrue(pandad.wait_for_internal_panda(timeout=0))

      # the other devices don't wait
      hardware.get_device_type.return_value = "mici"
      (Path(d) / "idVendor").unlink()
      self.assertTrue(pandad.wait_for_internal_panda(timeout=0))


if __name__ == "__main__":
  unittest.main()
