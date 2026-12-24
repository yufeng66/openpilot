"""The comma three's lines in the hardware layer. No device is needed."""
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, call, patch

from openpilot.common.hardware.comma import hardware
from openpilot.common.hardware.comma.amplifier import Amplifier

ROOT = Path(__file__).resolve().parents[5]


def fake_hardware(device: str) -> hardware.HardwareComma:
  hw = hardware.HardwareComma()
  hw.get_device_type = Mock(return_value=device)
  return hw


class TestTiciHardware(unittest.TestCase):
  def test_amplifier_settings(self):
    written = {}
    for model in ('tici', 'tizi'):
      amp = Amplifier()
      with patch.object(amp, 'set_configs', return_value=True) as set_configs:
        self.assertTrue(amp.initialize_configuration(model))
      written[model] = {(c.register, c.offset): c.value for c in set_configs.call_args.args[0]}
    # one speaker, on the right channel, with the equalizer
    self.assertNotIn((0x2B, 0), written['tici'])
    self.assertEqual([written['tici'][k] for k in ((0x2C, 0), (0x3E, 0), (0x49, 1))], [1, 0x1C, 1])
    self.assertEqual([written['tici'][(r, 0)] for r in (0x84, 0x85, 0xB4, 0xB5)], [0x27, 0x4F, 0x3A, 0x3B])
    self.assertEqual([written['tizi'][k] for k in ((0x2B, 0), (0x3E, 0), (0x49, 1))], [1, 0x17, 0])

  def test_amplifier_gets_device_type(self):
    hw = fake_hardware('tici')
    hw.__dict__['amplifier'] = Mock()
    with patch.object(hardware, 'sudo_write'), patch.object(hardware, 'affine_irq'):
      hw.set_power_save(False)
    hw.amplifier.initialize_configuration.assert_called_once_with('tici')

  def test_no_soc_infrared(self):
    with patch('builtins.open') as opened:
      fake_hardware('tici').set_ir_power(100)
    opened.assert_not_called()

  def test_panda_pauses(self):
    for device, reset, recover in (('tici', [1], [0.5, 0.5]), ('tizi', [0.01], [0.01, 0.01])):
      with patch.object(hardware, 'gpio_init'), patch.object(hardware, 'gpio_set'), patch.object(hardware.time, 'sleep') as sleep:
        fake_hardware(device).reset_internal_panda()
        self.assertEqual(sleep.call_args_list, [call(t) for t in reset])
        sleep.reset_mock()
        fake_hardware(device).recover_internal_panda()
        self.assertEqual(sleep.call_args_list, [call(t) for t in recover])

  def test_power_monitor_fallback(self):
    fallback = Path('/sys/class/hwmon/hwmon1')
    named = Path('/sys/class/hwmon/hwmon3')
    for device, found, expected in (('tici', None, fallback), ('tici', named, named), ('mici', None, None)):
      with patch.object(hardware, 'hwmon', return_value=found), patch.object(hardware, 'get_device_type', return_value=device):
        self.assertEqual(hardware.power_monitor(), expected)

  def test_native_device_type(self):
    compiler = shutil.which('clang++') or shutil.which('g++')
    if compiler is None:
      self.skipTest('C++ compiler unavailable')
    with tempfile.TemporaryDirectory() as d:
      root = Path(d)
      # the real header, reading a fake device model and writing to a fake LED folder
      header = (ROOT / 'openpilot/common/hardware/comma/hardware.h').read_text()
      for path, fake in (('/sys/firmware/devicetree/base/model', root / 'model'), ('/sys/class/leds/led:', root / 'led_')):
        self.assertIn(path, header)
        header = header.replace(path, str(fake))
      (root / 'hardware.h').write_text(header.replace('/brightness', ''))
      stub = root / 'openpilot/cereal/gen/cpp/log.capnp.h'
      stub.parent.mkdir(parents=True)
      stub.write_text('#pragma once\nnamespace cereal { struct InitData { enum class DeviceType { UNKNOWN, TICI, PC, TIZI, MICI }; }; }\n')
      (root / 'main.cc').write_text('''#include <fstream>
#include "hardware.h"
void cloudlog_e(int, const char *, int, const char *, const char *, ...) {}
int main() {
  using T = cereal::InitData::DeviceType;
  T type = HardwareComma::get_device_type();
  HardwareComma::set_ir_power(50);
  return type == T::TICI ? 10 : type == T::TIZI ? 11 : type == T::MICI ? 12 : 1;
}
''')
      artifact = root / 'device'
      r = subprocess.run([compiler, '-std=gnu++17', '-I', d, '-I', str(ROOT / 'openpilot'), str(root / 'main.cc'),
                          str(ROOT / 'openpilot/common/util.cc'), '-o', str(artifact), '-lpthread'], capture_output=True, text=True)
      self.assertEqual(r.returncode, 0, r.stderr)
      for model, code, infrared in (('tici', 10, False), ('tizi', 11, False), ('mici', 12, True)):
        (root / 'model').write_bytes(b'comma ' + model.encode() + b'\0')
        self.assertEqual(subprocess.run([str(artifact)]).returncode, code)
        self.assertEqual((root / 'led_torch_2').exists(), infrared)


if __name__ == '__main__':
  unittest.main()
