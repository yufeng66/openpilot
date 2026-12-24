"""Only a comma three may verify, flash or activate the image list of this branch. No device is needed."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import DEFAULT, Mock, patch

import requests

from openpilot.common.hardware.comma import agnos

ROOT = Path(__file__).resolve().parents[5]
MANIFEST = ROOT / 'openpilot/common/hardware/comma/agnos.json'

SUNNYPILOT_ABL = 'c8270604f6f868ba20c70e93d6829a8a52e2ccec0a648d195632b8002a59bb1c'
COMMA_ABL = '29fd7ed1c012e599420764840f9f11286d34dbff4adaf102a447f06d8c5e0b35'

# the comma three's bootloader files: hash and size
BOOTLOADER = {
  'xbl': ('effa23294138e2297b85a5b482a885184c437b5ab25d74f2a62d4fce4e68f63b', 3282256),
  'xbl_config': ('63d019efed684601f145ef37628e62c8da73f5053a8e51d7de09e72b8b11f97c', 98124),
  'abl': ('32a2174b5f764e95dfc54cf358ba01752943b1b3b90e626149c3da7d5f1830b6', 274432),
  'aop': ('21370172e590bd4ea907a558bcd6df20dc7a6c7d38b8e62fdde18f4a512ba9e9', 184364),
  'devcfg': ('d7d7e52963bbedbbf8a7e66847579ca106a0a729ce2cf60f4b8d8ea4b535d620', 40336),
}


class TestTiciAgnos(unittest.TestCase):
  def setUp(self):
    tmp = tempfile.TemporaryDirectory()
    self.addCleanup(tmp.cleanup)
    self.dir = Path(tmp.name)
    self.logger = Mock()
    self.operations = {}
    for p in (patch.object(agnos, 'DEVICE_MODEL_PATH', self.dir / 'model'),
              patch.object(agnos.time, 'sleep'),
              patch.multiple(agnos, verify_partition=DEFAULT, flash_partition=DEFAULT, clear_partition_hash=DEFAULT),
              patch.multiple(agnos.subprocess, run=DEFAULT, check_output=DEFAULT)):
      mocks = p.start()
      self.addCleanup(p.stop)
      if isinstance(mocks, dict):
        self.operations.update(mocks)
    self.operations['check_output'].return_value = 'lun as boot lun'

  def set_model(self, model: bytes | None):
    (self.dir / 'model').unlink(missing_ok=True)
    if model is not None:
      (self.dir / 'model').write_bytes(model)

  def manifest_with_abl(self, *hashes) -> Path:
    update = json.loads(MANIFEST.read_text())
    abl = next(p for p in update if p['name'] == 'abl')
    update = [p for p in update if p['name'] != 'abl'] + [{**abl, 'hash': h, 'hash_raw': h} for h in hashes]
    path = self.dir / 'agnos.json'
    path.write_text(json.dumps(update))
    return path

  def entry_points(self, manifest):
    return {
      'verify': lambda: agnos.verify_agnos_update(str(manifest), 1, self.logger),
      'flash': lambda: agnos.flash_agnos_update(str(manifest), 1, self.logger),
      'swap': lambda: agnos.swap(str(manifest), 1, self.logger),
    }

  def assert_refused(self, manifest):
    for name, call in self.entry_points(manifest).items():
      with self.subTest(name):
        self.logger.reset_mock()
        with self.assertRaises(agnos.AgnosIncompatibleError):
          call()
        self.logger.error.assert_called_once()
        for operation in self.operations.values():
          operation.assert_not_called()

  def test_manifest_pins_comma_three_images(self):
    update = {p['name']: p for p in json.loads(MANIFEST.read_text())}
    self.assertEqual(set(update), {*BOOTLOADER, 'boot', 'system'})
    for name, (digest, size) in BOOTLOADER.items():
      p = update[name]
      self.assertEqual((p['hash'], p['hash_raw'], p['size']), (digest, digest, size))
      self.assertIn(digest, p['url'])
      self.assertTrue(p['full_check'] and p['has_ab'] and not p['sparse'])
    for name in ('boot', 'system'):
      for url in (update[name]['url'], *update[name]['fallback_urls']):
        self.assertIn(update[name]['hash_raw'], url)

  def test_all_manifest_paths_are_this_manifest(self):
    for path in ('openpilot/system/hardware/comma', 'openpilot/system/hardware/tici', 'system/hardware/tici'):
      self.assertEqual((ROOT / path / 'agnos.json').resolve(), MANIFEST)

  def test_comma_three_accepted(self):
    self.set_model(b'comma tici\0')
    calls = self.entry_points(MANIFEST)
    self.assertTrue(calls['verify']())
    self.assertEqual(self.operations['verify_partition'].call_count, 7)
    calls['flash']()
    self.assertEqual(self.operations['flash_partition'].call_count, 7)
    calls['swap']()
    self.operations['check_output'].assert_called_once()
    self.logger.error.assert_not_called()

  def test_other_bootloader_refused(self):
    self.set_model(b'comma tici\0')
    for hashes in ((SUNNYPILOT_ABL,), (COMMA_ABL,), (), (agnos.TICI_ABL_HASH, SUNNYPILOT_ABL)):
      with self.subTest(hashes):
        self.assert_refused(self.manifest_with_abl(*hashes))

  def test_other_device_refused(self):
    for model in (b'comma tizi\0', b'comma mici\0', b'comma tici extra\0', b'tici\0', b''):
      with self.subTest(model):
        self.set_model(model)
        self.assert_refused(MANIFEST)

  def test_unreadable_model_refused(self):
    for model in (None, b'\xff\xfe'):
      with self.subTest(model):
        self.set_model(model)
        self.assert_refused(MANIFEST)

  def test_updated_refuses_before_writing(self):
    from openpilot.system.updated import updated
    self.set_model(b'comma tizi\0')
    with patch.object(updated, 'OVERLAY_MERGED', str(ROOT)), patch.object(updated, 'run', return_value='20.8.3'), \
         patch.object(updated, 'set_consistent_flag') as consistent, patch.object(agnos, 'get_target_slot_number', return_value=1), \
         patch.object(updated.HARDWARE, 'get_os_version', return_value='18.4'):
      with self.assertRaises(agnos.AgnosIncompatibleError):
        updated.handle_agnos_update()
    consistent.assert_called_once_with(False)  # the new openpilot is not installed either
    for operation in self.operations.values():
      operation.assert_not_called()

  def test_bad_image_retried_from_next_server(self):
    self.set_model(b'comma tici\0')
    flash = self.operations['flash_partition']
    urls = {p['name']: [p['url'], *p.get('fallback_urls', [])] for p in json.loads(MANIFEST.read_text())}

    def fail_until_last_server(slot, partition, *args):
      if partition['name'] == 'system' and partition['url'] != urls['system'][-1]:
        raise agnos.AgnosImageError if partition['url'] == urls['system'][0] else requests.ConnectionError
    flash.side_effect = fail_until_last_server
    agnos.flash_agnos_update(str(MANIFEST), 1, self.logger)
    self.assertEqual([c.args[1]['url'] for c in flash.call_args_list if c.args[1]['name'] == 'system'], urls['system'])

    flash.side_effect = agnos.AgnosImageError
    with self.assertRaisesRegex(Exception, 'Maximum retries'):
      agnos.flash_agnos_update(str(MANIFEST), 1, self.logger)


class TestTiciAgnosScript(unittest.TestCase):
  def test_script_fails_without_comma_three(self):
    if agnos.DEVICE_MODEL_PATH.exists():
      self.skipTest('needs a host without a device model')
    with tempfile.TemporaryDirectory() as d:
      abctl = Path(d) / 'abctl'
      abctl.write_text(f'#!/bin/sh\necho "$@" >> {d}/calls\necho _a\n')
      abctl.chmod(0o755)
      for args in (['--verify'], ['--swap'], []):
        with self.subTest(args):
          r = subprocess.run([sys.executable, agnos.__file__, *args, str(MANIFEST)], capture_output=True, text=True,
                             env={**os.environ, 'PATH': f"{d}:{os.environ['PATH']}"})
          self.assertNotEqual(r.returncode, 0)
          self.assertIn('AGNOS update refused, nothing was written', r.stderr)
      self.assertEqual((Path(d) / 'calls').read_text().split('\n'), ['--boot_slot'] * 3 + [''])


if __name__ == '__main__':
  unittest.main()
