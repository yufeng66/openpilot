"""
Copyright (c) 2021-, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import json
import os
import tempfile

from openpilot.common.basedir import BASEDIR
from openpilot.common.hardware.comma import agnos
from openpilot.common.test import OpenpilotTestCase


# the bootloaders of the comma 3X and four
OTHER_BOOTLOADERS = {
  "xbl": "f289f018c2fd1437f8e530cd6b986850a14078ce110c6c7b2fc18e8e06103729",
  "xbl_config": "758552ecf92b5569677197783bf0ccb73d7f961685308e45d3276ac9dd974f85",
  "abl": "c8270604f6f868ba20c70e93d6829a8a52e2ccec0a648d195632b8002a59bb1c",
  "aop": "78b2287ca219a0811b3004c523fa0f4749e4d1fd92be3aba61699305b7943ad1",
  "devcfg": "f71df3a86958c093ba3969254c4db025187eef9385427f1ade946742939b43cc",
}


def make_manifest(bootloaders, names=("boot", "system")):
  return [{"name": n, "hash_raw": h} for n, h in bootloaders.items()] + [{"name": n, "hash_raw": "00"} for n in names]


class TestAgnosTici(OpenpilotTestCase):
  def _refused(self, mocker, manifest):
    clear = mocker.patch.object(agnos, "clear_partition_hash")
    flash = mocker.patch.object(agnos, "flash_partition")
    verify = mocker.patch.object(agnos, "verify_partition")
    run = mocker.patch.object(agnos.subprocess, "run")
    check_output = mocker.patch.object(agnos.subprocess, "check_output")
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
      json.dump(manifest, f)
      f.flush()
      for fn in (lambda: agnos.flash_agnos_update(f.name, 0, mocker.Mock()),
                 lambda: agnos.swap(f.name, 0, mocker.Mock()),
                 lambda: agnos.verify_agnos_update(f.name, 0)):
        with self.assertRaises(RuntimeError):
          fn()
    for m in (clear, flash, verify, run, check_output):
      m.assert_not_called()

  def _accepted(self, manifest):
    with tempfile.NamedTemporaryFile("w", suffix=".json") as f:
      json.dump(manifest, f)
      f.flush()
      assert len(agnos.load_manifest(f.name)) == len(manifest)

  def test_refuses_other_bootloaders(self, mocker):
    mocker.patch.object(agnos, "is_tici", return_value=True)
    self._refused(mocker, make_manifest(OTHER_BOOTLOADERS))
    for n, h in OTHER_BOOTLOADERS.items():
      self._refused(mocker, make_manifest(agnos.TICI_BOOTLOADERS | {n: h}))
    self._refused(mocker, make_manifest(agnos.TICI_BOOTLOADERS, ("boot", "system", "gpt_main_0")))
    self._accepted(make_manifest(agnos.TICI_BOOTLOADERS))

  def test_refuses_other_devices(self, mocker):
    mocker.patch.object(agnos, "is_tici", return_value=False)
    self._refused(mocker, make_manifest(agnos.TICI_BOOTLOADERS))
    self._refused(mocker, make_manifest(OTHER_BOOTLOADERS))

  def test_refuses_incomplete_list(self, mocker):
    mocker.patch.object(agnos, "is_tici", return_value=True)
    full = make_manifest(agnos.TICI_BOOTLOADERS)
    assert len(full) == 7
    for p in full:
      self._refused(mocker, [q for q in full if q is not p])
    self._refused(mocker, [])

  def test_lists_of_this_branch(self, mocker):
    # old updaters read agnos.json at one of the last three paths: no list on this branch may hold other bootloaders
    mocker.patch.object(agnos, "is_tici", return_value=True)
    for fn in (agnos.AGNOS_TICI_MANIFEST_FILE, "openpilot/common/hardware/comma/all-partitions.json",
               agnos.AGNOS_MANIFEST_FILE, "openpilot/system/hardware/tici/agnos.json", "system/hardware/tici/agnos.json"):
      update = agnos.load_manifest(os.path.join(BASEDIR, fn))
      assert {p["name"]: p["hash_raw"] for p in update if p["name"] in agnos.TICI_BOOTLOADERS} == agnos.TICI_BOOTLOADERS
      assert len(update) == 7
