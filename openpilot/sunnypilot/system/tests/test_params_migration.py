"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.sunnypilot.system.params_migration import HYUNDAI_CLUSTER_SIDE_CARS_MIGRATION_VERSION, TORQUE_CONTROL_TUNE_MIGRATION_VERSION, \
  _migrate_hyundai_cluster_side_cars, _migrate_model_bundle_slots, _migrate_torque_control_tune


class TestModelBundleSlotMigration(OpenpilotTestCase):
  """Pre-split, a chestnut user's big-model selection lived in the single ActiveBundle.
  The migration seeds both slots; per-source validation later drops whichever does not
  match its own manifest."""

  def test_seeds_chestnut_slot_from_active_bundle(self):
    params = Params()
    bundle = {"ref": "big", "minimumSelectorVersion": 18}
    params.put("ModelManager_ActiveBundle", bundle, block=True)
    _migrate_model_bundle_slots(params)
    assert params.get("ModelManager_ActiveBundleChestnut") == bundle
    assert params.get("ModelManager_ActiveBundle") == bundle

  def test_noop_when_chestnut_slot_already_set(self):
    params = Params()
    params.put("ModelManager_ActiveBundle", {"ref": "small"}, block=True)
    params.put("ModelManager_ActiveBundleChestnut", {"ref": "big"}, block=True)
    _migrate_model_bundle_slots(params)
    assert params.get("ModelManager_ActiveBundleChestnut") == {"ref": "big"}

  def test_noop_when_no_selection(self):
    params = Params()
    _migrate_model_bundle_slots(params)
    assert params.get("ModelManager_ActiveBundleChestnut") is None


class TestTorqueControlTuneMigration(OpenpilotTestCase):
  def test_clears_seeded_v0(self):
    params = Params()
    params.put("TorqueControlTune", 0.0, block=True)
    _migrate_torque_control_tune(params)
    assert params.get("TorqueControlTune") is None
    assert params.get("TorqueControlTuneMigrated") == TORQUE_CONTROL_TUNE_MIGRATION_VERSION

  def test_keeps_v0_with_enforce_torque(self):
    params = Params()
    params.put_bool("EnforceTorqueControl", True, block=True)
    params.put("TorqueControlTune", 0.0, block=True)
    _migrate_torque_control_tune(params)
    assert params.get("TorqueControlTune") == 0.0
    assert params.get("TorqueControlTuneMigrated") == TORQUE_CONTROL_TUNE_MIGRATION_VERSION

  def test_keeps_v1(self):
    params = Params()
    params.put("TorqueControlTune", 1.0, block=True)
    _migrate_torque_control_tune(params)
    assert params.get("TorqueControlTune") == 1.0

  def test_v0_chosen_after_migration_stays(self):
    params = Params()
    _migrate_torque_control_tune(params)
    params.put("TorqueControlTune", 0.0, block=True)
    _migrate_torque_control_tune(params)
    assert params.get("TorqueControlTune") == 0.0


class TestHyundaiClusterSideCarsMigration(OpenpilotTestCase):
  """fork (pal23sp): the old default 0 that a release stored is cleared once, so that the new default 2 applies; a later 0 is a choice."""

  def test_clears_stored_old_default(self):
    params = Params()
    params.put("HyundaiClusterSideCars", 0, block=True)
    _migrate_hyundai_cluster_side_cars(params)
    assert params.get("HyundaiClusterSideCars") is None
    assert params.get("HyundaiClusterSideCars", return_default=True) == 2
    assert params.get("HyundaiClusterSideCarsMigrated") == HYUNDAI_CLUSTER_SIDE_CARS_MIGRATION_VERSION

  def test_keeps_a_stored_choice(self):
    for value in (1, 2):
      params = Params()
      params.remove("HyundaiClusterSideCarsMigrated")
      params.put("HyundaiClusterSideCars", value, block=True)
      _migrate_hyundai_cluster_side_cars(params)
      assert params.get("HyundaiClusterSideCars") == value
      assert params.get("HyundaiClusterSideCarsMigrated") == HYUNDAI_CLUSTER_SIDE_CARS_MIGRATION_VERSION

  def test_fresh_device(self):
    params = Params()
    _migrate_hyundai_cluster_side_cars(params)
    assert params.get("HyundaiClusterSideCars") is None
    assert params.get("HyundaiClusterSideCarsMigrated") == HYUNDAI_CLUSTER_SIDE_CARS_MIGRATION_VERSION

  def test_off_after_the_migration_stays_off(self):
    params = Params()
    params.put("HyundaiClusterSideCars", 0, block=True)
    _migrate_hyundai_cluster_side_cars(params)
    params.put("HyundaiClusterSideCars", 0, block=True)  # the kill switch
    _migrate_hyundai_cluster_side_cars(params)
    assert params.get("HyundaiClusterSideCars") == 0
