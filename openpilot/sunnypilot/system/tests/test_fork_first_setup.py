"""
fork (pal23sp): the one-time first setup of the steering settings and the cruise controller (fork_first_setup.py). A device that ran the fork before, another
car, or a setting that the user chose: nothing is set. What is set must survive the clearing rules of the UI.
"""
import ast
from pathlib import Path

from opendbc.car import gen_empty_fingerprint
from opendbc.car.car_helpers import interfaces
from opendbc.car.structs import car
from opendbc.sunnypilot.car.interfaces import has_bsm

from openpilot.common.basedir import BASEDIR
from openpilot.common.params import ParamKeyFlag, Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.sunnypilot.selfdrive.car.interfaces import _cleanup_unsupported_params
from openpilot.sunnypilot.selfdrive.locationd.torqued_ext import TorqueEstimatorExt
from openpilot.sunnypilot.system.car_params_guard import remove_unreadable_car_params
from openpilot.sunnypilot.system.fork_first_setup import DONE, FORK_ONLY_KEYS, MARKER, PLATFORM, STEERING, WAIT, decide, note_restored_backup, \
                                                       run_fork_first_setup
from openpilot.sunnypilot.system.params_migration import run_migration

UNTOUCHED = ("LiveTorqueParamsRelaxedToggle", "TorqueControlTune", "AlphaLongitudinalEnabled")
SELECTOR = "HyundaiStockLikeAcc"


def car_params(platform: str):
  CI = interfaces[platform]
  CP = CI.get_params(platform, gen_empty_fingerprint(), [], False, False, False)
  return CP, CI.get_params_sp(CP, platform, gen_empty_fingerprint(), [], False, False, False)


def store_car(params, platform: str):
  params.put("CarParamsPersistent", car_params(platform)[0].to_bytes(), block=True)


def store_defaults(params):
  """manager_init: every default into the params that are not stored"""
  for k in params.all_keys():
    if params.get(k) is None and (default := params.get(k, return_default=True)) is not None:
      params.put(k, default, block=True)


def manager_start(params):
  remove_unreadable_car_params(params)
  run_fork_first_setup(params)
  store_defaults(params)


def steering(params) -> list:
  return [params.get(k) for k in STEERING]


def ui_clearing_rules(params, CP, CP_SP):
  """runs the source of UIStateSP._enforce_constraints itself (the UI module needs raylib)"""
  tree = ast.parse((Path(BASEDIR) / "openpilot/selfdrive/ui/sunnypilot/ui_state.py").read_text())
  func = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_enforce_constraints")
  scope = {"car": car, "has_bsm": has_bsm}
  exec(compile(ast.Module([func], []), "ui_state.py", "exec"), scope)
  ui = type("UI", (), {"params": params, "CP": CP, "CP_SP": CP_SP, "has_longitudinal_control": False, "has_icbm": False})()
  scope["_enforce_constraints"](ui)


def restore_backup(params, config_data: dict):
  """runs the source of BackupManagerSP._apply_config itself (the module needs the cryptography package). The values are not written here"""
  tree = ast.parse((Path(BASEDIR) / "openpilot/sunnypilot/sunnylink/backups/manager.py").read_text())
  func = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_apply_config")
  log = type("Log", (), {"info": lambda *a: None, "error": lambda *a: None})()
  scope = {"ParamKeyFlag": ParamKeyFlag, "cloudlog": log, "save_param_from_base64_encoded_string": lambda key, value: None,
           "note_restored_backup": note_restored_backup}
  exec(compile(ast.Module([func], []), "manager.py", "exec"), scope)
  scope["_apply_config"](type("Manager", (), {"params": params})(), config_data)


class TestForkFirstSetup(OpenpilotTestCase):
  def assert_nothing_set(self, params, marker):
    assert params.get(MARKER) == marker
    assert [bool(v) for v in steering(params)[2:]] == [False, False]
    assert not params.get(SELECTOR) and not params.get("RadarTracks")
    assert all(params.get(k) is None for k in UNTOUCHED)

  def test_ran_the_fork_before(self):
    for with_car in (False, True):
      for key in FORK_ONLY_KEYS:
        params = Params()
        params.clear_all()
        params.put(key, params.get(key, return_default=True), block=True)  # only the stored default of an earlier version
        if with_car:
          store_car(params, PLATFORM)
        manager_start(params)
        self.assert_nothing_set(params, DONE)
        assert steering(params)[:2] == [None, None]

  def test_ran_the_first_fork_version(self):
    """2026-07 to 2026-12-16: no param of its own, only the GitRemote"""
    for remote, marker in (("https://github.com/yufeng66/openpilot.git", DONE), ("https://github.com/sunnypilot/sunnypilot.git", WAIT)):
      params = Params()
      params.clear_all()
      params.put("GitRemote", remote, block=True)
      manager_start(params)
      self.assert_nothing_set(params, marker)

  def test_fresh_device_then_palisade(self):
    params = Params()
    for _ in range(2):  # no drive yet
      manager_start(params)
      self.assert_nothing_set(params, WAIT)
      ui_clearing_rules(params, None, None)  # the UI without a car removes the steering settings: must not look like a choice
    store_car(params, PLATFORM)
    manager_start(params)
    assert steering(params) == [True] * 4
    assert params.get(MARKER) == DONE
    assert all(params.get(k) is None for k in UNTOUCHED)
    assert params.get(SELECTOR) == 3
    assert (params.get("FrictionReduction"), params.get("RoundGauges"), params.get("RadarTracks")) == (0, False, 2)

  def test_from_sunnypilot(self):
    params = Params()
    params.put_bool("NeuralNetworkLateralControl", False, block=True)
    store_car(params, PLATFORM)
    manager_start(params)
    assert steering(params) == [True] * 4
    assert (params.get(SELECTOR), params.get(MARKER)) == (3, DONE)

  def test_another_car_first(self):
    """another Hyundai, a Toyota: nothing is set and the setup waits, at the first start of the fork or after a first drive; then the Palisade"""
    for platform in ("HYUNDAI_PALISADE", "TOYOTA_RAV4_TSS2"):
      for drove_before in (False, True):
        params = Params()
        params.clear_all()
        if not drove_before:
          manager_start(params)
        store_car(params, platform)
        for _ in range(3):
          manager_start(params)
          self.assert_nothing_set(params, WAIT)
          assert steering(params)[:2] == [None, None]
        store_car(params, PLATFORM)
        manager_start(params)
        assert steering(params) == [True] * 4
        assert (params.get(SELECTOR), params.get(MARKER)) == (3, DONE)

  def test_acts_on_no_other_platform(self):
    for platform in (None, *(p for p in interfaces if p != PLATFORM)):
      for marker in (None, WAIT):
        assert decide(marker, {}, platform)[:2] == ((), WAIT), platform

  def test_selector(self):
    """a stored 0 is the default; a stored 1 or 3 is the user's choice. The steering does not depend on it"""
    for value, expected in ((None, 3), (0, 3), (1, 1), (3, 3)):
      params = Params()
      params.clear_all()
      manager_start(params)
      params.remove(SELECTOR)
      if value is not None:
        params.put(SELECTOR, value, block=True)
      store_car(params, PLATFORM)
      manager_start(params)
      assert params.get(SELECTOR) == expected
      assert ((SELECTOR, 3) in decide(WAIT, {SELECTOR: value}, PLATFORM).writes) == (not value)
      assert steering(params) == [True] * 4
      params.put(SELECTOR, 0, block=True)  # set back by the user: stays
      manager_start(params)
      assert params.get(SELECTOR) == 0

  def test_car_not_recognized_or_another_one_selected(self):
    """sunnypilot does not know this platform, so the device of a new user has stored MOCK: this is no car, wait for the first drive"""
    params = Params()
    store_car(params, "MOCK")
    manager_start(params)
    self.assert_nothing_set(params, WAIT)
    store_car(params, PLATFORM)
    params.put("CarPlatformBundle", {"platform": "TOYOTA_RAV4_TSS2"}, block=True)
    manager_start(params)
    self.assert_nothing_set(params, WAIT)
    params.put("CarPlatformBundle", {"platform": PLATFORM}, block=True)
    manager_start(params)
    assert steering(params) == [True] * 4

  def test_radar_tracks(self):
    """a stored 0 is the default; a stored 1 or 2 is the user's choice. Steering and selector do not depend on it"""
    for value, expected in ((None, 2), (0, 2), (1, 1), (2, 2)):
      params = Params()
      params.clear_all()
      manager_start(params)
      params.remove("RadarTracks")
      if value is not None:
        params.put("RadarTracks", value, block=True)
      store_car(params, PLATFORM)
      manager_start(params)
      assert params.get("RadarTracks") == expected
      assert (("RadarTracks", 2) in decide(WAIT, {"RadarTracks": value}, PLATFORM).writes) == (not value)
      assert (steering(params), params.get(SELECTOR)) == ([True] * 4, 3)
      params.put("RadarTracks", 0, block=True)  # set back by the user: stays
      manager_start(params)
      assert params.get("RadarTracks") == 0

  def test_restored_backup(self):
    """the device was reset, this version started once (marker wait), then the user restored a backup before the first drive"""
    for backup, ran_before in (({"RadarTracks": "", "HyundaiStockLikeAcc": "", "AlphaLongitudinalEnabled": ""}, True),  # an earlier fork version
                               ({"roundgauges": ""}, True),                                                             # the restore ignores the case
                               ({"AlphaLongitudinalEnabled": "", "LiveTorqueParamsRelaxedToggle": ""}, False),          # plain sunnypilot
                               ({"RadarTracks": "", MARKER: ""}, False)):                                               # this version: its own marker
      params = Params()
      params.clear_all()
      manager_start(params)
      assert params.get(MARKER) == WAIT
      restore_backup(params, backup)
      assert params.get(MARKER) == (DONE if ran_before else WAIT)
      store_car(params, PLATFORM)
      manager_start(params)
      assert params.get(MARKER) == DONE
      if ran_before:
        assert (steering(params), params.get(SELECTOR), params.get("RadarTracks")) == ([None, None, False, False], 0, 0)
      else:
        assert (steering(params), params.get(SELECTOR), params.get("RadarTracks")) == ([True] * 4, 3, 2)
    params.remove(MARKER)
    note_restored_backup(params, ["FrictionReduction"])  # also without a marker
    assert params.get(MARKER) == DONE
    note_restored_backup(None, ["FrictionReduction"])  # never raises

  def test_chosen_steering_stays(self):
    for waited in (False, True):
      for key, value in (("NeuralNetworkLateralControl", True), ("CustomTorqueParams", True), ("EnforceTorqueControl", False),
                         ("EnforceTorqueControl", True), ("LiveTorqueParamsToggle", True), ("LiveTorqueParamsToggle", False)):
        params = Params()
        params.clear_all()
        if waited:
          manager_start(params)
        params.put_bool(key, value, block=True)
        store_car(params, PLATFORM)
        manager_start(params)
        assert params.get(MARKER) == DONE
        assert params.get(SELECTOR) == 3  # the cruise group does not depend on the steering
        assert [bool(v) for v in steering(params)[2:]] == [False, False]
        assert params.get(key) is value
        assert [k for k in STEERING[:2] if params.get(k) is not None] == [k for k in STEERING[:2] if k == key]

  def test_second_run_and_kill_switch(self):
    params = Params()
    store_car(params, PLATFORM)
    manager_start(params)
    for key in STEERING:
      params.put_bool(key, False, block=True)
    params.remove("EnforceTorqueControl")
    manager_start(params)
    params.put(SELECTOR, 0, block=True)
    manager_start(params)
    assert steering(params) == [False, None, False, False]
    assert params.get(SELECTOR) == 0
    for marker in (DONE, "1"):
      params.clear_all()
      params.put(MARKER, marker, block=True)
      store_car(params, PLATFORM)
      manager_start(params)
      self.assert_nothing_set(params, marker)
      assert steering(params)[:2] == [None, None]

  def test_unreadable_car(self):
    """the guard removes the car before the setup; the setup alone must not raise either"""
    for start in (manager_start, run_fork_first_setup):
      for fork_ran, marker in ((False, WAIT), (True, DONE)):
        params = Params()
        params.clear_all()
        params.put("CarParamsPersistent", b"not a car", block=True)
        if fork_ran:
          params.put("RadarTracks", 0, block=True)
        start(params)
        self.assert_nothing_set(params, marker)

  def test_power_loss_between_the_writes(self):
    """every first part of the writes, then a new start: nothing for the UI to clear, and it learns whenever Enforce is on"""
    CP, CP_SP = car_params(PLATFORM)
    for n in range(1, 5):
      params = Params()
      params.clear_all()
      store_car(params, PLATFORM)
      for key in STEERING[:n]:
        params.put_bool(key, True, block=True)
      manager_start(params)
      ui_clearing_rules(params, CP, CP_SP)
      assert params.get(MARKER) == DONE
      assert [bool(v) for v in steering(params)] == [i < n for i in range(4)]

  def test_error_sets_nothing(self):
    class Broken(Params):
      def put(self, *args, **kwargs):
        raise OSError
    run_fork_first_setup(Broken())
    assert steering(Params()) == [None] * 4
    assert Params().get(SELECTOR) is None

  def test_survives_the_clearing_rules(self):
    """the UI and the drive start on the real car parameters of the platform; the learner then runs with the matrix-based method"""
    CP, CP_SP = car_params(PLATFORM)
    assert CP.steerControlType == car.CarParams.SteerControlType.torque
    params = Params()
    store_car(params, PLATFORM)
    manager_start(params)
    for _ in range(2):
      ui_clearing_rules(params, CP, CP_SP)
      _cleanup_unsupported_params(CP, CP_SP, params)
      manager_start(params)
    assert steering(params) == [True] * 4
    assert params.get(SELECTOR) == 3
    learner = TorqueEstimatorExt(CP)
    learner.update_use_params()
    assert learner.use_params and learner.speed_binned and learner.moment_learner
    # the rules are live in this test: without a parent, the learner is cleared
    params.put_bool("LiveTorqueParamsToggle", False, block=True)
    ui_clearing_rules(params, CP, CP_SP)
    assert steering(params) == [False, True, None, None]

  def test_in_the_migration(self):
    """called by run_migration, after the migration that clears the stored TorqueControlTune 0.0 only while Enforce is off"""
    params = Params()
    params.put("TorqueControlTune", 0.0, block=True)
    store_car(params, PLATFORM)
    run_migration(params)
    assert steering(params) == [True] * 4
    assert params.get("TorqueControlTune") is None

  def test_decide_keeps_the_marker(self):
    assert decide(DONE, {}, PLATFORM) == ((), DONE, "already done")
    assert decide(WAIT, {"GitRemote": "https://github.com/yufeng66/openpilot.git"}, PLATFORM).writes  # this version stored it itself
