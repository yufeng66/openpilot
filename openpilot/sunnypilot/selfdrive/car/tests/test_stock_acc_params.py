"""The car process hands the live tuning (HyundaiStockAccTune) and the two user settings of Stock+Model to the tuned controller only: value 3
(Stock+Model, controller 4). The retired value 2 gets nothing (the car reads it as 0). The planner reads the same params and gets the same value."""
import json
import re
import unittest
from pathlib import Path
from unittest import mock

from opendbc.sunnypilot.car.hyundai.stock_acc import USER_SETTING_PARAMS
from opendbc.sunnypilot.car.hyundai.stock_acc.params import PlannerSwitches, stock_model_params, user_settings
from openpilot.common.basedir import BASEDIR
from openpilot.selfdrive.controls.tests.test_longitudinal_planner_stock_acc import lp, planner
from openpilot.sunnypilot.selfdrive.car.interfaces import initialize_params


class _Params:
  def __init__(self, values, defaults=None):
    self.values, self.defaults, self.read = values, defaults or {}, []

  def get(self, key, return_default=False):
    self.read.append(key)
    return self.values.get(key, self.defaults.get(key) if return_default else None)


def param_defaults():
  """the defaults of the two user settings in params_keys.h"""
  text = (Path(BASEDIR) / "openpilot/common/params_keys.h").read_text()
  return {p: re.search(rf'\{{"{p}", \{{[^}}]*BOOL, "([01])"\}}\}}', text).group(1) == "1" for p in USER_SETTING_PARAMS.values()}


class TestStockAccParams(unittest.TestCase):
  def test_the_live_tune_and_the_settings_go_to_the_tuned_controller_only(self):
    for mode, gets in [(None, False), (0, False), (1, False), (2, False), (3, True)]:
      params = _Params({"HyundaiStockLikeAcc": mode, "HyundaiStockAccTune": '{"urgent": false}', **dict.fromkeys(USER_SETTING_PARAMS.values(), True)})
      keys = [k for d in initialize_params(params) for k in d]
      for key in ("HyundaiStockAccTune", *USER_SETTING_PARAMS.values()):
        self.assertEqual(key in keys, gets, (mode, key))
        self.assertEqual(key in params.read, gets, (mode, key))
      self.assertIn("HyundaiStockLikeAcc", keys)

  def test_the_param_default_is_the_code_default(self):
    for key, param in USER_SETTING_PARAMS.items():
      self.assertIs(param_defaults()[param], getattr(PlannerSwitches(), key), key)
    self.assertIs(param_defaults()["HyundaiStockAccCopyGo"], stock_model_params(None).copy_go)

  def planner_and_car(self, values):
    """(copy_go, plan_drop_curve) of the planner and copy_go of the car side, from the same stored params"""
    values = {"HyundaiStockLikeAcc": 3, **values}
    with mock.patch.object(lp, 'Params', return_value=_Params(values, param_defaults())):
      gate = planner(3).model_gate
    handed = {k: v for d in initialize_params(_Params(values, param_defaults())) for k, v in d.items()}
    car = stock_model_params(handed["HyundaiStockAccTune"], user_settings(handed.get))
    return gate.copy_go, gate.plan_drop_curve, car.copy_go

  def test_the_planner_and_the_car_controller_agree(self):
    default = PlannerSwitches()
    self.assertEqual(self.planner_and_car({}), (default.copy_go, default.plan_drop_curve, default.copy_go))
    for go in (False, True):
      for curve in (False, True):
        settings = {"HyundaiStockAccCopyGo": go, "HyundaiStockAccCurveSlowdown": curve}
        self.assertEqual(self.planner_and_car(settings), (go, curve, go))
        for text in ("{}", "not json", '{"glide": false}', '{"copy_go": "on", "plan_drop_curve": 1}'):
          self.assertEqual(self.planner_and_car({**settings, "HyundaiStockAccTune": text}), (go, curve, go), text)
        for on in (False, True):  # the live tune wins, both ways
          self.assertEqual(self.planner_and_car({**settings, "HyundaiStockAccTune": json.dumps({"copy_go": on})}), (on, curve, on))
          self.assertEqual(self.planner_and_car({**settings, "HyundaiStockAccTune": json.dumps({"plan_drop_curve": on})}), (go, on, go))

  def test_the_planner_reads_them_in_mode_3_only(self):
    for mode in (0, 1, 3):
      params = _Params(dict.fromkeys(USER_SETTING_PARAMS.values(), True))
      params.get_bool = lambda key: False
      with mock.patch.object(lp, 'Params', return_value=params):
        planner(mode)
      self.assertEqual(set(params.read), {"HyundaiStockAccTune", *USER_SETTING_PARAMS.values()} if mode == 3 else set(), mode)

  def test_a_tune_that_cannot_be_read_leaves_the_settings(self):
    class Broken(_Params):
      def get(self, key, return_default=False):
        if key == "HyundaiStockAccTune":
          raise RuntimeError("no param")
        return super().get(key, return_default)
    for on in (False, True):
      with mock.patch.object(lp, 'Params', return_value=Broken(dict.fromkeys(USER_SETTING_PARAMS.values(), on))):
        gate = planner(3).model_gate
      self.assertEqual((gate.copy_go, gate.plan_drop_curve), (on, on))


if __name__ == "__main__":
  unittest.main()
