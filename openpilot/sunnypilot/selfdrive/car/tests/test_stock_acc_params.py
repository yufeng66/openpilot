"""The car process hands the live tuning (HyundaiStockAccTune) to the tuned controller only: value 3 (Stock+Model, controller 4). The retired
value 2 gets nothing (the car reads it as 0)."""
import unittest

from openpilot.sunnypilot.selfdrive.car.interfaces import initialize_params


class _Params:
  def __init__(self, values):
    self.values = values

  def get(self, key, return_default=False):
    return self.values.get(key)


class TestStockAccParams(unittest.TestCase):
  def test_the_live_tune_goes_to_the_tuned_controller_only(self):
    for mode, gets_tune in [(None, False), (0, False), (1, False), (2, False), (3, True)]:
      keys = [k for d in initialize_params(_Params({"HyundaiStockLikeAcc": mode, "HyundaiStockAccTune": '{"urgent": false}'})) for k in d]
      self.assertEqual("HyundaiStockAccTune" in keys, gets_tune, mode)
      self.assertIn("HyundaiStockLikeAcc", keys)
