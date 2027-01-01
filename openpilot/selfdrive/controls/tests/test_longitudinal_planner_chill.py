"""
Chill Mode (fork param ChillMode): the plan is the lowest of the lead optimizer's and the cruise law's requests, with the acceleration limits of
upstream's old Chill mode. The driving model's own request and its stop do not count. It acts only with sunnypilot's own cruise.
The lead optimizer is a fake here (its solver needs a build): the test sets its candidate directly.
"""
import types
import unittest
from unittest import mock

from opendbc.car import structs
from openpilot.common.params import Params
from openpilot.selfdrive.controls.tests.test_longitudinal_planner_stock_acc import FakeMpc, Source, lp, make_sm, planner
from openpilot.sunnypilot.selfdrive.controls.lib import chill_mode as C

RED_LIGHT = {'a_e2e': -2.0, 'should_stop_e2e': True}


def make(mode=0, chill=True):
  Params().put_bool("ChillMode", chill, block=True)
  p = planner(mode)
  p.CP = structs.CarParams.new_message(brand='hyundai', openpilotLongitudinalControl=True, steerRatio=15.0, wheelbase=2.9).as_reader()
  return p


def run(p, n=60, gas_prob=None, pitch=None, angle=0.0, **kw):
  for _ in range(n):
    sm = make_sm(**kw)
    sm['carState'].steeringAngleDeg = angle
    if gas_prob is not None:
      sm['modelV2'].meta.disengagePredictions.gasPressProbs = [1.0, gas_prob, 1.0, 1.0, 1.0, 1.0]
    if pitch is not None:
      sm['carControl'].orientationNED = [0.0, pitch, 0.0]
    p.v_desired_filter.x = kw.get('v_ego', 20.0)  # the car keeps its speed: the request of a steady state
    p.update(sm)
  return p


class TestChillMode(unittest.TestCase):
  def setUp(self):
    FakeMpc.a_mpc = 1.9
    self.addCleanup(setattr, FakeMpc, 'a_mpc', 0.0)
    self.addCleanup(Params().remove, "ChillMode")
    self.addCleanup(Params().remove, "HyundaiStockLikeAcc")

  def test_off_by_default(self):
    Params().remove("ChillMode")
    self.assertFalse(planner(0).chill)

  def test_off_the_model_counts(self):
    p = run(make(chill=False), v_ego=10.0, **RED_LIGHT)
    self.assertEqual((p.mpc.source, p.output_should_stop), (Source.e2e, True))
    self.assertAlmostEqual(p.output_a_target, -2.0, places=5)

  def test_on_the_model_does_not_count(self):
    p = run(make(), v_ego=10.0, **RED_LIGHT)
    self.assertEqual((p.mpc.source, p.output_should_stop), (Source.cruise, False))
    self.assertAlmostEqual(p.output_a_target, 1.2, places=5)  # the table at 10 m/s

  def test_the_lead_still_brakes_and_stops(self):
    FakeMpc.a_mpc = -3.0
    p = run(make(), v_ego=20.0, a_e2e=1.0)
    self.assertEqual(p.mpc.source, Source.lead0)
    self.assertAlmostEqual(p.output_a_target, -3.0, places=5)
    p = run(make(), v_ego=0.1, a_e2e=1.0)
    self.assertTrue(p.output_should_stop)

  def test_forced_deceleration_is_unchanged(self):
    for kw in ({}, {'gas_prob': 0.0, 'pitch': 0.0}, {'gas_prob': 0.0, 'pitch': -0.2}, {'angle': 90.0}):
      with self.subTest(**kw):
        p = run(make(), force_decel=True, a_e2e=1.0, **kw)
        self.assertAlmostEqual(p.output_a_target, lp.A_FORCE_DECEL_MIN, places=5)

  def test_table(self):
    for v, a in ((0.0, 1.6), (10.0, 1.2), (25.0, 0.8), (40.0, 0.6)):
      self.assertAlmostEqual(run(make(), v_ego=v, v_cruise_kph=145.0 if v < 40 else 170.0).a_cruise, a if v < 40 else min(a, 145 / 3.6 - v), places=5)

  def test_limit_in_turns(self):
    # 20 m/s: the total is 1.7 m/s^2. a_y = 400 * angle / (15 * 2.9 * 57.3)
    self.assertAlmostEqual(run(make(), angle=5.0).a_cruise, 0.9333, places=3)  # the table: a_y 0.8, 1.5 is left
    self.assertAlmostEqual(run(make(), angle=10.0).a_cruise, (1.7 ** 2 - 1.6049 ** 2) ** 0.5, places=3)
    self.assertAlmostEqual(run(make(), angle=-20.0).a_cruise, 0.0, places=5)
    self.assertAlmostEqual(run(make(), angle=20.0, v_cruise_kph=50.0).a_cruise, -0.5, places=5)  # braking stays

  def test_throttle_gate(self):
    p = run(make(), gas_prob=0.39, pitch=0.0)
    self.assertFalse(p.allow_throttle)
    self.assertAlmostEqual(p.a_cruise, -0.3, places=5)
    self.assertAlmostEqual(run(make(), gas_prob=0.0, pitch=0.1).a_cruise, C.get_coast_accel(0.1), places=5)  # below A_CRUISE_MIN: uphill
    self.assertLess(C.get_coast_accel(0.1), lp.A_CRUISE_MIN)
    self.assertAlmostEqual(run(make(), gas_prob=0.0, pitch=-0.5).a_cruise, 0.9333, places=3)  # steep downhill: never above the table
    p = run(make(), gas_prob=0.41, pitch=0.0)
    self.assertTrue(p.allow_throttle)
    self.assertAlmostEqual(p.a_cruise, 0.9333, places=3)
    self.assertTrue(run(make(), gas_prob=0.0, pitch=0.0, v_ego=2.5).allow_throttle)

  def test_no_signal_means_throttle_allowed(self):
    p = run(make())  # no gasPressProbs, no orientation
    self.assertTrue(p.allow_throttle)
    self.assertAlmostEqual(p.a_cruise, 0.9333, places=3)
    self.assertAlmostEqual(run(make(), gas_prob=0.0).a_cruise, 0.9333, places=3)  # the gate closes, but the pitch is not known

  def test_allow_throttle_is_published_only_when_on(self):
    for chill in (False, True):
      p = run(make(chill=chill), n=1)
      sent = {}
      sm = make_sm()
      sm.logMonoTime['modelV2'] = 0
      p.publish(sm, types.SimpleNamespace(send=sent.__setitem__))
      self.assertEqual(sent['longitudinalPlan'].longitudinalPlan.allowThrottle, chill)

  def test_nothing_under_stock_copy_and_stock_model(self):
    for mode in (1, 3):
      with self.subTest(mode=mode):
        p, q = make(mode), make(mode, chill=False)
        self.assertFalse(p.chill)
        for kw in ({'a_e2e': 0.3}, RED_LIGHT, {'force_decel': True}):
          run(p, v_ego=10.0, gas_prob=0.0, angle=20.0, **kw)
          run(q, v_ego=10.0, gas_prob=0.0, angle=20.0, **kw)
          self.assertEqual((p.output_a_target, p.output_should_stop, p.mpc.source), (q.output_a_target, q.output_should_stop, q.mpc.source))

  def test_nothing_in_a_fallback_from_stock_copy_or_stock_model(self):
    """the selector is at 1 or 3 but the controller could not start (no flag, e.g. no radar track frames): the toggle was locked, so it is off"""
    for selector, chill in ((3, False), (1, False), (2, True), (0, True)):  # (the retired 2 reads as sunnypilot)
      with self.subTest(selector=selector):
        Params().put("HyundaiStockLikeAcc", selector, block=True)
        p = run(make(), v_ego=10.0, **RED_LIGHT)
        self.assertFalse(p.stock_like_acc)
        self.assertEqual((p.chill, p.mpc.source, p.output_should_stop), (chill, Source.cruise if chill else Source.e2e, not chill))

  def test_nothing_without_openpilot_longitudinal(self):
    Params().put_bool("ChillMode", True, block=True)
    with mock.patch.object(lp, 'LongitudinalMpc', FakeMpc):
      p = lp.LongitudinalPlanner(structs.CarParams.new_message(brand='hyundai').as_reader(), structs.CarParamsSP())
    self.assertFalse(p.chill)

  def test_unreadable_param_means_off(self):
    Params().put_bool("ChillMode", True, block=True)
    with mock.patch.object(C, 'Params', side_effect=RuntimeError("no params")):
      self.assertFalse(planner(0).chill)
    for bad in ({'return_value': None}, {'side_effect': RuntimeError("no selector")}):
      with self.subTest(selector=bad), mock.patch.object(C, 'Params') as P:
        P.return_value.get_bool.return_value = True
        P.return_value.get.configure_mock(**bad)
        self.assertFalse(planner(0).chill)

  def test_read_once(self):
    p = make()
    Params().put_bool("ChillMode", False, block=True)
    self.assertEqual(run(p, v_ego=10.0, **RED_LIGHT).mpc.source, Source.cruise)
    self.assertTrue(p.chill)


if __name__ == '__main__':
  unittest.main()
