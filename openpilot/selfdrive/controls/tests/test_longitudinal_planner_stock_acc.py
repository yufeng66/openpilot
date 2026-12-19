"""
The planner's output in the stock-like cruise modes (HyundaiStockLikeAcc 0 / 1 / 2 / 3).
Modes 0, 1 and 2: the lowest of the lead optimizer's, the cruise law's and the driving model's candidates (unchanged).
Mode 3 (controller 4): the model's candidate alone (curve offset and accel boost included); under a forced slow-down (driver monitoring)
the cruise law joins. The lead optimizer is a fake here (its solver needs a build), so the test sets its candidate directly.
"""
import sys
import types
import unittest
from unittest import mock

import numpy as np

from openpilot.cereal import log, messaging
from opendbc.car import structs
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP

try:
  from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib import long_mpc  # noqa: F401
except ModuleNotFoundError:  # the acados solver is not built on this machine
  _stub = types.ModuleType('openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc')
  _stub.T_IDXS = np.array([0.0, 0.05, 0.2, 0.4, 0.8, 1.2, 1.6, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0])
  _stub.LongitudinalPlanSource = log.LongitudinalPlan.LongitudinalPlanSource
  _stub.LongitudinalMpc = object
  sys.modules[_stub.__name__] = _stub

from openpilot.selfdrive.controls.lib import longitudinal_planner as lp
if '_stub' in globals():
  sys.modules.pop(_stub.__name__, None)  # no stub left behind for other tests
from openpilot.selfdrive.modeld.constants import ModelConstants

Source = log.LongitudinalPlan.LongitudinalPlanSource


class FakeMpc:
  """The lead optimizer: its plan is a constant acceleration a_mpc from the current speed (get_accel_from_plan then returns about a_mpc)."""
  a_mpc = 0.0

  def __init__(self, dt=0.05):
    self.t = np.array(lp.T_IDXS_MPC)  # the planner reads the solution at the optimizer's own time points
    n = len(self.t)
    self.v_solution = np.zeros(n)
    self.a_solution = np.zeros(n)
    self.j_solution = np.zeros(n - 1)
    self.crash_cnt = 0
    self.source = Source.lead0
    self.solve_time = 0.0
    self.v = 0.0

  def set_weights(self, *a, **k):
    pass

  def set_cur_state(self, v, a):
    self.v = float(v)

  def update(self, model, radarstate, personality=None):
    self.v_solution = self.v + FakeMpc.a_mpc * self.t
    self.a_solution = np.full(len(self.t), FakeMpc.a_mpc)
    self.source = Source.lead0


class SM(dict):
  """The planner's SubMaster: every service that the test does not set is an empty message of its own type."""
  def __init__(self):
    super().__init__()
    self.logMonoTime = {}

  def __missing__(self, key):
    self[key] = getattr(messaging.new_message(key), key)
    self.logMonoTime[key] = 0
    return self[key]

  def all_checks(self, *a):
    return True


def make_sm(v_ego=20.0, a_e2e=0.3, should_stop_e2e=False, force_decel=False, v_cruise_kph=100.0):
  sm = SM()
  cs = messaging.new_message('carState').carState
  cs.vEgo, cs.aEgo, cs.vCruise, cs.vCruiseCluster = v_ego, 0.0, v_cruise_kph, v_cruise_kph
  sm['carState'] = cs
  ctl = messaging.new_message('controlsState').controlsState
  ctl.longControlState = 'pid'
  ctl.forceDecel = force_decel
  sm['controlsState'] = ctl
  sd = messaging.new_message('selfdriveState').selfdriveState
  sd.enabled = True
  sd.personality = log.LongitudinalPersonality.relaxed  # no accel boost: the model's value is the output
  sm['selfdriveState'] = sd
  md = messaging.new_message('modelV2').modelV2
  for field in ('position', 'velocity', 'acceleration', 'orientation', 'orientationRate'):
    xyz = getattr(md, field)
    xyz.t = list(ModelConstants.T_IDXS)
    xyz.x = [v_ego * t for t in ModelConstants.T_IDXS] if field == 'position' else [0.0] * ModelConstants.IDX_N
    xyz.y = [0.0] * ModelConstants.IDX_N
    xyz.z = [0.0] * ModelConstants.IDX_N
  md.action.desiredAcceleration = a_e2e
  md.action.shouldStop = should_stop_e2e
  sm['modelV2'] = md
  return sm


def planner(mode: int, brand: str = 'hyundai') -> lp.LongitudinalPlanner:
  CP = structs.CarParams.new_message(brand=brand, openpilotLongitudinalControl=True)
  CP_SP = structs.CarParamsSP()
  if mode >= 1:
    CP_SP.flags |= HyundaiFlagsSP.STOCK_LIKE_ACC.value
  if mode >= 2:
    CP_SP.flags |= HyundaiFlagsSP.STOCK_LIKE_ACC_TUNED.value
  if mode >= 3:
    CP_SP.flags |= HyundaiFlagsSP.STOCK_LIKE_ACC_MODEL.value
  with mock.patch.object(lp, 'LongitudinalMpc', FakeMpc):
    return lp.LongitudinalPlanner(CP.as_reader(), CP_SP)


def run(mode, n=10, **kw):
  p = planner(mode)
  for _ in range(n):
    p.update(make_sm(**kw))
  return p


class TestPlannerModes(unittest.TestCase):
  def tearDown(self):
    FakeMpc.a_mpc = 0.0

  def test_flags_of_the_planner(self):
    self.assertEqual([(planner(m).stock_like_acc, planner(m).stock_like_acc_model) for m in range(4)],
                     [(False, False), (True, False), (True, False), (True, True)])
    self.assertFalse(planner(3, brand='toyota').stock_like_acc_model)  # the same bit means something else for another brand

  def test_modes_0_1_2_take_the_lowest_candidate(self):
    for mode in (0, 1, 2):
      with self.subTest(mode=mode):
        FakeMpc.a_mpc = -2.0  # the lead optimizer brakes: it is the lowest
        p = run(mode, a_e2e=0.3)
        self.assertAlmostEqual(p.output_a_target, -2.0, delta=0.15)
        self.assertEqual(p.mpc.source, Source.lead0)
        FakeMpc.a_mpc = 1.5  # the model is lower than the optimizer; the cruise law (set 100 km/h at 20 m/s) asks for more
        p = run(mode, a_e2e=-0.4)
        self.assertAlmostEqual(p.output_a_target, -0.4, places=6)
        self.assertEqual(p.mpc.source, Source.e2e)
        FakeMpc.a_mpc = 1.5
        p = run(mode, a_e2e=1.2, v_cruise_kph=72.0)  # at the set speed: the cruise law is the lowest
        self.assertEqual(p.mpc.source, Source.cruise)
        self.assertAlmostEqual(p.output_a_target, p.a_cruise, places=6)

  def test_modes_0_1_2_are_the_same_output(self):
    for a_mpc, a_e2e, stop, force in ((-2.0, 0.3, False, False), (1.0, -0.4, False, False), (1.0, 0.8, False, True), (0.5, 0.5, True, False)):
      with self.subTest(a_mpc=a_mpc, a_e2e=a_e2e):
        FakeMpc.a_mpc = a_mpc
        outs = []
        for mode in (0, 1, 2):
          p = run(mode, a_e2e=a_e2e, should_stop_e2e=stop, force_decel=force, v_ego=0.1 if stop else 20.0)
          outs.append((p.output_a_target, p.output_should_stop, p.mpc.source))
        for other in outs[1:]:  # (the fake optimizer's plan starts from the state it is given: float noise only)
          self.assertAlmostEqual(outs[0][0], other[0], places=6)
          self.assertEqual(outs[0][1:], other[1:])

  def test_mode_3_is_the_models_candidate_alone(self):
    for a_mpc in (-2.0, 0.0, 1.5):
      for a_e2e in (-1.0, 0.3, 1.2):
        with self.subTest(a_mpc=a_mpc, a_e2e=a_e2e):
          FakeMpc.a_mpc = a_mpc
          p = run(3, a_e2e=a_e2e)
          self.assertAlmostEqual(p.output_a_target, a_e2e, places=6)  # the optimizer (-2.0) and the cruise law do not count
          self.assertEqual(p.mpc.source, Source.e2e)

  def test_mode_3_curve_offset_and_boost_are_part_of_the_model_candidate(self):
    FakeMpc.a_mpc = -2.0
    p = planner(3)
    with mock.patch.object(p.curve_speed, 'update', return_value=-0.35), \
         mock.patch.object(p.accel_boost, 'update', side_effect=lambda sm, a, off: a + 0.2):
      for _ in range(5):
        p.update(make_sm(a_e2e=0.3))
    self.assertAlmostEqual(p.output_a_target, 0.3 - 0.35 + 0.2, places=6)

  def test_mode_3_should_stop_is_the_models(self):
    FakeMpc.a_mpc = -2.0  # the optimizer and the cruise law would stop the car at 0.1 m/s
    p = run(3, a_e2e=0.3, v_ego=0.1, should_stop_e2e=False)
    self.assertFalse(p.output_should_stop)
    p = run(3, a_e2e=-0.5, v_ego=0.1, should_stop_e2e=True)
    self.assertTrue(p.output_should_stop)
    FakeMpc.a_mpc = -2.0
    p = run(0, a_e2e=0.3, v_ego=0.1, should_stop_e2e=False)
    self.assertTrue(p.output_should_stop)  # mode 0: any candidate

  def test_mode_3_forced_slow_down_adds_the_cruise_law(self):
    FakeMpc.a_mpc = -2.0
    p = run(3, n=30, a_e2e=0.3, force_decel=True)
    self.assertEqual(p.mpc.source, Source.cruise)
    self.assertLess(p.output_a_target, 0.0)
    self.assertAlmostEqual(p.output_a_target, p.a_cruise, places=6)  # the optimizer (-2.0) still does not count
    self.assertGreater(p.output_a_target, -1.3)  # the cruise law's forced-decel floor is -1.2
    # a model request lower than the cruise law stays the output
    p = run(3, n=30, a_e2e=-1.2 - 0.5, force_decel=True)
    self.assertAlmostEqual(p.output_a_target, -1.7, places=6)
    # and it is the same as mode 0 when the optimizer is the higher one
    FakeMpc.a_mpc = 1.0
    p0 = run(0, n=30, a_e2e=0.3, force_decel=True)
    p3 = run(3, n=30, a_e2e=0.3, force_decel=True)
    self.assertAlmostEqual(p3.output_a_target, p0.output_a_target, places=6)

  def test_mode_3_still_runs_the_optimizer(self):
    FakeMpc.a_mpc = -2.0
    p = run(3, a_e2e=0.3)
    self.assertAlmostEqual(float(p.a_desired_trajectory[0]), -2.0, places=6)  # the published trajectory is the optimizer's
    self.assertTrue(np.all(p.v_desired_trajectory == p.v_desired_trajectory))

  def test_publish_in_mode_3(self):
    FakeMpc.a_mpc = -2.0
    p = run(3, a_e2e=0.3)
    sent = []
    pm = types.SimpleNamespace(send=lambda name, msg: sent.append((name, msg)))
    sm = make_sm(a_e2e=0.3)
    sm.logMonoTime['modelV2'] = 1
    with mock.patch.object(p, 'publish_longitudinal_plan_sp', lambda *a, **k: None):
      p.publish(sm, pm)
    plan = sent[0][1].longitudinalPlan
    self.assertAlmostEqual(plan.aTarget, 0.3, places=5)
    self.assertEqual(plan.longitudinalPlanSource, Source.e2e)


if __name__ == "__main__":
  unittest.main()
