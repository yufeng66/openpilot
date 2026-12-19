"""
The planner's output in the stock-like cruise modes (HyundaiStockLikeAcc 0 / 1 / 2 / 3).
Modes 0, 1 and 2: the lowest of the lead optimizer's, the cruise law's and the driving model's candidates (unchanged).
Mode 3 (controller 4): the cruise law toward the set speed; the driving model's candidate (desired acceleration plus the curve offset,
no accel boost) joins only while the model gate (stock_acc_model_gate.py) is open, i.e. while the model plans a slowdown. Under a forced
slow-down (driver monitoring) the cruise law brakes in both states. The lead optimizer is a fake here (its solver needs a build), so the
test sets its candidate directly.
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
from openpilot.sunnypilot.selfdrive.controls.lib import stock_acc_model_gate as G
from openpilot.sunnypilot.selfdrive.controls.lib.stop_hold import StopHold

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


def make_sm(v_ego=20.0, a_e2e=0.3, should_stop_e2e=False, force_decel=False, v_cruise_kph=100.0, plan_v=None, personality=None, a_ego=0.0):
  sm = SM()
  cs = messaging.new_message('carState').carState
  cs.vEgo, cs.aEgo, cs.vCruise, cs.vCruiseCluster = v_ego, a_ego, v_cruise_kph, v_cruise_kph
  sm['carState'] = cs
  ctl = messaging.new_message('controlsState').controlsState
  ctl.longControlState = 'pid'
  ctl.forceDecel = force_decel
  sm['controlsState'] = ctl
  sd = messaging.new_message('selfdriveState').selfdriveState
  sd.enabled = True
  sd.personality = log.LongitudinalPersonality.relaxed if personality is None else personality  # relaxed: no accel boost
  sm['selfdriveState'] = sd
  md = messaging.new_message('modelV2').modelV2
  for field in ('position', 'velocity', 'acceleration', 'orientation', 'orientationRate'):
    xyz = getattr(md, field)
    xyz.t = list(ModelConstants.T_IDXS)
    xyz.x = [v_ego * t for t in ModelConstants.T_IDXS] if field == 'position' else [0.0] * ModelConstants.IDX_N
    if field == 'velocity':  # the model's plan: the car's speed all along (plain cruising) unless the test gives another plan
      xyz.x = [float(v_ego)] * ModelConstants.IDX_N if plan_v is None else [float(x) for x in plan_v]
    xyz.y = [0.0] * ModelConstants.IDX_N
    xyz.z = [0.0] * ModelConstants.IDX_N
  md.action.desiredAcceleration = a_e2e
  md.action.shouldStop = should_stop_e2e
  sm['modelV2'] = md
  return sm


T_PLAN = np.array(ModelConstants.T_IDXS)


def flat_plan(v):
  return [float(v)] * ModelConstants.IDX_N


def preference_plan(v, ratio, tau=3.0):
  """the model prefers a lower speed: the plan settles on ratio * v"""
  vp = ratio * v
  return (vp + (v - vp) * np.exp(-T_PLAN / tau)).tolist()


def stop_plan(v, t_stop=6.0):
  return (v * np.clip(1.0 - T_PLAN / t_stop, 0.0, 1.0)).tolist()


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


def run(mode, n=10, prime=False, **kw):
  p = planner(mode)
  if prime:  # the planner starts engaged at the car's speed with no acceleration, as after a few seconds of cruising
    p.v_desired_filter.x = kw.get('v_ego', 20.0)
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

  # ---- mode 3 (controller 4) ----
  def test_mode_3_gate_closed_is_the_cruise_law_alone(self):
    # plain cruising: the model would drive slower (request -0.4, plan 15 % below the car) but plans no slowdown for anything
    FakeMpc.a_mpc = -2.0
    for a_e2e in (-0.4, 0.3, 1.2):
      with self.subTest(a_e2e=a_e2e):
        p = run(3, n=30, prime=True, a_e2e=a_e2e, plan_v=preference_plan(20.0, 0.85), v_cruise_kph=100.0)
        self.assertFalse(p.model_gate.on)
        self.assertEqual(p.mpc.source, Source.cruise)
        self.assertAlmostEqual(p.output_a_target, p.a_cruise, places=6)  # the optimizer (-2.0) and the model do not count
        self.assertGreater(p.output_a_target, 0.0)  # 20 m/s, set 27.8 m/s: it asks for more speed
    # at the set speed the cruise law asks for nothing and the model's own request (-0.4) is still not in the output
    p = run(3, n=30, prime=True, a_e2e=-0.4, plan_v=preference_plan(20.0, 0.85), v_cruise_kph=72.0)
    self.assertAlmostEqual(p.output_a_target, p.a_cruise, places=6)
    self.assertGreater(p.output_a_target, -0.1)

  def test_mode_3_gate_open_is_the_lower_of_cruise_law_and_model(self):
    FakeMpc.a_mpc = -2.0  # never counts
    for a_e2e, expect_model in ((-1.0, True), (0.3, False), (1.2, False)):
      with self.subTest(a_e2e=a_e2e):
        p = run(3, n=30, prime=True, a_e2e=a_e2e, plan_v=stop_plan(20.0), v_cruise_kph=72.0)  # at the set speed: the cruise law is about 0
        self.assertTrue(p.model_gate.on)
        if expect_model:
          self.assertAlmostEqual(p.output_a_target, a_e2e, places=6)
          self.assertEqual(p.mpc.source, Source.e2e)
        else:
          self.assertAlmostEqual(p.output_a_target, p.a_cruise, places=6)
          self.assertEqual(p.mpc.source, Source.cruise)

  def test_mode_3_never_applies_the_accel_boost(self):
    FakeMpc.a_mpc = -2.0
    for personality in (log.LongitudinalPersonality.standard, log.LongitudinalPersonality.aggressive):
      with self.subTest(personality=personality):
        p = planner(3)
        with mock.patch.object(p.accel_boost, 'update', side_effect=AssertionError('the boost must not run in mode 3')):
          for _ in range(30):
            p.update(make_sm(a_e2e=-0.8, plan_v=stop_plan(20.0), v_cruise_kph=72.0, personality=personality))
        self.assertTrue(p.model_gate.on)
        self.assertAlmostEqual(p.output_a_target, -0.8, places=6)  # the model's own value, nothing added
        # a clear road ahead (plan faster than the car) is where the boost would add on standard and aggressive: nothing is added
        p = planner(3)
        p.v_desired_filter.x = 20.0
        with mock.patch.object(p.accel_boost, 'update', side_effect=AssertionError('the boost must not run in mode 3')):
          for _ in range(60):
            p.update(make_sm(a_e2e=0.5, plan_v=flat_plan(26.0), v_cruise_kph=72.0, personality=personality))
        self.assertAlmostEqual(p.output_a_target, p.a_cruise, places=6)
    # modes 0, 1 and 2 still run it
    for mode in (0, 1, 2):
      p = planner(mode)
      with mock.patch.object(p.accel_boost, 'update', return_value=0.5) as boost:
        p.update(make_sm(a_e2e=0.3, personality=log.LongitudinalPersonality.standard))
      boost.assert_called_once()

  def test_mode_3_curve_offset_is_kept_and_opens_the_gate(self):
    FakeMpc.a_mpc = -2.0
    p = planner(3)
    with mock.patch.object(p.curve_speed, 'update', return_value=-0.35):
      for _ in range(30):  # (the onset ramp takes a few frames)
        p.update(make_sm(a_e2e=0.3, v_cruise_kph=72.0))
    self.assertTrue(p.model_gate.on)
    self.assertEqual(p.model_gate.trigger, 'curve')
    self.assertAlmostEqual(p.output_a_target, 0.3 - 0.35, places=6)
    # the model's own request below the cruise law, plus the offset
    p = planner(3)
    with mock.patch.object(p.curve_speed, 'update', return_value=-0.5):
      for _ in range(40):  # (the onset ramp takes a few frames)
        p.update(make_sm(a_e2e=-0.2, v_cruise_kph=72.0))
    self.assertAlmostEqual(p.output_a_target, -0.7, places=6)

  def test_mode_3_model_request_starts_gently_when_the_gate_opens(self):
    # the car accelerates at +0.6 and the model plans a slowdown (a_e2e -0.4): the output falls from the car's acceleration to the model's
    # request at the onset jerk, and the sent request does not jump to the model's at the first open frame
    FakeMpc.a_mpc = -2.0
    p = planner(3)
    for _ in range(60):  # cruising: the gate is closed
      p.update(make_sm(a_e2e=-0.4, a_ego=0.6, v_cruise_kph=100.0, plan_v=flat_plan(20.0)))
    self.assertFalse(p.model_gate.on)
    out = []
    for _ in range(40):
      p.update(make_sm(a_e2e=-0.4, a_ego=0.6, v_cruise_kph=100.0, plan_v=stop_plan(20.0)))
      out.append(float(p.output_a_target))
    k = p.model_gate.open_n  # the gate opens after OPEN_S
    self.assertTrue(p.model_gate.on)
    self.assertGreater(out[k], 0.3)  # first open frame: not at the model's -0.4
    self.assertAlmostEqual(out[-1], -0.4, places=6)
    rate = G.ONSET_JERK + G.ONSET_JERK_DEEP * max(0.0, 0.4 - G.ONSET_DEEP_FROM)  # the model asks for -0.4
    self.assertLessEqual(max(-np.diff(out[k:])), p.model_gate.dt * rate + 1e-6)
    # the ramp is a transition only: after it met the model's request, a new request is followed at once
    p.update(make_sm(a_e2e=-0.9, a_ego=0.6, v_cruise_kph=100.0, plan_v=stop_plan(20.0)))
    self.assertAlmostEqual(p.output_a_target, -0.9, places=6)

  def test_mode_3_stop_plan_keeps_the_gate_open_until_the_model_asks_to_go(self):
    # the model's shouldStop is gone (a dropout, or the car creeps at 0.4 m/s before it comes) but the plan still ends at a stop: the gate holds
    # while the model's request is not a go; once the request is a go (the planner hands it to the gate) the gate lets go after the hold
    FakeMpc.a_mpc = -2.0
    p = planner(3)
    for _ in range(40):
      p.update(make_sm(a_e2e=-0.4, v_ego=0.2, should_stop_e2e=True, plan_v=flat_plan(0.0)))
    self.assertTrue(p.model_gate.on)
    for _ in range(100):
      p.update(make_sm(a_e2e=-0.3, v_ego=0.4, should_stop_e2e=False, plan_v=flat_plan(0.0)))
    self.assertTrue(p.model_gate.on)
    for _ in range(p.model_gate.stop_hold_n + p.model_gate.hold_n + 3):
      p.update(make_sm(a_e2e=0.3, v_ego=0.4, should_stop_e2e=False, plan_v=flat_plan(0.0)))
    self.assertFalse(p.model_gate.on)

  def test_mode_3_planner_hands_the_cars_own_acceleration_to_the_gate(self):
    # the final crawl: the model's request turns positive while the car still brakes. The planner must hand carState.aEgo to the gate: with
    # the car braking (-0.5) the gate holds, with the car no longer braking (0.0) the same request is a go and the gate lets go
    FakeMpc.a_mpc = -2.0
    for a_ego, held in ((-0.5, True), (0.0, False)):
      with self.subTest(a_ego=a_ego):
        p = planner(3)
        for _ in range(40):
          p.update(make_sm(a_e2e=-0.4, v_ego=0.2, should_stop_e2e=True, plan_v=flat_plan(0.0), a_ego=-0.5))
        self.assertTrue(p.model_gate.on)
        for _ in range(p.model_gate.stop_hold_n + p.model_gate.hold_n + 3):
          p.update(make_sm(a_e2e=0.3, v_ego=0.4, should_stop_e2e=False, plan_v=flat_plan(0.0), a_ego=a_ego))
        self.assertEqual(p.model_gate.on, held)

  def test_mode_3_should_stop_only_while_the_gate_is_open(self):
    FakeMpc.a_mpc = -2.0  # the optimizer and the cruise law (a_cruise about 0 at the set speed) would stop the car at 0.1 m/s
    p = run(3, prime=True, a_e2e=0.3, v_ego=0.1, v_cruise_kph=0.36, should_stop_e2e=False)
    self.assertFalse(p.model_gate.on)
    self.assertLess(p.a_cruise, 0.1)
    self.assertFalse(p.output_should_stop)  # the cruise law's own stop does not hold the car
    p = run(3, a_e2e=-0.5, v_ego=0.1, should_stop_e2e=True)
    self.assertTrue(p.model_gate.on)
    self.assertTrue(p.output_should_stop)
    p = run(3, n=60, a_e2e=-0.5, v_ego=0.1, should_stop_e2e=True)
    p.update(make_sm(a_e2e=0.3, v_ego=0.1, should_stop_e2e=False))  # the model lets go: the gate holds for its hold time, then it is off
    for _ in range(p.model_gate.hold_n + 5):
      p.update(make_sm(a_e2e=0.3, v_ego=0.1, should_stop_e2e=False, plan_v=flat_plan(3.0)))  # the plan shows a go
    self.assertFalse(p.model_gate.on)
    self.assertFalse(p.output_should_stop)  # (after the planner's own two-frame release debounce)
    FakeMpc.a_mpc = -2.0
    p = run(0, a_e2e=0.3, v_ego=0.1, should_stop_e2e=False)
    self.assertTrue(p.output_should_stop)  # mode 0: any candidate

  def test_mode_3_forced_slow_down_brakes_with_the_gate_closed_and_open(self):
    FakeMpc.a_mpc = -2.0
    for plan, name in ((flat_plan(20.0), 'closed'), (stop_plan(20.0), 'open')):
      with self.subTest(gate=name):
        p = run(3, n=30, a_e2e=0.3, force_decel=True, plan_v=plan)
        self.assertEqual(p.model_gate.on, name == 'open')
        self.assertEqual(p.mpc.source, Source.cruise)
        self.assertLess(p.output_a_target, 0.0)
        self.assertAlmostEqual(p.output_a_target, p.a_cruise, places=6)  # the optimizer (-2.0) still does not count
        self.assertGreater(p.output_a_target, -1.3)  # the cruise law's forced-decel floor is -1.2
    # a model request lower than the cruise law stays the output while the gate is open
    p = run(3, n=30, a_e2e=-1.2 - 0.5, force_decel=True, plan_v=stop_plan(20.0))
    self.assertAlmostEqual(p.output_a_target, -1.7, places=6)
    # the cruise law's stop counts under the forced slow-down (as in mode 0)
    p = run(3, n=30, a_e2e=0.3, force_decel=True, v_ego=0.1)
    self.assertTrue(p.output_should_stop)

  def test_mode_3_gate_resets_with_the_planner(self):
    FakeMpc.a_mpc = -2.0
    p = run(3, n=20, a_e2e=-0.5, plan_v=stop_plan(20.0))
    self.assertTrue(p.model_gate.on)
    sm = make_sm(a_e2e=-0.5, plan_v=stop_plan(20.0))
    sm['controlsState'].longControlState = 'off'  # long control off: the planner resets
    p.update(sm)
    self.assertFalse(p.model_gate.on or p.model_gate._count >= p.model_gate.open_n)

  def test_mode_3_gate_stays_closed_and_quiet_while_not_engaged(self):
    FakeMpc.a_mpc = -2.0
    p = planner(3)
    with mock.patch('openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_model_gate.cloudlog.info') as info:
      for _ in range(100):
        sm = make_sm(a_e2e=-0.5, v_ego=0.0, should_stop_e2e=True, plan_v=stop_plan(0.0))
        sm['controlsState'].longControlState = 'off'  # long control off: the planner resets at every step
        p.update(sm)
    self.assertFalse(p.model_gate.on)
    self.assertEqual(info.call_count, 0)  # no log line at 20 Hz while the driver drives
    self.assertFalse(p.output_should_stop)

  def test_mode_3_still_runs_the_optimizer(self):
    FakeMpc.a_mpc = -2.0
    p = run(3, a_e2e=0.3)
    self.assertAlmostEqual(float(p.a_desired_trajectory[0]), -2.0, places=6)  # the published trajectory is the optimizer's
    self.assertTrue(np.all(p.v_desired_trajectory == p.v_desired_trajectory))

  def test_modes_0_1_2_output_is_the_lowest_candidate_on_random_steps(self):
    # a reference built from the pieces: the lead optimizer's, the cruise law's and the boosted model's candidate, each in the planner's own
    # state; many random steps, all three modes the same, the boost applied (standard / aggressive) and no gate involved
    rng = np.random.default_rng(7)
    planners = [planner(m) for m in (0, 1, 2)]
    boost = lp.AccelBoost()
    curve = lp.CurveSpeed(0.05)
    stop_hold = StopHold()  # the planner debounces the release of shouldStop by two frames
    for step in range(600):
      v_ego = float(rng.uniform(0.0, 33.0))
      kw = {'v_ego': v_ego, 'a_e2e': float(rng.uniform(-2.5, 1.5)), 'should_stop_e2e': bool(rng.random() < 0.1),
            'force_decel': bool(rng.random() < 0.1), 'v_cruise_kph': float(rng.uniform(20.0, 130.0)),
            'plan_v': [max(0.0, v_ego * float(rng.uniform(0.0, 1.3))) for _ in range(ModelConstants.IDX_N)],
            'personality': [log.LongitudinalPersonality.relaxed, log.LongitudinalPersonality.standard,
                            log.LongitudinalPersonality.aggressive][int(rng.integers(3))]}
      FakeMpc.a_mpc = float(rng.uniform(-3.0, 2.0))
      outs = []
      for p in planners:
        sm = make_sm(**kw)
        p.update(sm)
        outs.append((p.output_a_target, p.output_should_stop, p.mpc.source))
      sm = make_sm(**kw)
      off = curve.update(sm['modelV2'], 0.0)
      e2e = boost.update(sm, kw['a_e2e'] + off, off)
      p = planners[0]
      mpc = lp.get_accel_from_plan(p.v_desired_trajectory, p.a_desired_trajectory, lp.CONTROL_N_T_IDX, action_t=p.CP.longitudinalActuatorDelay + 0.05)
      expected = float(np.clip(min(mpc, p.a_cruise, e2e), lp.ACCEL_MIN, lp.ACCEL_MAX))
      expected_stop = stop_hold.update(any((lp.should_stop(v_ego, mpc), lp.should_stop(v_ego, p.a_cruise), kw['should_stop_e2e'])))
      for o in outs:
        self.assertAlmostEqual(o[0], expected, places=5, msg=f'step {step}')
        self.assertEqual(o[1], expected_stop, msg=f'step {step}')
      self.assertEqual(outs[0][2], outs[1][2])
      self.assertEqual(outs[0][2], outs[2][2])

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
    self.assertAlmostEqual(plan.aTarget, p.a_cruise, places=5)  # plain cruising: the gate is closed, the cruise law is the output
    self.assertEqual(plan.longitudinalPlanSource, Source.cruise)


if __name__ == "__main__":
  unittest.main()
