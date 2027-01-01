"""
The planner's output in the stock-like cruise modes (HyundaiStockLikeAcc 0 / 1 / 3; the retired 2 reads as 0).
Modes 0 and 1: the lowest of the lead optimizer's, the cruise law's and the driving model's candidates (unchanged).
Mode 3 (controller 4): the cruise law toward the set speed; the driving model's candidate (desired acceleration plus the curve offset,
no accel boost) joins only while the model gate (stock_acc_model_gate.py) is open, i.e. while the model plans a slowdown. Under a forced
slow-down (driver monitoring) the cruise law brakes in both states. The lead optimizer is a fake here (its solver needs a build), so the
test sets its candidate directly.
"""
import copy
import json
import sys
import types
import unittest
from unittest import mock

import numpy as np

from openpilot.cereal import log, messaging
from opendbc.car import structs
from opendbc.car.interfaces import ACCEL_MIN
from opendbc.sunnypilot.car.hyundai.stock_acc import params as P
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
from openpilot.sunnypilot.selfdrive.controls.lib import stock_acc_urgency as U
from openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_urgency import StockAccUrgentRelease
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
    self.updated, self.valid = dict.fromkeys(('lateralTorqueParameters',), False), dict.fromkeys(('lateralTorqueParameters',), False)
    self.alive = {'carOutput': False}  # (the car controller's request is not known unless the test sends it)

  def __missing__(self, key):
    self[key] = getattr(messaging.new_message(key), key)
    self.logMonoTime[key] = 0
    return self[key]

  def all_checks(self, *a, **k):
    return True


def make_sm(v_ego=20.0, a_e2e=0.3, should_stop_e2e=False, force_decel=False, v_cruise_kph=100.0, plan_v=None, personality=None, a_ego=0.0, plan_a=None,
            lead=None, enabled=True):
  sm = SM()
  cs = messaging.new_message('carState').carState
  cs.vEgo, cs.aEgo, cs.vCruise, cs.vCruiseCluster = v_ego, a_ego, v_cruise_kph, v_cruise_kph
  sm['carState'] = cs
  ctl = messaging.new_message('controlsState').controlsState
  ctl.longControlState = 'pid'
  ctl.forceDecel = force_decel
  sm['controlsState'] = ctl
  sd = messaging.new_message('selfdriveState').selfdriveState
  sd.enabled = enabled
  sd.personality = log.LongitudinalPersonality.relaxed if personality is None else personality  # relaxed: no accel boost
  sm['selfdriveState'] = sd
  md = messaging.new_message('modelV2').modelV2
  for field in ('position', 'velocity', 'acceleration', 'orientation', 'orientationRate'):
    xyz = getattr(md, field)
    xyz.t = list(ModelConstants.T_IDXS)
    xyz.x = [v_ego * t for t in ModelConstants.T_IDXS] if field == 'position' else [0.0] * ModelConstants.IDX_N
    if field == 'velocity':  # the model's plan: the car's speed all along (plain cruising) unless the test gives another plan
      xyz.x = [float(v_ego)] * ModelConstants.IDX_N if plan_v is None else [float(x) for x in plan_v]
    if field == 'acceleration' and plan_a is not None:  # the model's planned accelerations (urgent braking reads them)
      xyz.x = [float(x) for x in plan_a]
    xyz.y = [0.0] * ModelConstants.IDX_N
    xyz.z = [0.0] * ModelConstants.IDX_N
  md.action.desiredAcceleration = a_e2e
  md.action.shouldStop = should_stop_e2e
  sm['modelV2'] = md
  if lead is not None:  # radarState.leadOne: dict of present, dRel, vRel, vLead, aLeadK
    rs = messaging.new_message('radarState').radarState
    for k, v in lead.items():
      setattr(rs.leadOne, k, v)
    sm['radarState'] = rs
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
  assert mode in (0, 1, 3)
  if mode >= 1:
    CP_SP.flags |= HyundaiFlagsSP.STOCK_LIKE_ACC.value
  if mode == 3:
    CP_SP.flags |= HyundaiFlagsSP.STOCK_LIKE_ACC_MODEL.value
  with mock.patch.object(lp, 'LongitudinalMpc', FakeMpc):
    return lp.LongitudinalPlanner(CP.as_reader(), CP_SP)


def tuned_planner(tune, mode=3):
  """the planner with this text of the live tune"""
  with mock.patch.object(lp, 'Params') as params:
    params.return_value.get.return_value = tune
    return planner(mode)


def run(mode, n=10, prime=False, tune=None, **kw):
  p = tuned_planner(tune, mode)
  if prime:  # the planner starts engaged at the car's speed with no acceleration, as after a few seconds of cruising
    p.v_desired_filter.x = kw.get('v_ego', 20.0)
  for _ in range(n):
    p.update(make_sm(**kw))
  return p


def hard_plan(a=-3.5, i=10):
  """a model plan that brakes hard from the point i on (0.98 s for i = 10)"""
  return [0.0] * i + [a] * (ModelConstants.IDX_N - i)


class TestUrgentBraking(unittest.TestCase):
  """controller 4's urgent braking (stock_acc_urgency.py): the bound on the planner's request and the urgency that is published"""

  def tearDown(self):
    FakeMpc.a_mpc = 0.0

  def run_hard(self, mode, n=6, tune=None, **kw):
    with mock.patch.object(lp, 'Params') as P:
      P.return_value.get.return_value = tune
      p = planner(mode)
    for _ in range(n):
      p.update(make_sm(plan_a=hard_plan(), a_e2e=-0.4, **kw))
    return p

  def test_off_in_modes_0_1(self):
    for mode in (0, 1):
      p = self.run_hard(mode)
      self.assertIsNone(p.urgent_rule)
      self.assertEqual(p.urgency, 0.0)
      q = run(mode, n=6, a_e2e=-0.4)  # the same without the hard plan: the same output
      self.assertAlmostEqual(p.output_a_target, q.output_a_target, places=9)

  def test_mode_3_lowers_the_request(self):
    p = self.run_hard(3)
    self.assertIsNotNone(p.urgent_rule)
    u = p.urgent_rule.u
    self.assertAlmostEqual(u, 0.6, places=9)  # no lead: 0.6 x the plan urgency of 1
    self.assertEqual(p.urgency, u)
    self.assertAlmostEqual(p.urgent_rule.hard2, -3.5, places=6)
    # the same planner with the rule off gives the request before the rule: a_pre. The rule: a_pre + u x (hard2 - a_pre)
    q = self.run_hard(3, tune='{"urgent": false}')
    a_pre = float(q.output_a_target)
    self.assertGreater(a_pre, -1.0)
    self.assertAlmostEqual(p.output_a_target, a_pre + u * (-3.5 - a_pre), delta=0.01)  # (the planner's own state follows its earlier output: not exact)
    self.assertLess(p.output_a_target, a_pre)

  def test_a_plan_that_asks_for_more_than_the_request_changes_nothing(self):
    # within 2 s the plan accelerates (+0.9) and the hard part is later than 2 s: u is on, but the request (about +0.5) is already below hard2
    plan_a = [0.9] * 15 + [-3.5] * 18
    with mock.patch.object(lp, 'Params') as P:
      P.return_value.get.return_value = '{"urgent_release": false}'  # the rule alone (the hold after it also limits this rising request)
      q = planner(3)
      P.return_value.get.return_value = '{"urgent": false}'
      r = planner(3)
    for _ in range(6):
      q.update(make_sm(plan_a=plan_a))
      r.update(make_sm(plan_a=plan_a))
    self.assertGreater(q.urgency, 0.0)
    self.assertAlmostEqual(q.urgent_rule.hard2, 0.9, places=6)
    self.assertLess(r.output_a_target, 0.9)
    self.assertAlmostEqual(q.output_a_target, r.output_a_target, places=9)

  def test_urgency_needs_two_frames_and_goes_at_once(self):
    with mock.patch.object(lp, 'Params') as P:
      P.return_value.get.return_value = None
      p = planner(3)
    p.update(make_sm(plan_a=hard_plan(), a_e2e=-0.4))
    self.assertEqual(p.urgency, 0.0)
    p.update(make_sm(plan_a=hard_plan(), a_e2e=-0.4))
    self.assertGreater(p.urgency, 0.0)
    p.update(make_sm(a_e2e=-0.4))
    self.assertEqual(p.urgency, 0.0)

  def test_the_radar_lead_confirms_it(self):
    steady = {'present': True, 'dRel': 30.0, 'vRel': 0.0, 'vLead': 20.0, 'aLeadK': 0.0}
    closing = {'present': True, 'dRel': 25.0, 'vRel': -12.0, 'vLead': 8.0, 'aLeadK': -3.0}
    self.assertAlmostEqual(self.run_hard(3, lead=steady).urgency, 0.3, places=9)
    self.assertAlmostEqual(self.run_hard(3, lead=closing).urgency, 1.0, places=9)

  def test_each_radar_field_reaches_the_confirmation(self):
    """the planner's call into StockAccUrgency passes (v_ego, present, dRel, vRel, vLead, aLeadK). The lead tests above saturate (the confirmation
    is 1 or at its floor), so swapping vRel and vLead, passing 0 for v_ego or dropping aLeadK would pass them. This case has a mid-range
    confirmation that moves with each of them (a code review on 12-19 found this untested)."""
    from openpilot.sunnypilot.selfdrive.controls.lib import stock_acc_urgency as S
    v, d, vrel, vlead, al = 18.0, 100.0, -6.0, 12.0, -0.8
    want = S.confirmation(True, d, S.radar_need(v, d, vrel, vlead, al))
    self.assertAlmostEqual(want, 0.625, places=6)
    for swapped in (S.radar_need(v, d, vlead, vrel, al), S.radar_need(0.0, d, vrel, vlead, al), S.radar_need(v, d, vrel, vlead, 0.0)):
      self.assertNotAlmostEqual(S.confirmation(True, d, swapped), want, places=3)  # each wrong wiring would give another value
    lead = {'present': True, 'dRel': d, 'vRel': vrel, 'vLead': vlead, 'aLeadK': al}
    p = self.run_hard(3, n=6, v_ego=v, lead=lead)
    self.assertAlmostEqual(p.urgency, want, places=6)  # u_plan = 1

  def test_the_published_request_never_goes_below_accel_min(self):
    """the urgent rule lowers the request toward the model's hardest planned braking: a plan of -6 m/s^2 with a closing lead (u = 1) would give
    about -6, and the planner's output stays at ACCEL_MIN (-3.5) all the same"""
    closing = {'present': True, 'dRel': 25.0, 'vRel': -12.0, 'vLead': 8.0, 'aLeadK': -3.0}
    with mock.patch.object(lp, 'Params') as P:
      P.return_value.get.return_value = None
      p = planner(3)
    for _ in range(8):
      p.update(make_sm(plan_a=hard_plan(-6.0), a_e2e=-0.4, lead=closing))
    self.assertAlmostEqual(p.urgency, 1.0, places=9)
    self.assertAlmostEqual(p.urgent_rule.hard2, -6.0, places=6)  # the rule asked for -6 ...
    self.assertEqual(p.output_a_target, ACCEL_MIN)  # ... and the clip holds the output
    self.assertEqual(ACCEL_MIN, -3.5)

  def test_the_kill_switch(self):
    for tune, on in ((None, True), ('{"glide": true}', True), ('{"urgent": false}', False), ('{"glide": true, "urgent": false}', False)):
      with self.subTest(tune=tune):
        p = self.run_hard(3, tune=tune)
        self.assertEqual(p.urgent_rule is not None, on)
        self.assertEqual(p.urgency > 0.0, on)
        if not on:
          q = run(3, n=6, a_e2e=-0.4)
          self.assertAlmostEqual(p.output_a_target, q.output_a_target, places=9)

  def test_an_unreadable_param_leaves_it_on(self):
    with mock.patch.object(lp, 'Params', side_effect=RuntimeError("no params")):
      p = planner(3)
    self.assertIsNotNone(p.urgent_rule)

  def test_it_is_reset_while_not_engaged(self):
    with mock.patch.object(lp, 'Params') as P:
      P.return_value.get.return_value = None
      p = planner(3)
    for _ in range(4):
      p.update(make_sm(plan_a=hard_plan(), a_e2e=-0.4))
    self.assertGreater(p.urgency, 0.0)
    sm = make_sm(plan_a=hard_plan(), a_e2e=-0.4)
    sm['controlsState'].longControlState = 'off'
    p.update(sm)
    self.assertEqual(p.urgency, 0.0)
    self.assertEqual(p.urgent_rule.u, 0.0)
    p.update(make_sm(plan_a=hard_plan(), a_e2e=-0.4))
    self.assertEqual(p.urgency, 0.0)  # the first engaged frame again needs a second one

  def test_the_urgency_is_published(self):
    p = self.run_hard(3)
    sent = []
    pm = types.SimpleNamespace(send=lambda name, msg: sent.append((name, msg)))
    sm = make_sm(plan_a=hard_plan(), a_e2e=-0.4)
    p.publish_longitudinal_plan_sp(sm, pm)
    name, msg = sent[-1]
    self.assertEqual(name, 'longitudinalPlanSP')
    self.assertAlmostEqual(msg.longitudinalPlanSP.urgency, p.urgency, places=6)
    self.assertGreater(msg.longitudinalPlanSP.urgency, 0.0)
    q = run(3, n=3)
    sent.clear()
    q.publish_longitudinal_plan_sp(make_sm(), pm)
    self.assertEqual(sent[-1][1].longitudinalPlanSP.urgency, 0.0)


class TestUrgentRelease(unittest.TestCase):
  """the hold and the slow rise after urgent braking (StockAccUrgentRelease): on with the urgent rule, off with {"urgent_release": false}"""

  def tearDown(self):
    FakeMpc.a_mpc = 0.0

  def planner(self, tune=None, mode=3):
    with mock.patch.object(lp, 'Params') as params:
      params.return_value.get.return_value = tune
      return planner(mode)

  def flicker(self, p, n=40, on=3, off=3, **kw):
    """the hard plan comes and goes (frames on / off); returns the outputs and the urgencies"""
    out = []
    for k in range(n):
      p.update(make_sm(plan_a=hard_plan() if k % (on + off) < on else None, a_e2e=-0.4, **kw))
      out.append((float(p.output_a_target), p.urgency))
    return np.array(out)

  def test_no_let_go_in_a_flicker_then_a_slow_rise(self):
    p, q = self.planner(), self.planner('{"urgent_release": false}')
    a, b = self.flicker(p), self.flicker(q)
    np.testing.assert_array_equal(a[:, 1], b[:, 1])  # the urgency goes out unchanged
    first = int(np.argmax(a[:, 1] > 0))
    self.assertGreater(np.diff(b[first:, 0]).max(), 1.0)  # without it the request lets go at each gap ...
    self.assertLessEqual(np.diff(a[first + 1:, 0]).max(), 0.05 + 1e-6)  # ... with it never faster than 1.0 m/s^3
    self.assertLess(a[first + 1:, 0].max(), -1.0)  # (the cruise law asks for more all the time here, so the request may creep up)
    self.assertGreater(b[first + 1:, 0].max(), 0.0)
    low = a[-1, 0]
    rise = []
    for _ in range(100):
      p.update(make_sm(a_e2e=-0.4))
      rise.append(float(p.output_a_target))
    self.assertLessEqual(np.diff([low] + rise).max(), 0.05 + 1e-6)
    self.assertIsNone(p.urgent_release.held)  # it has caught up and is out of the way

  def test_hold_time_and_rise_of_the_class(self):
    r = StockAccUrgentRelease()
    self.assertEqual((r.hold_frames, r.dt), (6, 0.05))
    self.assertEqual([r.update(-2.0, 0.6, 20.0, False) for _ in range(2)], [-2.0, -2.0])
    out = [r.update(-0.5, 0.0, 20.0, False) for _ in range(40)]
    self.assertEqual(out[:6], [-2.0] * 6)
    np.testing.assert_allclose(out[6:36], np.minimum(-2.0 + 0.05 * np.arange(1, 31), -0.5), atol=1e-9)
    self.assertEqual(out[36:], [-0.5] * 4)
    self.assertIsNone(r.held)
    self.assertEqual(r.update(1.0, 0.0, 20.0, False), 1.0)  # without the rule nothing is held

  def test_the_hold_counts_from_the_lowest_request_that_can_be_sent(self):
    self.assertEqual(U.RELEASE_A_MIN, ACCEL_MIN)
    r = StockAccUrgentRelease()
    self.assertEqual([r.update(-6.0, 1.0, 20.0, False) for _ in range(2)], [-6.0, -6.0])  # below the limit it passes the request on (the planner clips)
    self.assertEqual(r.update(-0.5, 0.0, 20.0, False), ACCEL_MIN)

  def test_never_above_its_input_and_untouched_outside_its_range(self):
    rng = np.random.default_rng(2)
    r = StockAccUrgentRelease()
    held = 0
    for _ in range(20000):
      a, u, v = float(rng.uniform(-6, 2)), float(rng.choice([0.0, 0.0, 0.0, 0.5, 1.0])), float(rng.choice([3.99, 4.0, 20.0, 20.0, 20.0, 20.0]))
      gas = bool(rng.random() < 0.05)
      out = r.update(a, u, v, gas)
      self.assertLessEqual(out, a)
      if gas or v < 4.0:
        self.assertEqual(out, a)
        self.assertIsNone(r.held)
      held += out < a
    self.assertGreater(held, 1000)

  def test_values_that_are_not_finite_clear_it(self):
    for a, v in ((float('nan'), 20.0), (float('-inf'), 20.0), (-0.5, float('nan')), (-0.5, float('inf'))):
      r = StockAccUrgentRelease()
      r.update(-2.0, 1.0, 20.0, False)
      np.testing.assert_equal(r.update(a, 1.0, v, False), a)
      self.assertIsNone(r.held)

  def test_the_planner_resets_it(self):
    for how in ('none', 'reset', 'gas', 'override', 'slow'):
      with self.subTest(how=how):
        p = self.planner()
        self.flicker(p, n=6, on=6)
        q = copy.deepcopy(p)
        q.urgent_release = None
        sm = make_sm(a_e2e=-0.4, v_ego=3.9 if how == 'slow' else 20.0)
        if how == 'reset':
          sm['controlsState'].longControlState = 'off'
        elif how == 'gas':
          sm['carState'].gasPressed = True
        elif how == 'override':
          sm['carControl'].cruiseControl.override = True
        p.update(sm)
        q.update(sm)
        self.assertEqual(p.urgent_release.held is None, how != 'none')
        if how == 'none':
          self.assertLess(p.output_a_target, q.output_a_target - 1.0)
        else:
          self.assertEqual(p.output_a_target, q.output_a_target)

  def test_never_above_the_same_planner_without_it(self):
    # random frames with the stop, urgent and curve rules at work: on every frame the output is never above what the same planner (same state)
    # gives without the hold, and all else is equal. The planner is copied on each frame, so this shows one frame's choice only and cannot see an
    # effect of the hold on later frames; test_never_above_key_off_over_many_frames shows that
    rng = np.random.default_rng(3)
    held = 0
    p = self.planner('{"curve_speed": true}')
    for k in range(600):
      v = float(rng.uniform(3, 30))
      kw = {'v_ego': v, 'a_e2e': float(rng.uniform(-2, 1)), 'a_ego': float(rng.uniform(-2, 1))}
      if rng.random() < 0.5:
        kw['plan_a'] = hard_plan(float(rng.uniform(-5, -1)))
      if rng.random() < 0.3:
        kw['plan_v'] = stop_plan(v)
      q = copy.deepcopy(p)
      q.urgent_release = None
      sm = make_sm(**kw)
      sm['modelV2'].orientationRate.z = [float(rng.choice([0.0, 0.05, 0.12]))] * ModelConstants.IDX_N
      p.update(sm)
      q.update(sm)
      self.assertLessEqual(p.output_a_target, q.output_a_target, k)
      self.assertEqual((p.output_should_stop, p.mpc.source, p.urgency), (q.output_should_stop, q.mpc.source, q.urgency))
      held += p.output_a_target < q.output_a_target
    self.assertGreater(held, 50)

  def drive_pair(self, frames, curve_speed=True):
    """key on and key off, each with its own state over all frames: with the curve speed rule on and plan_drop off, or the defaults (the other way
    round). Rows: output on, output off, urgency, curve rule active"""
    tune = {'curve_speed': True, 'plan_drop': False} if curve_speed else {}
    on, off = self.planner(json.dumps(tune)), self.planner(json.dumps({**tune, 'urgent_release': False}))
    self.assertEqual((on.curve_rule is not None, on.model_gate.plan_drop), (curve_speed, not curve_speed))
    on.v_desired_filter.x = off.v_desired_filter.x = 20.0  # engaged at the car's speed
    out = []
    for kw in frames:
      yaw, gas = kw.pop('yaw', 0.0), kw.pop('gas', False)
      for p in (on, off):
        sm = make_sm(**kw)
        sm['modelV2'].orientationRate.z = [yaw if t >= 1.5 else 0.0 for t in ModelConstants.T_IDXS]
        sm['carState'].gasPressed = gas
        p.update(sm)
      self.assertEqual(on.urgency, off.urgency)
      # the hold changes the output only: the planner's own state is the key-off planner's
      self.assertAlmostEqual(on.a_cruise, off.a_cruise, delta=1e-9)
      self.assertAlmostEqual(on.v_desired_filter.x, off.v_desired_filter.x, delta=1e-9)
      out.append((float(on.output_a_target), float(off.output_a_target), on.urgency, off.curve_rule is not None and off.curve_rule.active))
    return np.array(out, dtype=float)

  def test_never_above_key_off_on_random_drives(self):
    for moves in (False, True):  # the set speed stays / moves during the drive
      lower = lower_default = 0
      for seed in range(6):
        with self.subTest(moves=moves, seed=seed):
          rng = np.random.default_rng(seed)
          v, vset, hard, yaw, stop, frames = 20.0, 80.0, 0.0, 0.0, False, []
          for k in range(600):
            v = float(np.clip(v + rng.normal(0, 0.05), 5, 30))
            if rng.random() < 0.15:
              hard = float(rng.choice([0, 0, 0, -2, -2.5, -3.5]))
            if rng.random() < 0.04:
              yaw = float(rng.choice([0, 0, 0.1, 0.15, 0.25]))
            if rng.random() < 0.03:
              stop = bool(rng.integers(0, 2))
            if moves and rng.random() < 0.03:
              vset = float(rng.uniform(50, 100))
            frames.append({'v_ego': v, 'v_cruise_kph': vset, 'a_e2e': float(-0.5 + 0.3 * np.sin(k / 15)), 'yaw': yaw,
                           'plan_a': hard_plan(hard) if hard else None, 'plan_v': stop_plan(v) if stop else None, 'gas': bool(rng.random() < 0.003)})
          x = self.drive_pair(copy.deepcopy(frames))
          self.assertLessEqual((x[:, 0] - x[:, 1]).max(), 1e-9)
          lower += np.sum(x[:, 0] < x[:, 1] - 0.1)
          x = self.drive_pair(frames, curve_speed=False)
          self.assertLessEqual((x[:, 0] - x[:, 1]).max(), 1e-9)
          lower_default += np.sum(x[:, 0] < x[:, 1] - 0.1)
      self.assertGreater(lower, 1000)
      self.assertGreater(lower_default, 1000)

  def test_never_above_key_off_over_many_frames(self):
    # a curve need that drops out for a while, an urgent flicker just before it drops out (the hold must not end the curve speed rule)
    for gap in (22, 26, 30, 36, 44):
      with self.subTest(gap=gap):
        x = self.drive_pair([{'yaw': 0.0 if 80 <= k < 80 + gap else 0.25, 'a_e2e': -0.4, 'plan_a': hard_plan() if 72 <= k < 75 or 77 <= k < 80 else None}
                   for k in range(200)])
        self.assertTrue(x[70, 3])
        self.assertGreater(np.sum(x[:, 0] < x[:, 1] - 0.1), 5)  # the hold is at work
        self.assertLessEqual((x[:, 0] - x[:, 1]).max(), 1e-9)

    # 20 s of flicker without a curve, near the set speed (the cruise law must not ask for more because of the hold)
    for vset in (72.0, 74.0, 90.0):
      with self.subTest(vset=vset):
        x = self.drive_pair([{'v_cruise_kph': vset, 'a_e2e': -0.4, 'plan_a': hard_plan(-2.5) if k % 9 < 4 else None} for k in range(400)])
        self.assertGreater(np.sum(x[:, 0] < x[:, 1] - 0.1), 100)
        self.assertLessEqual((x[:, 0] - x[:, 1]).max(), 1e-9)

    # the urgency is on but the rule lowers nothing (the plan accelerates within 2 s) while the request rises
    x = self.drive_pair([{'v_cruise_kph': 100.0, 'plan_a': [1.9] * 15 + [-3.5] * 18} for _ in range(40)])
    self.assertGreater(x[2:, 2].min(), 0.0)
    self.assertLessEqual((x[:, 0] - x[:, 1]).max(), 1e-9)
    self.assertGreater(x[-1, 0], x[2, 0] + 0.5)
    self.assertLessEqual(np.diff(x[2:, 0]).max(), 0.05 + 1e-6)

  def test_the_kill_switches(self):
    for tune, on in ((None, True), ('{"urgent_release": true}', True), ('{"urgent_release": false}', False), ('{"urgent": false}', False),
                     ('{"urgent": false, "urgent_release": true}', False), ('not json', True), ('{"urgent_release": 0}', True)):
      with self.subTest(tune=tune):
        p = self.planner(tune)
        self.assertEqual(p.urgent_release is not None, on)
        self.assertEqual(p.urgent_rule is not None, tune is None or '"urgent": false' not in tune)
    for mode in (0, 1):
      self.assertIsNone(self.planner(mode=mode).urgent_release)
    with mock.patch.object(lp, 'Params', side_effect=RuntimeError("no params")):
      self.assertIsNotNone(planner(3).urgent_release)


class TestGlide(unittest.TestCase):
  """the glide before a planned slowdown (StockAccGlide): on by default in mode 3, off with {"glide": false}"""

  def planner(self, tune=None, mode=3):
    with mock.patch.object(lp, 'Params') as params:
      params.return_value.get.return_value = tune
      p = planner(mode)
    p.v_desired_filter.x = 12.0  # engaged at the car's speed
    return p

  def test_the_switch(self):
    for tune, on in ((None, True), ('{"glide": true}', True), ('{"glide": 0}', True), ('{"glide": false}', False)):
      self.assertEqual(self.planner(tune).glide is not None, on, tune)
    for mode in (0, 1):
      self.assertIsNone(self.planner(mode=mode).glide)
    with mock.patch.object(lp, 'Params', side_effect=RuntimeError("no params")):
      self.assertIsNotNone(planner(3).glide)

  def approach(self, tune=None, short=True, gap=None, v0=8.5, xs=150.0, a_model=-0.2, late=30.0, v_low=2.6):
    """a car (lag 0.5 s) drives to a stop place xs m ahead. The plan slows to a roll of v_low there and shows the stop only from `late` m on; the model
    asks for a_model all along. gap (m, s): a flat plan for that time, from that distance on. Returns (stopped, speed at arming, gate closed)"""
    p = self.planner(tune)
    p.v_desired_filter.x = v = v0
    x = a = 0.0
    armed = gap_t = None
    closed = False
    for k in range(900):
      left = xs - x
      if gap is not None and gap_t is None and left <= gap[0]:
        gap_t = k * 0.05
      flat = gap_t is not None and k * 0.05 < gap_t + gap[1]
      low = min(0.0 if left <= late else v_low, v)
      b = max((v * v - low * low) / 2 / max(left, 0.5), 0.01)
      t_low = (v - low) / b
      braking = T_PLAN < t_low
      vel = np.where(braking, v - b * T_PLAN, low)
      pos = np.where(braking, v * T_PLAN - b * T_PLAN ** 2 / 2, left + low * (T_PLAN - t_low))
      if flat or left <= 0:
        vel, pos = np.full(len(T_PLAN), v), v * T_PLAN
      sm = make_sm(v_ego=v, a_ego=a, a_e2e=a_model, v_cruise_kph=min(v0, v) * 3.6, plan_v=vel)
      sm['modelV2'].position.x = pos.tolist()
      if not short and p.glide is not None:
        p.glide._clear_short()
      p.update(sm)
      closed |= flat and not p.model_gate.on
      if armed is None and p.stop_target_state in (1.0, 2.0):
        armed = v
      a += (float(p.output_a_target) - a) * 0.1
      v = max(v + a * 0.05, 0.0)
      x += v * 0.05
      if v < 0.02 or x > xs + 8:
        break
    return v < 0.3 and x < xs + 1, armed, closed

  def test_a_glide_does_not_take_a_stop_away(self):
    # the review of 12-22: the model already asks for a light braking, so the glide brings the car below the arming speed of the early braking (6 m/s)
    # before the plan shows the stop
    # (plan_drop off: it slows the car before the plan shows the stop too, and has its own allowance; TestPlanDrop tests that one)
    stopped, armed, _ = self.approach('{"plan_drop": false, "glide": false}')
    self.assertTrue(stopped and armed > 6.0)
    stopped, armed, _ = self.approach('{"plan_drop": false}')
    self.assertTrue(stopped and armed < 6.0)
    self.assertEqual(self.approach('{"plan_drop": false}', short=False)[:2], (False, None))  # (the planner without glide.short: the stop is lost)
    for tune in ('{}', '{"glide": false}'):  # with plan_drop (the default)
      self.assertTrue(self.approach(tune)[0], tune)

  def test_nor_after_a_gap_in_the_plan(self):
    kw = {'gap': (50.0, 2.0)}  # (the gate holds for 1.5 s, so it closes)
    self.assertTrue(self.approach('{"plan_drop": false, "glide": false}', **kw)[0])
    stopped, armed, closed = self.approach('{"plan_drop": false}', **kw)
    self.assertTrue(stopped and closed and armed < 6.0)
    self.assertEqual(self.approach('{"plan_drop": false}', short=False, **kw)[:2], (False, None))
    for tune in ('{}', '{"glide": false}'):  # with plan_drop (the default)
      self.assertTrue(self.approach(tune, **kw)[0], tune)

  def test_never_above_the_planner_without_it_and_nothing_else_moves(self):
    # each planner keeps its own state over all frames; the hold after urgent braking and the curve speed rule are at work too
    lower = both = 0
    for seed in range(4):
      rng = np.random.default_rng(seed)
      on, off = self.planner('{"curve_speed": true}'), self.planner('{"curve_speed": true, "glide": false}')
      v, plan, hard, yaw = 12.0, 0, 0.0, 0.0
      for k in range(600):
        v = float(np.clip(v + rng.normal(0, 0.05), 5, 20))
        plan = int(rng.integers(0, 3)) if rng.random() < 0.03 else plan  # flat / a stop / a deep slowdown that is not a stop
        hard = float(rng.choice([0, 0, 0, -2.5])) if rng.random() < 0.1 else hard
        yaw = float(rng.choice([0, 0, 0.2])) if rng.random() < 0.04 else yaw
        gas, off_frame, lead = rng.random() < 0.003, rng.random() < 0.003, {'present': True, 'dRel': 50.0} if k % 200 > 170 else None
        for p in (on, off):
          sm = make_sm(v_ego=v, v_cruise_kph=45.0, a_e2e=float(-0.2 + 0.3 * np.sin(k / 15)), plan_v=(None, stop_plan(v), preference_plan(v, 0.3))[plan],
                       plan_a=hard_plan(hard) if hard else None, lead=lead)
          sm['modelV2'].orientationRate.z = [yaw if t >= 1.5 else 0.0 for t in ModelConstants.T_IDXS]
          sm['carState'].gasPressed = bool(gas)
          sm['controlsState'].longControlState = 'off' if off_frame else 'pid'
          p.update(sm)
        self.assertLessEqual(on.output_a_target, off.output_a_target + 1e-9)
        self.assertAlmostEqual(on.output_a_target + on.release_removed, off.output_a_target + off.release_removed, delta=1e-9)
        self.assertAlmostEqual(on.v_desired_filter.x, off.v_desired_filter.x, delta=1e-9)
        self.assertEqual((on.output_should_stop, on.mpc.source, on.urgency, on.stop_target_state),
                         (off.output_should_stop, off.mpc.source, off.urgency, off.stop_target_state))
        if gas or off_frame:
          self.assertEqual((on.glide.request, on.output_a_target), (np.inf, off.output_a_target))
        lower += on.output_a_target < off.output_a_target - 0.05
        both += on.glide.request < np.inf and off.release_removed > 0.0
    self.assertGreater(lower, 50)
    self.assertGreater(both, 5)


class TestPlannerModes(unittest.TestCase):
  def tearDown(self):
    FakeMpc.a_mpc = 0.0

  def test_flags_of_the_planner(self):
    self.assertEqual([(planner(m).stock_like_acc, planner(m).stock_like_acc_model) for m in (0, 1, 3)],
                     [(False, False), (True, False), (True, True)])
    self.assertFalse(planner(3, brand='toyota').stock_like_acc_model)  # the same bit means something else for another brand

  def test_modes_0_1_take_the_lowest_candidate(self):
    for mode in (0, 1):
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

  def test_modes_0_1_are_the_same_output(self):
    for a_mpc, a_e2e, stop, force in ((-2.0, 0.3, False, False), (1.0, -0.4, False, False), (1.0, 0.8, False, True), (0.5, 0.5, True, False)):
      with self.subTest(a_mpc=a_mpc, a_e2e=a_e2e):
        FakeMpc.a_mpc = a_mpc
        outs = []
        for mode in (0, 1):
          p = run(mode, a_e2e=a_e2e, should_stop_e2e=stop, force_decel=force, v_ego=0.1 if stop else 20.0)
          outs.append((p.output_a_target, p.output_should_stop, p.mpc.source))
        for other in outs[1:]:  # (the fake optimizer's plan starts from the state it is given: float noise only)
          self.assertAlmostEqual(outs[0][0], other[0], places=6)
          self.assertEqual(outs[0][1:], other[1:])

  # ---- mode 3 (controller 4) ----
  def test_mode_3_gate_closed_is_the_cruise_law_alone(self):
    # plain cruising: the model would drive slower (request -0.4, plan 10 % below the car, less than 5 mph) but plans no slowdown for anything.
    # Without plan_drop the same with a plan 15 % (7 mph) below the car
    for tune, ratio in ((None, 0.9), ('{"plan_drop": false}', 0.85)):
      self.gate_closed(tune, ratio)
    p = run(3, n=30, prime=True, a_e2e=-0.4, plan_v=preference_plan(20.0, 0.85), v_cruise_kph=72.0)
    self.assertEqual((p.model_gate.on, p.model_gate.trigger), (True, 'plan drop'))

  def gate_closed(self, tune, ratio):
    FakeMpc.a_mpc = -2.0
    for a_e2e in (-0.4, 0.3, 1.2):
      with self.subTest(a_e2e=a_e2e, tune=tune):
        p = run(3, n=30, prime=True, tune=tune, a_e2e=a_e2e, plan_v=preference_plan(20.0, ratio), v_cruise_kph=100.0)
        self.assertFalse(p.model_gate.on)
        self.assertEqual(p.mpc.source, Source.cruise)
        self.assertAlmostEqual(p.output_a_target, p.a_cruise, places=6)  # the optimizer (-2.0) and the model do not count
        self.assertGreater(p.output_a_target, 0.0)  # 20 m/s, set 27.8 m/s: it asks for more speed
    # at the set speed the cruise law asks for nothing and the model's own request (-0.4) is still not in the output
    p = run(3, n=30, prime=True, tune=tune, a_e2e=-0.4, plan_v=preference_plan(20.0, ratio), v_cruise_kph=72.0)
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
    # modes 0 and 1 still run it
    for mode in (0, 1):
      p = planner(mode)
      with mock.patch.object(p.accel_boost, 'update', return_value=0.5) as boost:
        p.update(make_sm(a_e2e=0.3, personality=log.LongitudinalPersonality.standard))
      boost.assert_called_once()

  def test_mode_3_curve_offset_is_kept_and_opens_the_gate_without_plan_drop(self):
    FakeMpc.a_mpc = -2.0
    p = tuned_planner('{"plan_drop": false}')
    with mock.patch.object(p.curve_speed, 'update', return_value=-0.35):
      for _ in range(30):  # (the onset ramp takes a few frames)
        p.update(make_sm(a_e2e=0.3, v_cruise_kph=72.0))
    self.assertTrue(p.model_gate.on)
    self.assertEqual(p.model_gate.trigger, 'curve')
    self.assertAlmostEqual(p.output_a_target, 0.3 - 0.35, places=6)
    # the model's own request below the cruise law, plus the offset
    p = tuned_planner('{"plan_drop": false}')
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

  def test_modes_0_1_output_is_the_lowest_candidate_on_random_steps(self):
    # a reference built from the pieces: the lead optimizer's, the cruise law's and the boosted model's candidate, each in the planner's own
    # state; many random steps, both modes the same, the boost applied (standard / aggressive) and no gate involved
    rng = np.random.default_rng(7)
    planners = [planner(m) for m in (0, 1)]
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


class TestTuneSwitches(unittest.TestCase):
  """the live tune in the planner: its switches, and nothing else of it changes the planner"""
  DEFAULTS = {'urgent': True, 'urgent_release': True, 'stop_target': True, 'early_brake': True, 'steady_stop': True, 'curve_drop': True,
              'plan_drop': True, 'plan_drop_curve': True, 'copy_go': True, 'curve_speed': False, 'glide': True}

  @staticmethod
  def parts(tune, **patch):
    """what the planner has for this tune, by the name of the switch"""
    with mock.patch.object(lp, 'Params', **patch) as params:
      params.return_value.get.return_value = tune
      params.return_value.get_bool.return_value = False
      p = planner(3)
    return {'urgent': p.urgent_rule is not None, 'urgent_release': p.urgent_release is not None, 'stop_target': p.stop_rule.stop_target,
            'early_brake': p.stop_rule.early_brake, 'steady_stop': p.stop_rule.steady_stop, 'curve_drop': p.model_gate.curve_drop,
            'plan_drop': p.model_gate.plan_drop, 'plan_drop_curve': p.model_gate.plan_drop_curve, 'copy_go': p.model_gate.copy_go,
            'curve_speed': p.curve_rule is not None, 'glide': p.glide is not None}

  def test_each_switch_works_alone(self):
    self.assertEqual(self.parts(None), self.DEFAULTS)
    for key in self.DEFAULTS:
      for value in (False, True):
        want = {**self.DEFAULTS, key: value}
        want['urgent_release'] = want['urgent_release'] and want['urgent']  # (there is nothing to hold without the rule)
        want['plan_drop_curve'] = want['plan_drop_curve'] and want['plan_drop']  # (a part of plan_drop)
        self.assertEqual(self.parts(json.dumps({key: value})), want, (key, value))

  def test_a_tune_that_cannot_be_read_gives_the_defaults(self):
    for tune in ('not json', '[1]', '{"glide": false', '{"glide": NaN}', b'\xff'):
      self.assertEqual(self.parts(tune), self.DEFAULTS, tune)
    self.assertEqual(self.parts(None, side_effect=RuntimeError("no params")), self.DEFAULTS)

  def test_a_stored_tune_with_the_removed_stop_profile_keys(self):
    # unit_profile and unit_early (removed 2027-01-01): one error line each, the rest of the tune applies
    with mock.patch.object(P.carlog, 'error') as err:
      got = self.parts(json.dumps({'unit_profile': True, 'glide': False, 'unit_early': False, 'steady_stop': False}))
    self.assertEqual(got, {**self.DEFAULTS, 'glide': False, 'steady_stop': False})
    self.assertEqual([(c.args[0]['key'], c.args[0]['reason']) for c in err.call_args_list], [('unit_profile', 'unknown key'), ('unit_early', 'unknown key')])

  def test_a_removed_number_key_is_an_unknown_key(self):
    # the numbers of earlier builds: one error line each, the numbers stay, and the rest of the tune applies
    removed = {'glide_a': 0.5, 'curve_drop_frac': 0.2, 'curve_drop_lat': 1.5, 'curve_lat_only': True, 'curve_speed_lat': 2.0, 'curve_speed_cap': 1.5,
               'curve_speed_jerk': 0.5, 'curve_speed_share': 0.9, 'curve_speed_tol': 0.0, 'curve_speed_steer': False}
    for key in (*removed, 'nope'):
      with mock.patch.object(P.carlog, 'error') as err:
        got = self.parts(json.dumps({key: removed.get(key, 1), 'curve_speed': True, 'glide': False}))
      self.assertEqual(got, {**self.DEFAULTS, 'curve_speed': True, 'glide': False}, key)
      self.assertEqual([(c.args[0]['key'], c.args[0]['reason']) for c in err.call_args_list], [(key, 'unknown key')])
    with mock.patch.object(lp, 'Params') as params:
      params.return_value.get.return_value = json.dumps({**removed, 'curve_speed': True})
      params.return_value.get_bool.return_value = False
      r = planner(3).curve_rule
    self.assertEqual((r.lat, r.cap, r.jerk, r.share, r.tol, r.steer), (1.8, 2.0, 1.0, 0.80, 0.10, True))


class TestCurveDrop(unittest.TestCase):
  """controller 4's model gate, trigger 'curve drop': the planner hands it the lateral acceleration that the model's path predicts, and reads the
  switch from the live tune at its start. It acts only without plan_drop (the kill switch of plan_drop brings it back)"""

  def planner(self, tune='{"plan_drop": false}', mode=3, **patch):
    with mock.patch.object(lp, 'Params', **patch) as P:
      P.return_value.get.return_value = tune
      return planner(mode)

  @staticmethod
  def curve_sm(yaw_rate=0.12, v=20.0, drop=3.0):
    """a curve ahead: the model plans `drop` m/s less from 1 s on (too shallow for deep) on a path with yaw_rate (v * 0.12 = 2.4 m/s^2)"""
    sm = make_sm(v_ego=v, a_e2e=-0.6, plan_v=[v] * 10 + [v - drop] * (ModelConstants.IDX_N - 10))
    sm['modelV2'].orientationRate.z = [yaw_rate] * ModelConstants.IDX_N
    return sm

  def test_it_opens_the_gate_on_a_curve_ahead(self):
    p = self.planner()
    self.assertTrue(p.model_gate.curve_drop)
    for _ in range(p.model_gate.open_n):
      p.update(self.curve_sm())
    self.assertTrue(p.model_gate.on)
    self.assertEqual(p.model_gate.trigger, 'curve drop')
    q = self.planner()  # the same plan on a straight path: closed
    for _ in range(20):
      q.update(self.curve_sm(yaw_rate=0.0))
    self.assertFalse(q.model_gate.on)

  def test_the_roll_counts_as_in_curve_speed(self):
    # a straight path on a road that leans: |0 - g * roll| = 9.81 * 0.25 = 2.45
    p = self.planner()
    for _ in range(p.model_gate.open_n):
      sm = self.curve_sm(yaw_rate=0.0)
      sm['vehicleParameters'].roll = 0.25
      p.update(sm)
    self.assertTrue(p.model_gate.on)

  def test_the_kill_switch_gives_the_planner_as_it_was(self):
    p = self.planner('{"plan_drop": false, "curve_drop": false, "curve_speed": false}')  # (the curve speed rule would see the curve too)
    q = self.planner('{"plan_drop": false, "curve_drop": false, "curve_speed": false}')
    for k in range(60):
      p.update(self.curve_sm())
      q.update(self.curve_sm(yaw_rate=0.0))  # the curve changes nothing: the output frame for frame
      self.assertFalse(p.model_gate.on)
      self.assertEqual(p.output_a_target, q.output_a_target, k)
      self.assertEqual(p.output_should_stop, q.output_should_stop)
    self.assertIsNotNone(self.planner('{"stop_target": false}').model_gate.curve_drop)

  def test_an_unreadable_param_leaves_it_on(self):
    self.assertTrue(self.planner(side_effect=RuntimeError("no params")).model_gate.curve_drop)

  def test_modes_0_1_have_no_gate(self):
    for mode in (0, 1):
      self.assertIsNone(self.planner(mode=mode).model_gate)


class TestCurveSpeedRule(unittest.TestCase):
  """controller 4's curve speed rule (stock_acc_curve_speed.py): off unless the live tune says {"curve_speed": true}; it only lowers the request"""

  def planner(self, tune=None, **patch):
    with mock.patch.object(lp, 'Params', **patch) as P:
      P.return_value.get.return_value = tune
      return planner(3)

  @staticmethod
  def sharp_sm(v=20.0, yaw_rate=0.12, t_curve=3.0, **kw):
    """a curve from t_curve on at yaw_rate (k = 0.006 at 20 m/s: 1.8 m/s^2 allows 17.3 m/s); the plan stays at v, so the gate stays closed"""
    sm = make_sm(v_ego=v, **kw)
    sm['modelV2'].orientationRate.z = [yaw_rate if t >= t_curve else 0.0 for t in ModelConstants.T_IDXS]
    return sm

  def test_the_kill_switch_gives_the_planner_without_it(self):
    tune = '{"curve_speed": false, "plan_drop_curve": false}'  # (the gate's own small curve slowdown would see the curve too)
    p, q = self.planner(tune), self.planner(tune)
    self.assertIsNone(p.curve_rule)
    for k in range(60):
      p.update(self.sharp_sm())
      q.update(self.sharp_sm(yaw_rate=0.0))  # the curve changes nothing, frame for frame
      self.assertEqual(p.output_a_target, q.output_a_target, k)
      self.assertFalse(p.model_gate.on)

  def test_off_by_default(self):
    for tune in (None, '{}', '{"curve_speed": 1}', 'not json'):
      p, q = self.planner(tune), self.planner('{"curve_speed": false}')
      self.assertIsNone(p.curve_rule)
      for k in range(60):
        p.update(self.sharp_sm())
        q.update(self.sharp_sm())
        self.assertEqual(p.output_a_target, q.output_a_target, k)

  def test_on_it_lowers_the_request_before_the_curve(self):
    p, q = self.planner('{"curve_speed": true}'), self.planner('{"curve_speed": false}')
    self.assertEqual((p.curve_rule.lat, p.curve_rule.cap, p.curve_rule.jerk), (1.8, 2.0, 1.0))
    outs = []
    for _ in range(40):
      p.update(self.sharp_sm())
      q.update(self.sharp_sm())
      outs.append((p.output_a_target, q.output_a_target))
      self.assertEqual(p.mpc.source, q.mpc.source)
      self.assertEqual(p.output_should_stop, q.output_should_stop)
    self.assertTrue(p.curve_rule.active)
    self.assertEqual([a for a, _ in outs[:4]], [b for _, b in outs[:4]])  # 0.25 s to start
    self.assertLess(outs[-1][0], outs[-1][1] - 0.5)
    self.assertLess(outs[-1][0], 0.0)
    self.assertLessEqual(max(abs(d) for d in np.diff([a for a, _ in outs[4:]])), 0.05 + 1e-6)  # the jerk limit

  def test_an_unreadable_param_leaves_it_off(self):
    self.assertIsNone(self.planner(side_effect=RuntimeError("no params")).curve_rule)

  def test_reset_and_the_accelerator_reset_it(self):
    for how in ('reset', 'gas', 'override'):
      with self.subTest(how=how):
        p = self.planner('{"curve_speed": true}')
        for _ in range(20):
          p.update(self.sharp_sm())
        self.assertTrue(p.curve_rule.active)
        sm = self.sharp_sm()
        if how == 'reset':
          sm['controlsState'].longControlState = 'off'
        elif how == 'gas':
          sm['carState'].gasPressed = True
        else:
          sm['carControl'].cruiseControl.override = True
        p.update(sm)
        self.assertFalse(p.curve_rule.active)

  def test_never_above_the_request_without_it(self):
    # random frames with the stop rule and the urgent rule at work (hard plans, stop plans, leads): on every frame, the final request with the rule
    # is never above the request that the same planner (same state) gives without it. (Across frames the planner's own state follows its output:
    # a lower output lowers v_desired_filter, which can raise the cruise law's next request by a little; that is not this frame's choice.)
    rng = np.random.default_rng(1)
    active = 0
    for case in range(6):
      p = self.planner('{"curve_speed": true}')
      for k in range(150):
        v = float(rng.uniform(8, 30))
        kw = {'v': v, 'yaw_rate': float(rng.choice([0.0, 0.05, 0.12, 0.3])), 't_curve': float(rng.uniform(0, 5)), 'a_e2e': float(rng.uniform(-2, 1)),
              'a_ego': float(rng.uniform(-2, 1))}
        if rng.random() < 0.3:
          kw['plan_a'] = hard_plan(float(rng.uniform(-4, -1)))
        if rng.random() < 0.3:
          kw['plan_v'] = stop_plan(v)
        if rng.random() < 0.3:
          kw['lead'] = {'present': True, 'dRel': float(rng.uniform(5, 80)), 'vRel': float(rng.uniform(-10, 2)), 'vLead': v, 'aLeadK': 0.0}
        q = copy.deepcopy(p)
        q.curve_rule = None
        p.update(self.sharp_sm(**kw))
        q.update(self.sharp_sm(**kw))
        self.assertLessEqual(p.output_a_target, q.output_a_target, (case, k))
        self.assertEqual((p.output_should_stop, p.mpc.source, p.urgency), (q.output_should_stop, q.mpc.source, q.urgency))
        active += p.curve_rule.active
    self.assertGreater(active, 100)

  SPEEDS = [v / 2.23694 for v in range(15, 90, 5)]
  FACTORS = [1.73, 1.88, 2.02, 2.15, 2.24, 2.29, 2.31, 2.32, 2.37, 2.48, 2.57, 2.61, 2.66, 2.71, 2.81]

  def torque_sm(self, updated=True, valid=True, sm=None, **kw):
    """a frame with a lateralTorqueParameters message"""
    sm = self.sharp_sm() if sm is None else sm
    n = len(self.SPEEDS)
    tp = messaging.new_message('lateralTorqueParameters').lateralTorqueParameters
    fields = {'useParams': True, 'speedBinCenters': self.SPEEDS, 'speedBinLatAccelFactors': self.FACTORS, 'speedBinFrictions': [0.1] * n,
              'speedBinValid': [True] * n, 'latAccelFactorFiltered': 2.4, 'frictionCoefficientFiltered': 0.12} | kw
    for k, v in fields.items():
      setattr(tp, k, v)
    sm['lateralTorqueParameters'] = tp
    sm.updated['lateralTorqueParameters'], sm.valid['lateralTorqueParameters'] = updated, valid
    return sm

  def test_the_steering_table_reaches_the_rule(self):
    p = self.planner('{"curve_speed": true}')
    self.assertEqual((p.curve_rule.share, p.curve_rule.tol, p.curve_rule.steer, p.curve_rule.dt), (0.80, 0.10, True, p.dt))
    p.update(self.torque_sm(updated=False))
    self.assertIsNone(p.curve_rule.table)
    p.update(self.torque_sm(valid=False))  # (the steering controller does not take a message that is not valid either)
    self.assertIsNone(p.curve_rule.table)
    off = self.torque_sm()
    off['controlsState'].longControlState = 'off'  # it is also taken while not engaged
    p.update(off)
    np.testing.assert_allclose(p.curve_rule.table, (self.SPEEDS, self.FACTORS), rtol=1e-6)
    p.update(self.torque_sm(speedBinLatAccelFactors=[2.0] * 15, valid=False))
    self.assertAlmostEqual(p.curve_rule.table[1][0], 1.73, places=6)  # it keeps the last one
    p.update(self.torque_sm(speedBinValid=[False, False] + [True] * 13))  # nodes that are not learned: as the controller, the nearest learned
    self.assertEqual(len(p.curve_rule.table[0]), 13)
    self.assertAlmostEqual(p.curve_rule.table[1][0], 2.02, places=6)
    p.update(self.torque_sm(speedBinValid=[False] * 15))  # nothing learned: no table, so the rule's one fixed limit without the allowance
    self.assertIsNone(p.curve_rule.table)

  def test_the_table_is_the_steering_controllers_table(self):
    from openpilot.sunnypilot.selfdrive.controls.lib.latcontrol_torque_ext import LatControlTorqueExt
    for valid in ([True] * 15, [True] * 7 + [False] * 4 + [True] * 4):
      p = self.planner('{"curve_speed": true}')
      sm = self.torque_sm(speedBinValid=valid)
      p.update(sm)
      c = types.SimpleNamespace(_speed_dep_car_cfg=None, CP=p.CP, lac_torque=mock.MagicMock())
      LatControlTorqueExt.update_speed_dep_torque(c, sm['lateralTorqueParameters'], 4)
      self.assertEqual(p.curve_rule.table, (c._speed_dep_speed_bp, c._speed_dep_lat_accel_factor_bp))

  def test_the_rule_falls_back_where_the_controller_has_no_table(self):
    for kw in ({'useParams': False}, {'speedBinCenters': []}, {'speedBinLatAccelFactors': self.FACTORS[:-1]}, {'speedBinValid': []},
               {'speedBinLatAccelFactors': [float('nan')] + self.FACTORS[1:]}, {'speedBinCenters': self.SPEEDS[::-1]}):
      with self.subTest(kw=str(kw)[:50]):
        p = self.planner('{"curve_speed": true}')
        p.update(self.torque_sm())
        self.assertIsNotNone(p.curve_rule.table)
        p.update(self.torque_sm(**kw))
        self.assertIsNone(p.curve_rule.table)
    # neural network lateral control (its controller does not use the table)
    for on, path, steer in ((True, 'X.json', False), (True, lp.MOCK_MODEL_PATH, True), (False, 'X.json', True)):
      with mock.patch.object(lp, 'Params') as P:
        P.return_value.get_bool.return_value = on
        CP_SP = structs.CarParamsSP()
        CP_SP.neuralNetworkLateralControl.model.path = path
        self.assertEqual(lp.LongitudinalPlanner._curve_speed_steer(CP_SP), steer)
    with mock.patch.object(lp.LongitudinalPlanner, '_curve_speed_steer', return_value=False):
      p = self.planner('{"curve_speed": true}')
    p.update(self.torque_sm())
    self.assertFalse(p.curve_rule.steer)
    self.assertIsNone(p.curve_rule.table)
    # a neural network setting that cannot be read: the rule stays ON with its one fixed limit
    with mock.patch.object(lp, 'Params') as P:
      P.return_value.get.return_value = '{"curve_speed": true}'
      P.return_value.get_bool.side_effect = RuntimeError("no param")
      self.assertIs(planner(3).curve_rule.steer, False)
      P.return_value.get_bool.side_effect = None
      P.return_value.get_bool.return_value = True
      self.assertFalse(lp.LongitudinalPlanner._curve_speed_steer(None))  # (no CarParamsSP to read the model path from)

  def test_the_table_lowers_the_request_in_a_slow_curve(self):
    def out(tune, **kw):
      p = self.planner(tune)
      for _ in range(40):
        p.update(self.torque_sm(sm=self.sharp_sm(v=14.0, yaw_rate=0.28, t_curve=3.0), **kw))
      return p.output_a_target
    on, fixed = out('{"curve_speed": true}'), out('{"curve_speed": true}', useParams=False)
    self.assertLess(on, fixed - 0.05)

  def test_the_plans_valid_flag_does_not_depend_on_the_table(self):
    # plannerd's own SubMaster arguments: with every other service alive and valid, all_checks is true without the new message, and with an invalid one
    import ast
    import inspect
    from openpilot.selfdrive.controls import plannerd
    nodes = list(ast.walk(ast.parse(inspect.getsource(plannerd.main))))
    call = next(n for n in nodes if isinstance(n, ast.Call) and ast.unparse(n.func).endswith('SubMaster'))
    ignore = next(n.value for n in nodes if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == 'ignore_services')
    env = {'gps_location_service': 'gpsLocation'}
    env['ignore_services'] = eval(ast.unparse(ignore), env)
    services = eval(ast.unparse(call.args[0]), env)
    self.assertIn('lateralTorqueParameters', services)
    kw = {k.arg: eval(ast.unparse(k.value), env) for k in call.keywords}
    with mock.patch.object(messaging, 'sub_sock'), mock.patch.object(messaging, 'Poller'):
      sm = messaging.SubMaster(services, **kw)
    others = [s for s in services if s not in env['ignore_services']]
    for s in others:
      sm.alive[s] = sm.freq_ok[s] = sm.valid[s] = True
    self.assertFalse(sm.alive['lateralTorqueParameters'] or sm.valid['lateralTorqueParameters'])
    self.assertTrue(sm.all_checks())
    sm.valid['modelV2'] = False
    self.assertFalse(sm.all_checks())


class TestCopyGo(unittest.TestCase):
  """copy_go: the planner sees the start of the car controller in carOutput, and LongControl leaves its stopping state"""

  def setUp(self):
    from openpilot.selfdrive.controls.lib.longcontrol import LongControl
    from openpilot.common.realtime import DT_CTRL
    self.per_frame = round(0.05 / DT_CTRL)
    self.p, self.loc = self.make('{"copy_go": true}'), LongControl(self.CP, structs.CarParamsSP())
    for _ in range(100):
      self.frame(0.0)
    self.assertEqual(self.loc.long_control_state, lp.LongCtrlState.stopping)
    self.assertAlmostEqual(self.accel, self.CP.stopAccel, places=2)

  def make(self, tune):
    CP = structs.CarParams.new_message(brand='hyundai', openpilotLongitudinalControl=True)
    CP.stopAccel = -2.0
    CP.longitudinalTuning.kiBP, CP.longitudinalTuning.kiV = [0.0], [0.0]
    self.CP = CP.as_reader()
    CP_SP = structs.CarParamsSP()
    CP_SP.flags |= HyundaiFlagsSP.STOCK_LIKE_ACC.value | HyundaiFlagsSP.STOCK_LIKE_ACC_MODEL.value
    with mock.patch.object(lp, 'LongitudinalMpc', FakeMpc), mock.patch.object(lp, 'Params') as P:
      P.return_value.get.return_value = tune
      P.return_value.get_bool.return_value = False
      return lp.LongitudinalPlanner(self.CP, CP_SP)

  def frame(self, a_sent, fresh=True, a_model=-0.03, lead=6.0, gas=False, **kw):
    """one planner frame and the LongControl steps after it -> LongControl still stops the car"""
    lead = {'present': lead is not None, 'dRel': lead or 0.0, 'vLead': 0.6}
    sm = make_sm(**{**{'v_ego': 0.0, 'a_e2e': a_model, 'should_stop_e2e': True, 'lead': lead}, **kw})
    sm['controlsState'].longControlState = self.loc.long_control_state
    sm['carState'].gasPressed = gas
    sm['carOutput'].actuatorsOutput.accel = a_sent
    sm.alive = {'carOutput': fresh}
    sm.valid['carOutput'] = True
    self.p.update(sm)
    for _ in range(self.per_frame):
      self.accel = float(self.loc.update(True, sm['carState'], float(self.p.output_a_target), self.p.output_should_stop, (-3.5, 2.0)))
    return self.loc.long_control_state == lp.LongCtrlState.stopping

  def test_long_control_leaves_stopping_two_frames_after_the_start(self):
    self.assertEqual([self.frame(0.06) for _ in range(5)], [True, False, False, False, False])  # (the first one: stop_hold.py)
    self.assertGreater(self.accel, 1.0)  # the cruise law's request: the car controller's own request is the lower one
    self.assertEqual([self.frame(0.5, v_ego=0.2) for _ in range(50)], [False] * 50)

  def test_a_clear_brake_of_the_model_stops_the_car(self):
    for _ in range(10):
      self.frame(0.3)
    self.assertTrue(self.frame(0.5, v_ego=0.2, a_model=-0.6))
    self.assertTrue(all(self.frame(0.0, v_ego=0.1, a_model=-0.1) for _ in range(100)))

  def test_the_planner_does_not_follow(self):
    for kw in ({'fresh': False}, {'a_model': -0.6}, {'lead': None}, {'lead': 25.0}, {'gas': True}, {'force_decel': True}):
      self.setUp()
      self.assertTrue(all(self.frame(0.3, **kw) for _ in range(60)), kw)

  def test_on_by_default(self):
    self.p = self.make(None)
    for _ in range(100):
      self.frame(0.0)
    self.assertEqual([self.frame(0.06) for _ in range(5)], [True, False, False, False, False])

  def test_the_switch_off_never_reads_car_output(self):
    self.p = self.make('{"copy_go": false}')
    for _ in range(20):
      self.frame(0.0)
    with mock.patch.object(lp.LongitudinalPlanner, '_watch_car_go') as w:
      self.assertTrue(all(self.frame(0.3) for _ in range(60)))
    w.assert_not_called()

  def test_forced_deceleration_during_the_latch(self):
    for _ in range(10):
      self.frame(0.3)
    self.assertTrue([self.frame(0.3, force_decel=True, v_ego=0.2) for _ in range(40)][-1])


def make_sm_sent(**kw):
  sm = make_sm(**kw)
  sm.alive, sm.valid['carOutput'] = {'carOutput': True}, True
  return sm


class TestPlanDrop(unittest.TestCase):
  """the live tune key plan_drop in the planner (on by default)"""

  @staticmethod
  def run_drop(tune, n, drop=3.0, sent=0.1, fresh=True, v=16.0, curve_offset=0.0, a_e2e=-0.5, yaw_rate=0.0):
    with mock.patch.object(lp, 'Params') as P:
      P.return_value.get.return_value = None if tune is None else json.dumps({'curve_speed': False, 'plan_drop': False, 'plan_drop_curve': False, **tune})
      p = planner(3)
    p.v_desired_filter.x = v
    p.curve_speed.update = lambda *a: curve_offset
    out = []
    for _ in range(n):
      sm = make_sm(v_ego=v, a_e2e=a_e2e, plan_v=[v] * 10 + [v - drop] * (ModelConstants.IDX_N - 10))
      sm['modelV2'].orientationRate.z = [yaw_rate] * ModelConstants.IDX_N
      sm['carOutput'].actuatorsOutput.accel = sent
      sm.alive = {'carOutput': fresh}
      sm.valid['carOutput'] = True
      p.update(sm)
      out.append(float(p.output_a_target))
    return p, out

  def test_on_by_default(self):
    for tune in (None, '{}', '{"glide": true}', '{"plan_drop": 1}', 'not json'):
      self.assertTrue(tuned_planner(tune).model_gate.plan_drop, tune)
    self.assertFalse(tuned_planner('{"plan_drop": false}').model_gate.plan_drop)
    with mock.patch.object(lp, 'Params', side_effect=RuntimeError("no params")):
      self.assertTrue(planner(3).model_gate.plan_drop)

  def test_the_switch(self):
    p, out = self.run_drop({}, 60)
    self.assertEqual((p.model_gate.plan_drop, p.model_gate.on), (False, False))
    q, out_q = self.run_drop({'plan_drop': True}, 60)
    self.assertEqual((q.model_gate.plan_drop, q.model_gate.trigger, q.mpc.source), (True, 'plan drop', Source.e2e))
    self.assertEqual(out[:4], out_q[:4])
    np.testing.assert_allclose(out_q[4:7], [0.1, 0.07, 0.04], atol=1e-6)  # from the sent request, 0.6 m/s^2 in 1 s
    self.assertAlmostEqual(out_q[-1], -0.5, places=6)
    self.assertAlmostEqual(self.run_drop({'plan_drop': True}, 5, fresh=False)[1][-1], out[4], places=6)  # carOutput not alive: the cruise law's request

  def test_the_curve_offset_has_no_part(self):
    self.assertAlmostEqual(self.run_drop({'plan_drop': True}, 60, curve_offset=-0.4)[1][-1], -0.5, places=6)
    self.assertEqual(self.run_drop({'plan_drop': True}, 60, drop=0.0, curve_offset=-0.4)[0].model_gate.on, False)
    self.assertLess(self.run_drop({}, 60, drop=0.0, curve_offset=-0.4)[1][-1], -0.85)  # every other tune: as it was

  def test_the_small_curve_slowdown(self):
    both, kw = {'plan_drop': True, 'plan_drop_curve': True}, {'drop': 0.0, 'yaw_rate': 2.5 / 16.0, 'a_e2e': -0.1}
    p, out = self.run_drop(both, 80, curve_offset=-0.4, **kw)
    self.assertEqual(p.model_gate.trigger, 'curve offset')
    self.assertAlmostEqual(out[-1], -0.6, places=6)  # the model's own request and our offset (not the planner's)
    for tune in ({'plan_drop': True}, {'plan_drop_curve': True}, {}):
      self.assertFalse(self.run_drop(tune, 80, **kw)[0].model_gate.on, tune)
    self.assertEqual(out, self.run_drop(None, 80, curve_offset=-0.4, **kw)[1])  # no tune: on by default
    self.assertFalse(self.run_drop(both, 80, **{**kw, 'yaw_rate': 1.7 / 16.0})[0].model_gate.on)

  def test_the_glide_starts_on_deep_only(self):
    p, _ = self.run_drop({'plan_drop': True}, 60)
    self.assertFalse(p.glide.active)
    p, _ = self.run_drop({'plan_drop': True}, 60, drop=8.0)
    self.assertEqual((p.model_gate.trigger, p.glide.active), ('deep', True))

  def test_the_speed_that_it_took_counts_in_the_arming_of_the_stop_rule(self):
    g = TestGlide()
    real = make_sm

    def sm_sent(**kw):
      sm = real(**kw)
      sm['carOutput'].actuatorsOutput.accel, sm.alive, sm.valid['carOutput'] = kw['a_ego'], {'carOutput': True}, True
      return sm
    kw = {'v0': 8.5, 'v_low': 5.27, 'a_model': -0.3, 'late': 20.0, 'xs': 100.0}
    tune = '{"curve_drop": false, "curve_speed": false, "plan_drop_curve": false, "plan_drop": %s}'
    with mock.patch.object(sys.modules[__name__], 'make_sm', sm_sent):
      self.assertTrue(g.approach(tune % 'false', **kw)[0])
      stopped, armed, _ = g.approach(tune % 'true', **kw)
      self.assertTrue(stopped and armed < 6.0)
      with mock.patch.object(G.StockAccModelGate, '_count_short', lambda *a: None):
        self.assertEqual(g.approach(tune % 'true', **kw)[:2], (False, None))  # (without it the stop is lost)

  def test_the_allowance_has_the_glides_limit(self):
    for plan_drop, glide, gate, want in ((True, 1.5, 1.0, 2.0), (True, 0.5, 1.0, 1.5), (True, 0.0, 9.0, 2.0), (False, 1.3, 0.0, 1.3)):
      p, _ = self.run_drop({'plan_drop': plan_drop}, 1)
      p.glide.short, p.model_gate._work = glide, ((16.0 + gate) ** 2 - 16.0 ** 2) / 2  # (the gate counts again in the frame)
      with mock.patch.object(p.stop_rule, 'update', wraps=p.stop_rule.update) as u:
        p.update(make_sm_sent(v_ego=16.0))
      self.assertAlmostEqual(u.call_args.args[8], want, places=6)


if __name__ == "__main__":
  unittest.main()
