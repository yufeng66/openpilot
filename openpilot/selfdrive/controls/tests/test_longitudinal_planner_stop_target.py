"""
Controller 4's stop-point target and gentle early braking inside the planner (stock_acc_stop_target.py, wired in longitudinal_planner.py).
The module itself is tested in sunnypilot/selfdrive/controls/lib/tests/test_stock_acc_stop_target.py. Here: the wiring.
The planner runs with a fake lead optimizer (as in test_longitudinal_planner_stock_acc.py) and a car that follows the request exactly.
"""
import types
import unittest
from unittest import mock

from openpilot.selfdrive.controls.tests.test_longitudinal_planner_stock_acc import FakeMpc, hard_plan, lp, make_sm, planner
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib import stock_acc_stop_target as S

T = list(ModelConstants.T_IDXS)
DT = 0.05


def stop_series(v, d, vmin=0.0):
  """model plan (positions, speeds): constant deceleration from v to vmin within d metres"""
  if d <= 0.05 or v <= vmin + 0.05:
    return [vmin * t for t in T], [vmin] * len(T)
  a = (v * v - vmin * vmin) / (2.0 * d)
  ts = (v - vmin) / a
  pos = [v * t - 0.5 * a * t * t if t < ts else d + vmin * (t - ts) for t in T]
  vel = [v - a * t if t < ts else vmin for t in T]
  return pos, vel


def frame(v, d, vmin=0.0, **kw):
  pos, vel = stop_series(v, d, vmin)
  sm = make_sm(v_ego=v, plan_v=vel, **kw)
  sm['modelV2'].position.x = pos
  return sm


def make(mode=3, tune=None):
  with mock.patch.object(lp, 'Params') as P:
    P.return_value.get.return_value = tune
    return planner(mode)


class Drive:
  """the planner and a car that follows its request (the car starts at v with the stop point xs ahead on the ground)"""

  def __init__(self, v=12.0, xs=50.0, tune=None, mode=3, **kw):
    self.p = make(mode, tune)
    self.p.v_desired_filter.x = v
    self.v, self.x, self.xs, self.kw = v, 0.0, xs, kw
    self.log = []

  def step(self, **extra):
    kw = {**self.kw, **extra}
    go = kw.pop('go', False)
    sm = frame(self.v, self.xs - self.x, **kw) if not go else make_sm(v_ego=self.v, **kw)
    self.p.update(sm)
    a = float(self.p.output_a_target)
    v1 = max(self.v + a * DT, 0.0)
    self.x += 0.5 * (self.v + v1) * DT
    self.v = v1
    self.log.append((self.p.stop_target_state, a, bool(self.p.output_should_stop), self.v, self.x))

  def run(self, secs, **kw):
    for _ in range(round(secs / DT)):
      self.step(**kw)
    return self


class TestWiring(unittest.TestCase):
  def tearDown(self):
    FakeMpc.a_mpc = 0.0

  def test_only_controller_4_has_the_module(self):
    for mode in (0, 1):
      p = make(mode)
      self.assertIsNone(p.stop_rule, mode)
      q = make(mode)
      for _ in range(40):
        p.update(frame(12.0, 50.0))
        q.update(make_sm(v_ego=12.0, plan_v=[12.0] * 33))  # (no stop plan at all)
      self.assertEqual(p.stop_target_state, 0.0)
      self.assertEqual(p.stop_target_accel, 0.0)
    self.assertIsNotNone(make(3).stop_rule)

  def test_modes_0_1_do_not_change_with_the_tune(self):
    # the same stop plan with the tune on and with the module absent: modes 0 and 1 give one output
    for mode in (0, 1):
      a = make(mode, '{"stop_target": true}')
      b = make(mode, '{"stop_target": false, "early_brake": false}')
      for _ in range(60):
        a.update(frame(12.0, 50.0, a_e2e=-0.3))
        b.update(frame(12.0, 50.0, a_e2e=-0.3))
        self.assertEqual(a.output_a_target, b.output_a_target)
        self.assertEqual(a.output_should_stop, b.output_should_stop)

  def test_the_switches(self):
    for tune, has, st, eb in ((None, True, True, True), ('{"glide": true}', True, True, True), ('{"stop_target": false}', True, False, True),
                              ('{"early_brake": false}', True, True, False), ('{"stop_target": false, "early_brake": false}', False, False, False),
                              ('not json', True, True, True), ('{"stop_target": 1}', True, True, True)):
      with self.subTest(tune=tune):
        p = make(3, tune)
        self.assertEqual(p.stop_rule is not None, has)
        if has:
          self.assertEqual((p.stop_rule.stop_target, p.stop_rule.early_brake), (st, eb))

  def test_an_unreadable_param_leaves_both_on(self):
    with mock.patch.object(lp, 'Params', side_effect=RuntimeError("no params")):
      p = planner(3)
    self.assertEqual((p.stop_rule.stop_target, p.stop_rule.early_brake), (True, True))

  def test_steady_stop_is_on_until_the_tune_switches_it_off(self):
    for tune, on in ((None, True), ('{}', True), ('{"steady_stop": true}', True), ('{"steady_stop": false}', False), ('{"steady_stop": 0}', True),
                     ('{"steady_stop": "off"}', True), ('not json', True)):
      p = make(3, tune)
      self.assertEqual((p.stop_rule.steady_stop, p.stop_rule.stop_target, p.stop_rule.early_brake), (on, True, True), tune)
    with mock.patch.object(lp, 'Params', side_effect=RuntimeError("no params")):
      self.assertTrue(planner(3).stop_rule.steady_stop)

  def test_the_unit_switches_are_off_until_the_tune_switches_them_on(self):
    for tune, want in ((None, (False, False)), ('{}', (False, False)), ('{"unit_profile": true}', (True, False)), ('{"unit_early": true}', (False, False)),
                       ('{"unit_profile": true, "unit_early": true}', (True, True)), ('{"unit_profile": 1}', (False, False)), ('not json', (False, False)),
                       ('{"unit_stop": true, "unit_389": true, "unit_421_398": true}', (False, False))):
      with mock.patch.object(lp.cloudlog, 'warning') as line:
        p = make(3, tune)
      self.assertEqual((p.stop_rule.unit_profile, p.stop_rule.unit_early), want, tune)
      self.assertEqual(line.call_count, int(want[0] or tune == '{"unit_early": true}'), tune)
      if line.called:
        self.assertEqual('no effect' in line.call_args[0][3], not want[0], tune)

  def test_unit_profile_through_the_planner(self):
    # a car that follows the request: it stops near the place of today, and the stop is reported while it still rolls
    a, b, c = (Drive(tune=t, a_e2e=-0.2, xs=60.0).run(20.0) for t in (None, '{"unit_profile": true}', '{"unit_early": true}'))
    self.assertEqual(a.log, c.log)  # unit_early alone: nothing
    self.assertEqual(b.v, 0.0)
    self.assertAlmostEqual(b.x, a.x, delta=1.0)
    va, vb = (next(e[3] for e in d.log if e[2]) for d in (a, b))
    self.assertLess(va, 0.3)
    self.assertGreater(vb, 0.5)

  def test_steady_stop_through_the_planner(self):
    # the same frames through both planners (the car of the planner without it): never lighter, one stop flag, and the crawl gets a firmer request
    off, on = Drive(tune='{"steady_stop": false}', a_e2e=-0.2), make(3)
    on.v_desired_filter.x = 12.0
    firmer = 0
    for i in range(400):
      v, d = off.v, off.xs - off.x
      off.step()
      on.update(frame(v, d, a_e2e=-0.2))
      a, b = off.log[-1][1], float(on.output_a_target)
      self.assertLessEqual(b, a + 1e-9, i)
      self.assertEqual((bool(on.output_should_stop), on.stop_target_state), (off.log[-1][2], off.log[-1][0]), i)
      if b < a - 0.1:
        firmer += 1
        self.assertLess(v, 2.0)
    self.assertGreater(firmer, 5)

  def test_off_gives_the_planner_as_it_was(self):
    # with both switches off the output is the planner's own (the cruise law and the gate), frame by frame, whatever the plan shows
    off = Drive(tune='{"stop_target": false, "early_brake": false}', a_e2e=-0.2)
    off.run(6.0)
    self.assertTrue(all(e[0] == 0.0 for e in off.log))
    on = Drive(a_e2e=-0.2).run(6.0)
    self.assertTrue(any(e[0] != 0.0 for e in on.log))
    self.assertLess(min(e[1] for e in on.log), min(e[1] for e in off.log) - 0.3)

  def test_the_request_is_only_lowered(self):
    d = Drive(a_e2e=-0.2)
    for _ in range(300):
      d.step()
      a_module = d.p.stop_target_accel
      if d.p.stop_target_state != 0.0 and a_module != 0.0:
        self.assertLessEqual(d.p.output_a_target, a_module + 1e-6 if a_module < 0 else 1e9)
    # the cruise law toward the set speed asks for some acceleration or none; the module's request is below it
    self.assertLess(min(e[1] for e in d.log), -1.0)

  def test_the_module_never_raises_the_request(self):
    # the network brakes harder (-1.5) than the module's gentle early request (about -0.7): the output stays the planner's own
    on, off = make(3), make(3, '{"stop_target": false, "early_brake": false}')
    seen = 0
    for i in range(80):
      for r in (on, off):
        r.update(frame(12.0, 48.0, vmin=2.2, a_e2e=-1.5))
      if i > 30:  # the gate is open from here on
        self.assertLess(float(on.output_a_target), -1.0)
        self.assertLessEqual(float(on.output_a_target), float(off.output_a_target) + 1e-6)
        seen += on.stop_target_state != 0.0 and -1.0 < on.stop_target_accel < 0.0
    self.assertGreater(seen, 20)  # (the module was active with a request above the planner's)

  def test_the_planner_hands_its_own_request_to_the_module(self):
    # a_base (args[5]) is the lowest candidate before the module: with the gate open and the network braking (-1.2) it is that request, and the same as the
    # output of a planner whose module is off (the module is idle in these frames, so the two planners stay in step)
    on, off = make(3), make(3, '{"stop_target": false, "early_brake": false}')
    got = []
    real = on.stop_rule.update

    def spy(*a, **k):
      got.append(a)
      return real(*a, **k)
    on.stop_rule.update = spy
    for _ in range(3):
      sm = make_sm(v_ego=12.0, a_e2e=-1.2, plan_v=[12.0] * 33, should_stop_e2e=True)  # (a model stop opens the gate)
      on.update(sm)
      off.update(sm)
      self.assertAlmostEqual(got[-1][5], float(off.output_a_target), places=6)
      self.assertEqual(got[-1][0], 12.0)  # v_ego
    self.assertLess(got[-1][5], -0.9)
    # the lead: present and the distance
    sm = make_sm(v_ego=12.0, a_e2e=-1.2, plan_v=[12.0] * 33, lead={'present': True, 'dRel': 23.0, 'vRel': 0.0, 'vLead': 12.0, 'aLeadK': 0.0})
    on.update(sm)
    self.assertEqual((got[-1][3], got[-1][4]), (True, 23.0))
    # the model's stop and the driver's pedals
    sm = make_sm(v_ego=12.0, a_e2e=-1.2, plan_v=[12.0] * 33, should_stop_e2e=True)
    on.update(sm)
    self.assertTrue(got[-1][6])
    sm = make_sm(v_ego=12.0, a_e2e=-1.2, plan_v=[12.0] * 33)
    sm['carState'].gasPressed = True
    on.update(sm)
    self.assertTrue(got[-1][7])

  def test_a_stop_ends_with_should_stop_and_then_a_go(self):
    d = Drive(v=12.0, xs=58.0, a_e2e=-0.2)
    for _ in range(900):
      d.step()
      if d.p.stop_target_state == 3.0:
        break
    self.assertEqual(d.p.stop_target_state, 3.0)
    self.assertTrue(d.p.output_should_stop)  # LongControl enters 'stopping'
    self.assertLess(d.v, 0.3)
    self.assertLess(d.x, 58.0 - 1.5)  # short of the network's stop point
    n = 0
    while d.p.stop_target_state == 3.0:
      d.step()
      n += 1
      self.assertTrue(d.p.output_should_stop or d.p.stop_target_state != 3.0)
      self.assertLess(n, 100)
    # the stop is done: no should_stop from the module. The plan now shows the way free (a go): the output is the cruise law's (positive)
    d.step(go=True, a_e2e=0.3, plan_v=[3.0] * 33)
    self.assertEqual(d.p.stop_target_state, 4.0)  # DONE: no new trigger until the car is above 3 m/s
    for _ in range(59):
      d.step(go=True, a_e2e=0.3, plan_v=[3.0] * 33)
    self.assertFalse(d.p.output_should_stop)
    self.assertGreater(d.p.output_a_target, 0.0)
    for _ in range(300):
      d.step(go=True, a_e2e=0.3, plan_v=[3.0] * 33)
    self.assertEqual(d.p.stop_target_state, 0.0)
    self.assertGreater(d.v, 3.0)

  def test_the_model_gate_closed_means_no_model_stop_input(self):
    # the module hears the model's shouldStop only while the gate is open: with the gate closed it must not end its stop by it
    p = make(3)
    with mock.patch.object(p.stop_rule, 'update', wraps=p.stop_rule.update) as u:
      p.update(frame(12.0, 50.0, should_stop_e2e=False))
    self.assertFalse(u.call_args.args[6])

  def test_a_lead_switches_it_off(self):
    lead = {'present': True, 'dRel': 50.0, 'vRel': 0.0, 'vLead': 12.0, 'aLeadK': 0.0}
    d = Drive(a_e2e=-0.2, lead=lead).run(5.0)
    self.assertTrue(all(e[0] == 0.0 for e in d.log))
    far = dict(lead, dRel=120.0)
    d = Drive(a_e2e=-0.2, lead=far).run(5.0)
    self.assertTrue(any(e[0] != 0.0 for e in d.log))

  def test_the_driver_on_the_pedals_resets_it(self):
    d = Drive(a_e2e=-0.2).run(3.0)
    self.assertNotEqual(d.p.stop_target_state, 0.0)
    sm = frame(d.v, d.xs - d.x, a_e2e=-0.2)
    sm['carState'].gasPressed = True
    d.p.update(sm)
    self.assertEqual(d.p.stop_target_state, 0.0)
    self.assertEqual(d.p.stop_rule.state, S.IDLE)

  def test_it_is_reset_while_not_engaged(self):
    d = Drive(a_e2e=-0.2).run(3.0)
    self.assertNotEqual(d.p.stop_target_state, 0.0)
    sm = frame(d.v, d.xs - d.x, a_e2e=-0.2)
    sm['controlsState'].longControlState = 'off'
    d.p.update(sm)
    self.assertEqual(d.p.stop_target_state, 0.0)
    self.assertEqual(d.p.stop_rule.state, S.IDLE)
    self.assertEqual(d.p.stop_rule.odo, 0.0)

  def test_the_urgent_rule_works_on_the_new_minimum(self):
    # a hard plan (-3.5 from 1 s on) and the module's request: the urgent rule lowers the lowest of them toward the plan
    p, q = make(3), make(3, '{"urgent": false}')
    for _ in range(30):
      for r in (p, q):
        sm = frame(12.0, 50.0, a_e2e=-0.2, plan_a=hard_plan())
        r.update(sm)
    self.assertGreater(p.urgency, 0.0)
    self.assertEqual(q.urgency, 0.0)
    self.assertLess(p.output_a_target, q.output_a_target - 0.2)
    self.assertGreaterEqual(p.output_a_target, -3.5)
    # the module's state is the same in both
    self.assertEqual(p.stop_target_state, q.stop_target_state)

  def test_the_clip_holds(self):
    d = Drive(v=18.0, xs=40.0, a_e2e=-0.2)
    for _ in range(100):
      d.step()
    self.assertGreaterEqual(min(e[1] for e in d.log), -3.5)

  def test_published_fields(self):
    d = Drive(a_e2e=-0.2).run(3.0)
    sent = []
    pm = types.SimpleNamespace(send=lambda name, msg: sent.append((name, msg)))
    d.p.publish_longitudinal_plan_sp(make_sm(), pm)
    msg = sent[-1][1].longitudinalPlanSP
    self.assertEqual(msg.stopTargetState, d.p.stop_target_state)
    self.assertGreater(msg.stopTargetDist, 1.0)
    self.assertLess(msg.stopTargetAccel, -0.3)
    self.assertAlmostEqual(msg.stopTargetDist, d.p.stop_rule.out.remaining, places=3)
    q = make(3)
    q.update(make_sm())
    sent.clear()
    q.publish_longitudinal_plan_sp(make_sm(), pm)
    msg = sent[-1][1].longitudinalPlanSP
    self.assertEqual((msg.stopTargetDist, msg.stopTargetAccel, msg.stopTargetState), (0.0, 0.0, 0.0))

  def test_planner_time_per_frame(self):
    import time
    p = make(3)
    sms = [frame(12.0, 50.0 - 0.3 * i) for i in range(200)]
    t0 = time.perf_counter()
    for sm in sms:
      p.stop_rule.update(12.0, sm['modelV2'].position.x, sm['modelV2'].velocity.x, False, 0.0, 0.0, False)
    per = (time.perf_counter() - t0) / len(sms)
    self.assertLess(per, 0.001)  # well below the planner's 50 ms frame


if __name__ == "__main__":
  unittest.main()
