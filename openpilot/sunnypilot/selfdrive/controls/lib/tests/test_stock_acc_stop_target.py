"""
Controller 4's stop-point target and gentle early braking (stock_acc_stop_target.py): the module alone, on synthetic plans.
The plans are the model's own shape: constant deceleration to a stop at a ground place X* (or to a slow roll), on ModelConstants.T_IDXS.
"""
import dataclasses
import hashlib
import math
import random
import unittest

from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib import stock_acc_stop_target as S
from openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_stop_target import StockAccStopTarget, DEFAULT

DT = 0.05
T = list(ModelConstants.T_IDXS)
INF = math.inf


def plan_stop(v, d, vmin=0.0):
  """(pos, vel): constant deceleration from v to vmin within the distance d (m); the car then keeps vmin. d <= 0: the stop is here"""
  if d <= 0.05 or v <= vmin + 0.05:
    return [0.0 + vmin * t for t in T], [vmin] * len(T)
  a = (v * v - vmin * vmin) / (2.0 * d)
  ts = (v - vmin) / a
  pos, vel = [], []
  for t in T:
    if t < ts:
      pos.append(v * t - 0.5 * a * t * t)
      vel.append(v - a * t)
    else:
      pos.append(d + vmin * (t - ts))
      vel.append(vmin)
  return pos, vel


def plan_late(v, d, a=2.0):
  """(pos, vel): the car keeps v and brakes at a late moment with a constant deceleration a to stop at the place d (a far stop point)"""
  d_brake = v * v / (2.0 * a)
  t0 = max(d - d_brake, 0.0) / v
  tb = v / a
  pos, vel = [], []
  for t in T:
    if t <= t0:
      pos.append(v * t)
      vel.append(float(v))
    elif t <= t0 + tb:
      dt = t - t0
      pos.append(v * t0 + v * dt - 0.5 * a * dt * dt)
      vel.append(v - a * dt)
    else:
      pos.append(d)
      vel.append(0.0)
  return pos, vel


def plan_cruise(v):
  return [v * t for t in T], [float(v)] * len(T)


def run(m, v, plan, n=1, lead=(False, 0.0), a_base=0.0, model_stop=False, override=False):
  out = None
  for _ in range(n):
    out = m.update(v, plan[0], plan[1], lead[0], lead[1], a_base, model_stop, override)
  return out


class ClosedLoop:
  """a perfect car (acceleration = the module's request, or the cruise acceleration a_cruise when the module has none) and a model plan that stops at the
  ground place xs (a constant deceleration from the car's state); the module is the one under test"""

  def __init__(self, v=12.0, xs=50.0, m=None, a_cruise=0.0, vmin=0.0, **kw):
    self.m = m or StockAccStopTarget(DT, **kw)
    self.v, self.x, self.xs, self.vmin, self.a_cruise = v, 0.0, xs, vmin, a_cruise
    self.log = []

  def step(self, xs=None, lead=(False, 0.0), model_stop=False, plan=None):
    if xs is not None:
      self.xs = xs
    pos, vel = plan if plan is not None else plan_stop(self.v, self.xs - self.x, self.vmin)
    out = self.m.update(self.v, pos, vel, lead[0], lead[1], self.a_cruise, model_stop)
    a = min(self.a_cruise, out.a_req) if out.a_req < INF else self.a_cruise
    v1 = max(self.v + a * DT, 0.0)
    self.x += 0.5 * (self.v + v1) * DT
    self.v = v1
    self.log.append((out.state, out.a_req, out.should_stop, self.v, self.x, out.remaining))
    return out

  def run(self, secs, **kw):
    for _ in range(round(secs / DT)):
      self.step(**kw)
    return self


class TestGrid(unittest.TestCase):
  def test_time_grid_is_the_models(self):
    self.assertEqual(len(S.T_IDXS), ModelConstants.IDX_N)
    for a, b in zip(S.T_IDXS, T, strict=True):
      self.assertAlmostEqual(a, b, places=9)


class TestTrigger(unittest.TestCase):
  def test_arms_after_the_persistence(self):
    m = StockAccStopTarget(DT)
    plan = plan_stop(10.0, 40.0)
    for i in range(3):
      self.assertEqual(run(m, 10.0, plan).state, S.IDLE, i)
    self.assertEqual(run(m, 10.0, plan).state, S.EARLY)  # 4 frames = 0.2 s

  def test_a_gap_of_one_frame_is_tolerated_two_restart_the_count(self):
    m = StockAccStopTarget(DT)
    stop, cruise = plan_stop(10.0, 40.0), plan_cruise(10.0)
    run(m, 10.0, stop, 3)
    run(m, 10.0, cruise)  # one frame with no stop in the plan
    self.assertEqual(run(m, 10.0, stop).state, S.EARLY)
    m = StockAccStopTarget(DT)
    run(m, 10.0, stop, 3)
    run(m, 10.0, cruise, 2)
    self.assertEqual(run(m, 10.0, stop, 3).state, S.IDLE)

  def test_speed_window(self):
    for v, armed in ((5.9, False), (6.1, True), (18.0, True), (18.1, False)):
      m = StockAccStopTarget(DT)
      self.assertEqual(run(m, v, plan_stop(v, 4.0 * v), 6).state == S.EARLY, armed, v)

  def test_plan_conditions(self):
    # the lowest speed must be below 2.5 m/s and below 0.55 x the speed, 1.5 to 9 s ahead
    for vmin, armed in ((2.4, True), (2.6, False)):
      m = StockAccStopTarget(DT)
      self.assertEqual(run(m, 12.0, plan_stop(12.0, 48.0, vmin=vmin), 6).state == S.EARLY, armed, vmin)
    m = StockAccStopTarget(DT)  # 7 m/s: 0.55 x 7 = 3.85, the plan's 2.4 is below both
    self.assertEqual(run(m, 7.0, plan_stop(7.0, 28.0, vmin=2.4), 6).state, S.EARLY)
    m = StockAccStopTarget(DT)  # 4.4 x ... the car at 6.1: 0.55 x 6.1 = 3.4: a plan that settles at 2.4 is fine, one that settles at 3.5 is not
    self.assertEqual(run(m, 6.1, plan_stop(6.1, 28.0, vmin=3.5), 6).state, S.IDLE)
    # the lowest speed already now (the car's own state, 0 s ahead) is not a stop plan
    m = StockAccStopTarget(DT)
    self.assertEqual(run(m, 10.0, ([0.0] * 33, [1.0] * 33), 6).state, S.IDLE)

  def test_no_arm_with_a_lead_near(self):
    for present, d, armed in ((True, 79.0, False), (True, 81.0, True), (False, 20.0, True), (True, math.nan, False)):
      m = StockAccStopTarget(DT)
      run(m, 10.0, plan_stop(10.0, 40.0), 12, lead=(present, d))
      self.assertEqual(m.state in (S.EARLY, S.TRUST), armed, (present, d))

  def test_a_lead_that_appears_releases_gently(self):
    c = ClosedLoop(v=12.0, xs=80.0, a_cruise=0.0).run(4.0)
    self.assertIn(c.m.state, (S.EARLY, S.TRUST))
    a_before = c.log[-1][1]
    self.assertLess(a_before, -0.5)
    # a lead 6 m ahead (before the target): after lead_on_s (4 frames) the module releases; the request rises at no more than ju_rel, with no step
    prev = a_before
    seen_release = False
    rises = []
    for _ in range(80):
      out = c.step(lead=(True, 6.0))
      if out.state == S.RELEASE:
        seen_release = True
        if out.a_req < INF and prev < INF:
          rises.append(out.a_req - prev)
      if out.a_req < INF and prev < INF:
        self.assertLessEqual(out.a_req - prev, DEFAULT.ju_rel * DT + 1e-9)
        self.assertGreaterEqual(out.a_req - prev, -DEFAULT.jd_trust * DT - 1e-9)
      prev = out.a_req
    self.assertTrue(seen_release)
    self.assertAlmostEqual(max(rises), DEFAULT.ju_rel * DT, places=6)  # the brake comes off at the release rate (3 m/s^3), no faster
    self.assertEqual(c.m.state, S.IDLE)
    self.assertEqual(c.log[-1][1], INF)


class TestEarlyBraking(unittest.TestCase):
  def test_request_starts_at_the_planners_own_and_falls_at_the_jerk_limit(self):
    m = StockAccStopTarget(DT)
    plan = plan_stop(12.0, 48.0, vmin=2.4)  # armed, not a trusted stop (2.4 m/s)
    out = run(m, 12.0, plan, 4, a_base=0.2)
    self.assertEqual(m.state, S.EARLY)
    prev = out.a_req
    self.assertAlmostEqual(prev, 0.2 - DEFAULT.jd_early * DT, places=6)  # starts at the planner's own request: no step
    for _ in range(40):
      out = m.update(12.0, plan[0], plan[1], False, 0.0, 0.2, False)
      self.assertLessEqual(out.a_req, 0.2 + 1e-9)
      self.assertGreaterEqual(out.a_req, prev - DEFAULT.jd_early * DT - 1e-9)  # no step: at most the jerk limit per frame
      prev = out.a_req
    self.assertAlmostEqual(prev, -DEFAULT.a_early, places=6)  # 12 m/s, 70 m: the need is 1.0 > A_EARLY

  def test_request_is_the_need_when_it_is_below_the_early_level(self):
    # a slow car with a far stop point: the need (v^2 / 2d = 0.6) is below the early level (0.7) and the request follows the need
    c = ClosedLoop(v=6.5, xs=38.0, vmin=2.4, stop_target=False).run(2.0)
    self.assertEqual(c.m.state, S.EARLY)
    _, a, _, v, _, _ = c.log[-1]
    self.assertAlmostEqual(a, -v * v / (2.0 * (c.m.x_goal - 3.0 - c.m.odo)), delta=0.02)
    self.assertGreater(a, -DEFAULT.a_early + 0.05)

  def test_early_level_follows_the_parameter(self):
    for a_early in (0.5, 0.8):
      m = StockAccStopTarget(DT, params=dataclasses.replace(DEFAULT, a_early=a_early))
      out = run(m, 12.0, plan_stop(12.0, 48.0, vmin=2.4), 80)
      self.assertAlmostEqual(out.a_req, -a_early, places=6)

  def test_release_when_the_plan_shows_no_slowdown(self):
    m = StockAccStopTarget(DT)
    stop, cruise = plan_stop(12.0, 48.0, vmin=2.4), plan_cruise(12.0)
    run(m, 12.0, stop, 60, a_base=0.1)
    self.assertEqual(m.state, S.EARLY)
    a0 = m._a_mod
    self.assertLess(a0, -0.6)
    # rel_s = 0.5 s (10 frames) after the plan stopped showing a slowdown: the early braking fades at the early rise rate (0.8 m/s^3, not the
    # target's release rate), up to the planner's own request
    states = []
    prev = a0
    rises = []
    for _ in range(100):
      out = m.update(12.0, cruise[0], cruise[1], False, 0.0, 0.1, False)
      states.append(out.state)
      if out.a_req < INF:
        rises.append(out.a_req - prev)
        self.assertLessEqual(out.a_req - prev, 0.8 * DT + 1e-9)
        self.assertLessEqual(out.a_req, 0.1 + 1e-9)  # never above the planner's own request
        prev = out.a_req
    self.assertAlmostEqual(max(rises), 0.8 * DT, places=6)
    self.assertEqual(states[8], S.EARLY)  # not yet
    self.assertEqual(states[-1], S.IDLE)
    self.assertIn(S.RELEASE, states)
    self.assertEqual(out.a_req, INF)

  def test_the_module_never_asks_for_more_than_the_planners_request(self):
    m = StockAccStopTarget(DT)
    plan = plan_stop(12.0, 48.0, vmin=2.4)
    for a_base in (0.5, 0.0, -0.3, -0.9, -2.0, 0.4):
      out = run(m, 12.0, plan, 10, a_base=a_base)
      if out.a_req < INF:
        # the planner takes the minimum: the module's request may be above a lowered a_base (the planner's request stands), never above the earlier one
        self.assertLessEqual(out.a_req, max(a_base, 0.5) + 1e-9)


class TestTarget(unittest.TestCase):
  def test_trust_after_the_stop_plan_holds(self):
    m = StockAccStopTarget(DT)
    plan = plan_stop(12.0, 48.0)
    self.assertEqual(run(m, 12.0, plan, 4).state, S.EARLY)
    self.assertEqual(run(m, 12.0, plan, 3).state, S.EARLY)
    self.assertEqual(run(m, 12.0, plan, 1).state, S.TRUST)  # trust_s = 0.2 s: 4 frames in a row below 1.5 m/s

  def test_a_roll_plan_above_the_trust_level_stays_early(self):
    m = StockAccStopTarget(DT)
    run(m, 12.0, plan_stop(12.0, 48.0, vmin=1.8), 60)
    self.assertEqual(m.state, S.EARLY)
    m = StockAccStopTarget(DT)
    run(m, 12.0, plan_stop(12.0, 48.0, vmin=1.2), 60)
    self.assertEqual(m.state, S.TRUST)

  def test_request_formula_in_the_ground_frame(self):
    # X* = 70 m, M = 3 m: the target is at 67 m. The perfect car follows -v^2 / (2 d), recomputed every frame: a constant deceleration to the target
    c = ClosedLoop(v=12.0, xs=50.0).run(5.0)
    for i, (st, a, _stop, v, x, rem) in enumerate(c.log):
      if i > 60 and st == S.TRUST and a > -DEFAULT.cap + 1e-6 and v > DEFAULT.floor_v:
        d = 50.0 - 3.0 - x
        self.assertAlmostEqual(a, -(v * v) / (2.0 * max(d, DEFAULT.d_min)), delta=0.12)
        self.assertAlmostEqual(rem, d, delta=0.5)  # (the test car integrates with the trapezoid rule, the module with the speed of the frame)

  def test_perfect_car_stops_at_the_target(self):
    for v, xs in ((12.0, 50.0), (9.0, 32.0), (15.0, 75.0)):
      c = ClosedLoop(v=v, xs=xs).run(30.0)
      stopped = [e for e in c.log if e[3] < DEFAULT.v_end]
      self.assertTrue(stopped, (v, xs))
      x_stop = stopped[0][4]
      self.assertAlmostEqual(x_stop, xs - DEFAULT.margin, delta=1.5, msg=(v, xs))  # (v_end 0.3 and the floor stop a little late)

  def test_cap(self):
    c = ClosedLoop(v=15.0, xs=40.0).run(6.0)  # a stop that needs 2.8 m/s^2 in 37 m: the module asks for 2.0 at most
    self.assertGreaterEqual(min(e[1] for e in c.log if e[1] < INF), -DEFAULT.cap - 1e-9)
    self.assertAlmostEqual(min(e[1] for e in c.log if e[1] < INF), -DEFAULT.cap, places=6)

  def test_floor_at_a_crawl(self):
    c = ClosedLoop(v=1.5, xs=100.0, vmin=0.0)  # far from the target at a crawl: need = 0.01, the floor 0.35 finishes the stop
    c.m._to(S.TRUST, 1.5)
    c.m.x_goal = 100.0
    for _ in range(20):
      c.step()
    self.assertGreater(c.log[-1][3], 0.5)
    self.assertAlmostEqual(c.log[-1][1], -DEFAULT.floor_a, delta=0.01)  # the formula gives -0.01: the floor holds the request at -0.35

  def test_the_distance_left_counts_at_least_d_min(self):
    m = StockAccStopTarget(DT)
    m.x_goal = m.odo + DEFAULT.margin + 0.5  # half a metre left to the target: the formula uses 1 m, not 0.5 (no big request at the last moment)
    self.assertAlmostEqual(m._need(1.2), 1.2 ** 2 / (2.0 * DEFAULT.d_min), places=9)
    m.x_goal = m.odo - 5.0  # the target is behind the car
    self.assertAlmostEqual(m._need(1.2), 1.2 ** 2 / (2.0 * DEFAULT.d_min), places=9)
    m.x_goal = None
    self.assertIsNone(m._need(1.2))

  def test_falls_and_rises_are_jerk_limited(self):
    c = ClosedLoop(v=14.0, xs=40.0).run(8.0)
    prev = None
    for st, a, *_ in c.log:
      if a < INF and prev is not None and prev < INF:
        self.assertGreaterEqual(a - prev, -DEFAULT.jd_trust * DT - 1e-9)
        # the rise: the target's own limit; when the module lets go (RELEASE) the brake comes off faster (ju_rel)
        self.assertLessEqual(a - prev, (DEFAULT.ju_rel if st == S.RELEASE else DEFAULT.ju_trust) * DT + 1e-9)
      prev = a

  def test_a_brief_wrong_plan_does_not_release_the_brake(self):
    c = ClosedLoop(v=12.0, xs=50.0).run(3.0)
    self.assertEqual(c.m.state, S.TRUST)
    a0 = c.log[-1][1]
    xg0 = c.m.x_goal
    # 5 frames (0.25 s) of a plan that shows a stop 25 m farther away, then the old stop again
    for _ in range(5):
      c.step(xs=75.0)
    self.assertLessEqual(c.m.x_goal - xg0, DEFAULT.r_far * 5 * DT + 0.2)  # moved away by no more than r_far x the time (+ the car's drift)
    self.assertLess(c.log[-1][1], a0 + 0.35)  # the request rises by at most about ju_trust x 0.25 s
    c.step(xs=50.0)
    self.assertEqual(c.m.state, S.TRUST)

  def test_a_nearer_stop_point_is_taken_at_once(self):
    c = ClosedLoop(v=12.0, xs=50.0).run(3.0)
    xg0 = c.m.x_goal
    for _ in range(3):  # the median of 3 readings follows after 2 frames
      c.step(xs=40.0)
    self.assertLess(c.m.x_goal, xg0 - 8.0)

  def test_x_star_is_held_when_the_plan_shows_no_stop_for_a_moment(self):
    c = ClosedLoop(v=12.0, xs=50.0).run(3.0)
    xg0 = c.m.x_goal
    for _ in range(15):  # 0.75 s of a plan with no stop (the car's speed all along)
      c.step(plan=plan_cruise(c.v))
    self.assertEqual(c.m.state, S.TRUST)
    self.assertEqual(c.m.x_goal, xg0)
    self.assertLess(c.log[-1][1], -0.5)  # still braking toward the same target
    for _ in range(10):  # longer than hold_s = 1 s in all
      c.step(plan=plan_cruise(c.v))
    self.assertEqual(c.m.state, S.RELEASE)

  def test_the_target_ignores_a_reading_closer_than_read_min_pos(self):
    # near the end the plan's stop point is within 1.5 m of the car: no reading, the old target stays
    c = ClosedLoop(v=12.0, xs=50.0).run(3.0)
    xg0 = c.m.x_goal
    c.step(plan=plan_stop(c.v, 1.0))
    self.assertAlmostEqual(c.m.x_goal, xg0, places=6)


class TestStop(unittest.TestCase):
  def _to_stop(self, **kw):
    c = ClosedLoop(v=10.0, xs=40.0, **kw)
    for _ in range(600):
      c.step()
      if c.m.state == S.STOP:
        break
    self.assertEqual(c.m.state, S.STOP)
    return c

  def test_should_stop_from_the_end_speed(self):
    c = ClosedLoop(v=10.0, xs=40.0)
    for _ in range(600):
      out = c.step()
      if c.v >= DEFAULT.v_end:
        self.assertFalse(out.should_stop)
      if c.m.state == S.STOP:
        break
    self.assertTrue(out.should_stop)
    self.assertLess(c.v, DEFAULT.v_end)
    self.assertLess(out.a_req, 0.0)  # a negative request while stopped

  def test_the_stop_ends_after_the_dwell(self):
    c = self._to_stop()
    n = 0
    while c.m.state == S.STOP:
      out = c.step()
      n += 1
      self.assertLess(n, 100)
    self.assertEqual(c.m.state, S.DONE)
    self.assertFalse(out.should_stop)
    self.assertEqual(out.a_req, INF)
    self.assertAlmostEqual(n * DT, DEFAULT.stop_dwell_s, delta=2 * DT)

  def test_the_models_stop_takes_over(self):
    c = self._to_stop()
    out = c.step(model_stop=True)
    self.assertEqual(out.state, S.DONE)  # the model's own shouldStop holds the car from here (the planner's stop candidates)
    self.assertEqual(out.a_req, INF)

  def test_a_lead_or_a_moving_car_ends_it(self):
    c = self._to_stop()
    for _ in range(6):
      c.step(lead=(True, 5.0))
    self.assertEqual(c.m.state, S.DONE)
    c = self._to_stop()
    c.v = 1.5
    c.step()
    self.assertEqual(c.m.state, S.DONE)

  def test_done_is_silent_until_the_car_moves_off(self):
    c = self._to_stop()
    for _ in range(100):
      if c.m.state != S.STOP:
        break
      c.step()
    self.assertEqual(c.m.state, S.DONE)
    # the car at 2.5 m/s (below rearm_v) with a plan that shows a stop: stays DONE and silent
    for _ in range(40):
      out = c.m.update(2.5, plan_stop(2.5, 20.0)[0], plan_stop(2.5, 20.0)[1], False, 0.0, 0.0, False)
      self.assertEqual(out.state, S.DONE)
      self.assertEqual(out.a_req, INF)
      self.assertFalse(out.should_stop)
    # above rearm_v: idle again; a stop plan at 10 m/s arms it as for any approach
    out = c.m.update(3.5, *plan_cruise(3.5), False, 0.0, 0.0, False)
    self.assertEqual(out.state, S.IDLE)
    run(c.m, 10.0, plan_stop(10.0, 40.0), 6)
    self.assertEqual(c.m.state, S.EARLY)

  def test_stopped_without_a_trusted_plan_is_released(self):
    m = StockAccStopTarget(DT)
    run(m, 12.0, plan_stop(12.0, 48.0, vmin=2.0), 10)
    self.assertEqual(m.state, S.EARLY)
    out = run(m, 0.1, plan_stop(0.1, 30.0, vmin=2.0), 2)  # the car has stopped (the network did it); the module never trusted the stop
    self.assertEqual(out.state, S.RELEASE)
    self.assertFalse(out.should_stop)


class TestSwitches(unittest.TestCase):
  def test_both_off_is_silent(self):
    m = StockAccStopTarget(DT, stop_target=False, early_brake=False)
    for _ in range(100):
      out = m.update(12.0, *plan_stop(12.0, 48.0), False, 0.0, 0.0, False)
      self.assertEqual((out.state, out.a_req, out.should_stop), (S.IDLE, INF, False))

  def test_stop_target_off_keeps_the_early_braking_only(self):
    c = ClosedLoop(v=12.0, xs=50.0, stop_target=False).run(10.0)
    states = {e[0] for e in c.log}
    self.assertIn(S.EARLY, states)
    self.assertNotIn(S.TRUST, states)
    self.assertNotIn(S.STOP, states)
    self.assertGreaterEqual(min(e[1] for e in c.log if e[1] < INF), -DEFAULT.a_early - 1e-9)

  def test_early_brake_off_has_no_request_until_the_target(self):
    m = StockAccStopTarget(DT, early_brake=False)
    plan = plan_stop(12.0, 48.0, vmin=2.0)  # armed but not a trusted stop
    out = run(m, 12.0, plan, 60, a_base=0.1)
    self.assertEqual(m.state, S.EARLY)
    self.assertEqual(out.a_req, INF)
    out = run(m, 12.0, plan_stop(12.0, 48.0), 30, a_base=0.1)  # a trusted stop: the target works
    self.assertEqual(m.state, S.TRUST)
    self.assertLess(out.a_req, 0.0)


class TestBadInput(unittest.TestCase):
  def test_non_finite_values_do_not_raise_and_do_not_trigger(self):
    nan, inf = math.nan, math.inf
    bad_plans = [([nan] * 33, [nan] * 33), ([0.0] * 33, [inf] * 33), ([nan] * 33, plan_stop(10.0, 40.0)[1]), ([0.0] * 10, [1.0] * 10), ([], [])]
    for pos, vel in bad_plans:
      m = StockAccStopTarget(DT)
      out = run(m, 10.0, (pos, vel), 20)
      self.assertEqual((out.state, out.a_req), (S.IDLE, INF))
    m = StockAccStopTarget(DT)
    out = run(m, nan, plan_stop(10.0, 40.0), 20)
    self.assertEqual((out.state, out.a_req), (S.IDLE, INF))
    out = run(m, inf, plan_stop(10.0, 40.0), 20)  # not finite: nothing happens (an infinite speed would break the ground frame)
    self.assertEqual(out.state, S.IDLE)

  def test_a_bad_frame_in_the_middle_of_a_stop_changes_nothing_big(self):
    c = ClosedLoop(v=12.0, xs=50.0).run(3.0)
    a0, odo0 = c.log[-1][1], c.m.odo
    out = c.m.update(math.nan, *plan_stop(10.0, 40.0), False, 0.0, 0.0, False)
    self.assertEqual(out.a_req, a0)  # the request holds, no step
    self.assertEqual(c.m.odo, odo0)
    # a plan that is not usable: no reading, the target is held, the request continues
    for _ in range(5):
      out = c.m.update(c.v, [math.nan] * 33, [math.nan] * 33, False, 0.0, 0.0, False)
      self.assertEqual(out.state, S.TRUST)
      self.assertLess(out.a_req, 0.0)

  def test_one_bad_number_in_the_plan_makes_it_unusable(self):
    pos, vel = plan_stop(10.0, 40.0)
    for i in (0, 12, 30):  # a NaN or an infinity at one point of the first 31: no trigger (the lowest speed of the rest must not count)
      for bad in (math.nan, math.inf):
        v2 = list(vel)
        v2[i] = bad
        m = StockAccStopTarget(DT)
        out = run(m, 10.0, (pos, v2), 20)
        self.assertEqual((out.state, out.a_req), (S.IDLE, INF), (i, bad))
    p2 = list(pos)
    q = max(range(31), key=lambda k: -vel[k] if True else 0)  # the first point of the lowest speed is the stop point: its position is bad
    q = min(range(31), key=lambda k: (vel[k], k))
    p2[q] = math.nan
    m = StockAccStopTarget(DT)
    for i in range(20):  # never armed, not even for a moment
      out = run(m, 10.0, (p2, vel))
      self.assertEqual((out.state, out.a_req), (S.IDLE, INF), i)
    # a bad number beyond the 31 points that the rule reads does not matter
    v3 = list(vel)
    v3[32] = math.nan
    m = StockAccStopTarget(DT)
    self.assertEqual(run(m, 10.0, (pos, v3), 6).state, S.EARLY)

  def test_non_finite_planner_request_or_lead_distance(self):
    m = StockAccStopTarget(DT)
    for i in range(20):
      out = m.update(12.0, *plan_stop(12.0, 48.0), False, 0.0, math.nan, False)
      self.assertFalse(math.isnan(out.a_req), i)  # no NaN request at any frame
      if m.state == S.EARLY and i == 3:
        self.assertAlmostEqual(out.a_req, -DEFAULT.jd_early * DT, places=9)  # a bad planner request counts as 0: the request starts from there, no step
    self.assertEqual(m.state, S.TRUST)
    self.assertTrue(math.isfinite(m._a_mod))
    m = StockAccStopTarget(DT)
    run(m, 12.0, plan_stop(12.0, 48.0), 20, lead=(True, math.inf))  # a lead with an infinite distance is not near
    self.assertEqual(m.state, S.TRUST)

  def test_override_in_idle_clears_the_count(self):
    m = StockAccStopTarget(DT)
    plan = plan_stop(10.0, 40.0)
    run(m, 10.0, plan, 3)
    run(m, 10.0, plan, 1, override=True)
    self.assertEqual(run(m, 10.0, plan, 3).state, S.IDLE)  # the count restarted: 3 frames after the override are not 4
    self.assertEqual(run(m, 10.0, plan, 1).state, S.EARLY)

  def test_override_and_reset(self):
    c = ClosedLoop(v=12.0, xs=50.0).run(4.0)
    self.assertEqual(c.m.state, S.TRUST)
    out = c.m.update(c.v, *plan_stop(c.v, 40.0), False, 0.0, 0.0, False, True)  # the driver on the pedals
    self.assertEqual((out.state, out.a_req, out.should_stop), (S.IDLE, INF, False))
    self.assertEqual(c.m.odo, 0.0)
    self.assertIsNone(c.m.x_goal)
    c = ClosedLoop(v=12.0, xs=50.0).run(4.0)
    c.m.reset()
    self.assertEqual((c.m.state, c.m.out.a_req, c.m.out.remaining), (S.IDLE, INF, 0.0))

  def test_speed_below_zero_counts_as_zero(self):
    m = StockAccStopTarget(DT)
    run(m, -0.5, plan_stop(10.0, 40.0), 10)
    self.assertEqual(m.state, S.IDLE)
    self.assertEqual(m.odo, 0.0)


class TestNoRegrets(unittest.TestCase):
  """sequences of the study's kind: a roll, a green light, a red light"""

  def test_a_green_light_during_the_approach_lets_the_car_go(self):
    c = ClosedLoop(v=12.0, xs=50.0).run(4.0)
    self.assertEqual(c.m.state, S.TRUST)
    # the light turns green: the plan shows no stop any more; after hold_s the target is released gently and the car accelerates again
    c.a_cruise = 0.5
    for _ in range(100):
      c.step(plan=plan_cruise(c.v))
    self.assertEqual(c.m.state, S.IDLE)
    self.assertEqual(c.log[-1][1], INF)
    self.assertGreater(c.v, 3.0)  # not stopped

  def test_the_roll_of_a_stop_sign_becomes_a_stop(self):
    # a plan that rolls through at 1.2 m/s (the network's request would turn positive): the target stops the car short of the roll's place
    c = ClosedLoop(v=11.0, xs=40.0, vmin=1.2)
    for _ in range(40 * 20):
      c.step()
      if c.m.state in (S.STOP, S.DONE):
        break
    self.assertIn(c.m.state, (S.STOP, S.DONE))
    self.assertLess(c.log[-1][4], 42.0)  # short of the plan's stop point


def to_final_approach(v_to=2.8, xs=50.0, **kw):
  """a perfect car on a stop plan until it is below v_to (the target is on)"""
  c = ClosedLoop(v=12.0, xs=xs, **kw)
  for _ in range(800):
    c.step()
    if c.v < v_to:
      break
  return c


class TestLeadInTheFinalMetres(unittest.TestCase):
  """review 12-20 and drive 1f8 12-20: with a trusted stop point (target and stop) a radar lead counts for the release only when it is nearer than the distance
  left to the target plus 5 m (never more than 80 m), and a lead nearer than 8 m always counts. Reason: the radar often shows the far side of a T junction or an
  intersection at 13 to 20 m (1f8 sign 3: a radar-only object at 20 m, model probability 0, at 3.1 to 3.2 m/s) and nobody else holds the car there.
  The early braking has no stop point yet: the 80 m rule."""

  def lead_at(self, c, offset):
    """the lead distance that is `offset` m beyond the limit's centre: the distance left to the target, as the module computes it in its next frame"""
    return c.m.x_goal - c.m.p.margin - (c.m.odo + c.v * DT) + offset

  def frames(self, c, offset, n=12):
    for _ in range(n):
      c.step(lead=(True, self.lead_at(c, offset)))
      if c.m.state == S.RELEASE:
        break

  def test_the_1f8_sign_3_case(self):
    # TRUST at 3.1 to 3.5 m/s, the target 1 to 7 m ahead, a radar-only object at 20 m (it comes nearer as the car moves)
    c = to_final_approach(v_to=3.45)
    self.assertEqual(c.m.state, S.TRUST)
    self.assertTrue(3.1 < c.v < 3.5, c.v)
    self.assertTrue(1.0 < c.m.out.remaining < 7.0, c.m.out.remaining)
    x0 = c.x
    for _ in range(400):
      c.step(lead=(True, 20.0 - (c.x - x0)))
      if c.m.state in (S.STOP, S.DONE):
        break
    self.assertEqual(c.m.state, S.STOP)
    self.assertTrue(c.log[-1][2])  # should_stop
    self.assertLess(c.log[-1][3], 0.3)
    for _ in range(10):  # the stop holds with the object ahead
      c.step(lead=(True, 15.0))
    self.assertEqual(c.m.state, S.STOP)
    for _ in range(40):
      c.step(lead=(True, 15.0))
    self.assertEqual(c.m.state, S.DONE)  # the module's own 1.5 s

  def test_a_far_lead_keeps_the_target_and_the_stop_at_any_speed(self):
    for d in (13.6, 17.6, 40.0, 79.0):
      c = to_final_approach()
      self.assertEqual(c.m.state, S.TRUST)
      for _ in range(400):
        c.step(lead=(True, d))
        if c.m.state in (S.STOP, S.DONE):
          break
      self.assertEqual(c.m.state, S.STOP, d)
      for _ in range(10):
        c.step(lead=(True, d))
      self.assertEqual(c.m.state, S.STOP, d)

  def test_a_lead_before_the_target_releases(self):
    for off in (-5.0, -1.0):  # rem 20: a lead at 15 m is before the target
      c = to_final_approach(v_to=8.0)
      self.assertGreater(c.m.out.remaining, 10.0)
      self.frames(c, off)
      self.assertEqual(c.m.state, S.RELEASE, off)

  def test_the_margin_is_5_m(self):
    for off, released in ((4.0, True), (6.0, False)):
      c = to_final_approach(v_to=8.0)
      self.assertTrue(c.m.out.remaining > 10.0)
      self.frames(c, off)
      self.assertEqual(c.m.state == S.RELEASE, released, off)
    # in the stop too (the distance left is then about 0 or below: the 8 m floor)
    for d, released in ((7.5, True), (8.5, False)):
      c = to_final_approach()
      for _ in range(400):
        c.step()
        if c.m.state == S.STOP:
          break
      for _ in range(6):
        c.step(lead=(True, d))
      self.assertEqual(c.m.state == S.DONE, released, d)

  def test_the_8_m_floor(self):
    for d, released in ((3.0, True), (7.5, True), (8.5, False)):
      c = to_final_approach()
      self.assertLess(c.m.out.remaining, 3.0)  # (so the margin gives less than 8 m)
      for _ in range(12):
        c.step(lead=(True, d))
        if c.m.state == S.RELEASE:
          break
      self.assertEqual(c.m.state == S.RELEASE, released, d)

  def test_no_distance_releases(self):
    for rem_speed in (2.8, 8.0):
      c = to_final_approach(v_to=rem_speed)
      for _ in range(12):
        c.step(lead=(True, math.nan))
      self.assertEqual(c.m.state, S.RELEASE, rem_speed)

  def test_never_more_than_80_m(self):
    for d, released in ((79.0, True), (81.0, False)):
      m = StockAccStopTarget(DT)
      m._to(S.TRUST, 3.0)
      m.x_goal = 103.0  # 100 m left to the target: the limit is min(80, 105)
      for _ in range(6):
        m.update(3.0, *plan_cruise(3.0), True, d, 0.0, False)
      self.assertEqual(m.state != S.TRUST, released, d)  # (a release from a hand-made state is over in the same frame: IDLE)

  def test_no_stop_point_falls_back_to_the_speed_rule(self):
    # (no goal in the target is not reachable by the plan: set by hand) below 3 m/s only a lead nearer than 8 m counts, above it 80 m
    for v, released in ((2.9, False), (3.2, True)):
      m = StockAccStopTarget(DT)
      m._to(S.TRUST, v)
      m.x_goal = None
      for _ in range(6):
        m.update(v, *plan_cruise(v), True, 17.0, 0.0, False)
      self.assertEqual(m.state != S.TRUST, released, v)

  def test_early_braking_keeps_the_80_m_rule(self):
    # no stop point yet (stop_target off keeps it in the early braking): a lead at 17 m below 3 m/s and at 50 m at 10 m/s release it (1f8 03:34:38)
    for v, d in ((2.5, 17.0), (10.0, 50.0)):
      m = StockAccStopTarget(DT, stop_target=False)
      m._to(S.EARLY, v)
      m._a_mod = -0.5
      for _ in range(6):
        m.update(v, *plan_stop(v, 4.0 * v), True, d, 0.0, False)
      self.assertEqual(m.state, S.RELEASE, (v, d))
    c = ClosedLoop(v=12.0, xs=50.0)  # the same in the default module in its first frames (EARLY before the trust)
    c.step()
    for _ in range(3):
      c.step()
    self.assertIn(c.m.state, (S.IDLE, S.EARLY))

  def test_the_lead_debounce(self):
    # on after 0.2 s (4 frames), counted again from where it left unless it was gone for 0.5 s (10 frames)
    plan = plan_stop(10.0, 40.0)
    for n_on, expect in ((3, S.EARLY), (4, S.RELEASE)):
      m = StockAccStopTarget(DT)
      run(m, 10.0, plan, 4)
      self.assertEqual(m.state, S.EARLY)
      run(m, 10.0, plan, n_on, lead=(True, 30.0))
      self.assertEqual(m.state, expect, n_on)
    for gap, released in ((9, True), (10, False)):
      m = StockAccStopTarget(DT)
      run(m, 10.0, plan, 4)
      run(m, 10.0, plan, 3, lead=(True, 30.0))
      run(m, 10.0, plan, gap)
      run(m, 10.0, plan, 3, lead=(True, 30.0))
      self.assertEqual(m.state == S.RELEASE, released, gap)


class TestFalsePlan(unittest.TestCase):
  """review 12-20: after the plan stops showing a stop the target does not get deeper (no reading: the request holds or rises)"""

  def trial(self, v0, g, d_stop=30.0):
    m = StockAccStopTarget(DT)
    v, a_min = v0, 0.0
    for f in range(int((g + 12) / DT)):
      plan = plan_stop(v, d_stop) if f * DT < g else plan_cruise(v)
      out = m.update(v, plan[0], plan[1], False, 0.0, 0.0, False)
      a = min(0.0, out.a_req) if out.a_req < INF else 0.0
      a_min = min(a_min, a)
      v = max(v + a * DT, 0.0)
    return a_min, v0 - v

  def test_a_short_false_stop_plan_costs_little(self):
    for v0 in (8.0, 12.0, 16.0):
      a_min, lost = self.trial(v0, 0.4)
      self.assertGreater(a_min, -0.5, v0)
      self.assertLess(lost, 1.0, v0)

  def test_the_request_does_not_fall_while_there_is_no_reading(self):
    c = ClosedLoop(v=12.0, xs=50.0).run(3.0)
    self.assertEqual(c.m.state, S.TRUST)
    a0 = c.log[-1][1]
    prev = a0
    for _ in range(18):  # 0.9 s without a stop in the plan: held for the reading, but never deeper
      c.step(plan=plan_cruise(c.v))
      self.assertGreaterEqual(c.log[-1][1], prev - 1e-9)
      prev = c.log[-1][1]
    self.assertEqual(c.m.state, S.TRUST)


class TestPinnedNumbers(unittest.TestCase):
  """the numbers that the user decided on (12-19/20), as literals: a change of one must be a deliberate change of this test"""

  def test_defaults(self):
    d = DEFAULT
    self.assertEqual((d.cap, d.margin, d.a_early, d.trust_v, d.jd_trust, d.lead_d), (2.0, 3.0, 0.7, 1.5, 1.5, 80.0))
    self.assertEqual((d.v_arm_min, d.v_arm_max, d.stop_dwell_s, d.rearm_v), (6.0, 18.0, 1.5, 3.0))
    self.assertEqual((d.h_low, d.h_frac, d.t_min, d.t_max, d.arm_s), (2.5, 0.55, 1.5, 9.0, 0.2))
    self.assertEqual((d.jd_early, d.ju, d.ju_trust, d.ju_rel), (1.0, 0.8, 1.5, 3.0))
    self.assertEqual((d.lead_on_s, d.rel_s, d.lead_final_v, d.lead_final_d, d.v_end, d.lead_margin), (0.2, 0.5, 3.0, 8.0, 0.3, 5.0))

  def test_numbers_in_the_behaviour(self):
    c = ClosedLoop(v=15.0, xs=75.0).run(8.0)  # the request reaches the cap 2.0 only for a stop that needs more than 1.5
    reqs = [e[1] for e in c.log if e[1] < INF]
    self.assertGreaterEqual(min(reqs), -2.0)
    c = ClosedLoop(v=15.0, xs=40.0).run(4.0)
    self.assertAlmostEqual(min(e[1] for e in c.log), -2.0, places=6)
    # the target is 3.0 m short of X*: a perfect car stops there
    c = ClosedLoop(v=9.0, xs=32.0).run(20.0)
    x_stop = next(e[4] for e in c.log if e[3] < 0.3)
    self.assertAlmostEqual(x_stop, 29.0, delta=1.5)
    # the early braking is at most 0.7 and arms only between 6 and 18 m/s
    m = StockAccStopTarget(DT)
    out = run(m, 12.0, plan_stop(12.0, 48.0, vmin=2.4), 80)
    self.assertAlmostEqual(out.a_req, -0.7, places=6)
    for v, armed in ((5.95, False), (6.05, True), (17.95, True), (18.05, False)):
      m = StockAccStopTarget(DT)
      self.assertEqual(run(m, v, plan_stop(v, 4.0 * v), 6).state == S.EARLY, armed, v)


class TestMoreCases(unittest.TestCase):
  def test_the_stop_request_is_negative_on_every_stop_frame(self):
    c = ClosedLoop(v=10.0, xs=40.0)
    n = 0
    for _ in range(900):
      out = c.step()
      if out.state == S.STOP:
        n += 1
        self.assertTrue(out.should_stop)
        self.assertLess(out.a_req, 0.0)
        self.assertAlmostEqual(out.a_req, -0.5, delta=0.5)
      if out.state == S.DONE:
        break
    self.assertGreaterEqual(n, 25)  # 1.5 s

  def test_raw_readings_are_dropped_after_three_missing_frames(self):
    m = StockAccStopTarget(DT)
    run(m, 12.0, plan_stop(12.0, 48.0), 6)
    self.assertEqual(len(m._raw), 3)
    run(m, 12.0, plan_cruise(12.0), 3)
    self.assertEqual(len(m._raw), 3)  # three frames without a reading keep them
    run(m, 12.0, plan_cruise(12.0), 1)
    self.assertEqual(m._raw, [])

  def test_a_new_reading_after_a_pause_is_not_averaged_with_old_ones(self):
    m = StockAccStopTarget(DT)
    run(m, 12.0, plan_stop(12.0, 48.0), 6)
    run(m, 12.0, plan_cruise(12.0), 5)
    self.assertEqual(m._raw, [])
    run(m, 12.0, plan_stop(12.0, 30.0), 1)
    self.assertEqual(len(m._raw), 1)


class TestSlowedByAGlide(unittest.TestCase):
  """v_short: how much slower a glide has made the car; it counts only in the arming test of rule H"""

  def test_it_widens_the_arming_only(self):
    for v, short, armed in ((5.5, 0.0, False), (5.5, 0.4, False), (5.5, 0.6, True), (4.5, 1.6, True), (18.5, 1.0, False), (17.9, 1.0, True)):
      m = StockAccStopTarget(DT)
      for _ in range(4):
        out = m.update(v, *plan_stop(v, 30.0), False, 0.0, 0.0, False, v_short=short)
      self.assertEqual(out.state == S.EARLY, armed, (v, short))
    m = StockAccStopTarget(DT)
    for _ in range(4):
      m.update(5.5, *plan_stop(5.5, 30.0), True, 50.0, 0.0, False, v_short=2.0)  # a lead still blocks it
    self.assertEqual(m.state, S.IDLE)

  def test_no_or_a_bad_value_is_the_module_without_it(self):
    for v0, xs in ((12.0, 50.0), (7.0, 30.0), (6.2, 60.0), (5.8, 30.0)):
      logs = []
      for kw in ({}, {'v_short': 0.0}, {'v_short': -2.0}, {'v_short': INF}, {'v_short': math.nan}):
        c = ClosedLoop(v0, xs)
        c.m.update = lambda *a, u=c.m.update, kw=kw: u(*a, **kw)
        logs.append(c.run(12.0).log)
      for log in logs[1:]:
        self.assertEqual(log, logs[0])


def approaches():
  """constructed approaches, by name: the frames (the arguments of update) that a perfect car sees which follows the module with the switch
  steady_stop off, and what the module gave: (state, a_req, should_stop, remaining)"""
  out = {}

  def drive(name, v, xs, act=None, vmin=0.0, secs=20.0, a_base=0.0, moves_off=2.0):
    c = ClosedLoop(v=v, xs=xs, vmin=vmin, a_cruise=a_base)
    frames, given = [], []
    real = c.m.update

    def spy(*a):
      o = real(*a)
      frames.append(a)
      given.append((o.state, o.a_req, o.should_stop, o.remaining))
      return o
    c.m.update = spy
    for i in range(round(secs / DT)):
      c.step(**(act(i, c, c.xs - DEFAULT.margin - c.x) if act else {}))
      if c.m.state == S.DONE and moves_off:
        c.v = min(c.v + 0.1, moves_off)
    out[name] = (frames, given)

  gone = {}

  def green(name, v_max):  # the plan shows no stop from the moment when less than 0.8 m is left and the car is slower than v_max
    def act(i, c, left):
      if left < 0.8 and c.v < v_max:
        gone[name] = True
      return {'plan': plan_cruise(c.v + 2.0)} if name in gone else {}
    return act

  drive('plain', 12.0, 50.0)
  drive('slow car, near stop', 7.0, 20.0, a_base=0.3)
  drive('late stop plan', 10.0, 40.0, lambda i, c, left: {'plan': plan_cruise(c.v)} if c.x < 6.0 else {})
  drive('very late stop plan', 10.0, 40.0, lambda i, c, left: {'plan': plan_cruise(c.v)} if c.x < 8.0 else {})  # (the car rolls past the target)
  drive('plan brakes late', 11.0, 55.0, lambda i, c, left: {'plan': plan_late(c.v, c.xs - c.x)} if c.v > 1.0 and c.xs - c.x > 1.0 else {})
  drive('plan comes and goes', 11.0, 50.0, lambda i, c, left: {'plan': plan_cruise(c.v)} if i % 23 < 6 else {})
  drive('stop point moves', 11.0, 42.0, lambda i, c, left: {'xs': 42.0 + 2.5 * math.sin(i / 9.0)})
  drive('roll plan', 10.0, 40.0, vmin=1.2)
  drive('lead in the last metre', 11.0, 42.0, lambda i, c, left: {'lead': (True, 5.0)} if left < 0.7 else {})
  drive('green light in the last metre', 11.0, 42.0, green('fast', 1.9), a_base=0.4)
  drive('green light at a crawl', 11.0, 42.0, green('crawl', 0.9), a_base=0.4)
  drive('model stop', 11.0, 42.0, lambda i, c, left: {'model_stop': c.v < 0.2})
  return out


def replay(m, frames):
  given = []
  for a in frames:
    o = m.update(*a)
    given.append((o.state, o.a_req, o.should_stop, o.remaining))
  return given


class TestSteadyStop(unittest.TestCase):
  """the switch steady_stop (on by default in the planner, off in the bare constructor): the last d_min are braked along a line over the speed"""
  # sha256 of what the module of commit 7580c56b3b (before the switch existed) gives on approaches(), numbers with 9 decimals
  BEFORE = '1239476bd7ee09e289d5570c23e9ee87518ef126240954dc09f1b7d960d0e3bf'
  P = DEFAULT

  def line(self, v):
    return min(self.P.end_a + self.P.end_k * max(v - self.P.v_end, 0.0), self.P.cap)

  def test_off_is_the_module_as_it_was(self):
    self.assertFalse(StockAccStopTarget(DT).steady_stop)
    text = []
    for name, (frames, given) in approaches().items():
      self.assertEqual(replay(StockAccStopTarget(DT, steady_stop=False), frames), given, name)
      text += [name] + [f'{st} {a_req:.9f} {int(stop)} {rem:.9f}' for st, a_req, stop, rem in given]
    self.assertEqual(hashlib.sha256('\n'.join(text).encode()).hexdigest(), self.BEFORE)

  def check_pair(self, frames, name):
    """the same frames with the switch off and on, frame by frame. Returns (the number of frames that differ, the ones with the line at work)"""
    p, off, on = self.P, StockAccStopTarget(DT), StockAccStopTarget(DT, steady_stop=True)
    prev, differ, acts = INF, 0, []
    for i, f in enumerate(frames):
      a, b = off.update(*f), on.update(*f)
      msg = (name, i)
      v = max(f[0], 0.0)
      self.assertLessEqual(b.a_req, a.a_req, msg)          # never lighter than without the rule
      self.assertGreaterEqual(b.a_req, -p.cap - 1e-12, msg)
      self.assertEqual(b.should_stop, a.should_stop, msg)  # the stop flag as today
      if b.state != a.state:  # the release ends when the request has reached the planner's own: from a deeper request that is a little later
        self.assertEqual((b.state, a.state), (S.RELEASE, S.IDLE), msg)
      if b.state == S.TRUST and b.remaining < p.d_min and prev < INF:
        formula = min(max(v * v / 2.0, p.floor_a if v < p.floor_v else 0.0), p.cap)
        self.assertGreaterEqual(b.a_req, min(prev, -formula) - 1e-12, msg)  # only today's formula may go deeper than the frame before
        if b.a_req < a.a_req:
          acts.append((v, b.a_req, prev))
      elif b.state in (S.STOP, S.RELEASE) and prev < INF:
        self.assertGreaterEqual(b.a_req, min(prev, -p.stop_a if b.state == S.STOP else f[5]) - 1e-12, msg)
      elif b.a_req != a.a_req:  # let go again (the target moved away): back to today's request, at today's rise rate
        self.assertAlmostEqual(b.a_req - prev, p.ju_trust * DT, places=9, msg=msg)
      differ += b.a_req != a.a_req
      prev = b.a_req
    return differ, acts

  def test_on_never_lighter_and_never_deeper_than_the_frame_before(self):
    for name, (frames, _) in approaches().items():
      differ, _ = self.check_pair(frames, name)
      self.assertGreater(differ, 5, name)  # (the rule was at work in every one of them)

  def test_on_with_random_inputs(self):
    differ = 0
    for seed in range(150):
      r = random.Random(seed)
      v, xs, x, plan_kind, lead, frames = r.uniform(6.5, 13.0), r.uniform(18.0, 60.0), 0.0, 0, (False, 0.0), []
      for _ in range(400):
        if r.random() < 0.04:
          plan_kind = r.choice((0, 0, 0, 1, 2, 3))
        if r.random() < 0.01:
          lead = r.choice(((False, 0.0), (False, 0.0), (True, r.uniform(2.0, 40.0)), (True, math.nan)))
        if r.random() < 0.02:
          xs += r.uniform(-4.0, 4.0)
        d = xs - x
        pos, vel = (plan_stop(v, d) if plan_kind == 0 else plan_stop(v, d, vmin=r.uniform(0.5, 2.8)) if plan_kind == 1 else plan_cruise(v)
                    if plan_kind == 2 else ([math.nan] * 33, [math.nan] * 33))
        frames.append((v, pos, vel, *lead, r.uniform(-1.5, 0.8), v < 0.2 and r.random() < 0.1, r.random() < 0.002))
        need = v * v / (2.0 * max(d - DEFAULT.margin, 0.7))
        v = max(v + (r.uniform(-1.3, 0.3) * min(need, 3.0) + r.uniform(-0.8, 0.8)) * DT, 0.0)
        x += v * DT
      differ += self.check_pair(frames, seed)[0]
    self.assertGreater(differ, 500)

  def last_metre(self, on, a_mod, left=0.9):
    """the module in the target with `left` metres left (less one frame's travel) and the request a_mod, and the plan that keeps it there"""
    m = StockAccStopTarget(DT, steady_stop=on)
    run(m, 10.0, plan_stop(10.0, 40.0), 10)
    self.assertEqual(m.state, S.TRUST)
    m._a_mod, m._raw, m.x_goal = a_mod, [], m.odo + DEFAULT.margin + left
    return m, ([DEFAULT.margin + left] * 33, [0.0] * 33)

  def test_the_values_of_the_line(self):
    # the car in the last metre with the cap as the request of the frame before; the speed then stays: the request settles on the line
    for v, a in ((2.0, 2.0), (1.0, 1.49), (0.5, 1.14), (0.3, 1.0)):
      for on, want in ((True, a), (False, max(v * v / 2.0, DEFAULT.floor_a))):
        m, plan = self.last_metre(on, -DEFAULT.cap)
        prev = -DEFAULT.cap
        for _ in range(40):
          out = run(m, v, plan)
          self.assertEqual(out.state, S.TRUST)
          self.assertLessEqual(out.a_req - prev, DEFAULT.ju_trust * DT + 1e-9)  # the rise is limited as today
          prev = out.a_req
        self.assertAlmostEqual(prev, -want, places=9, msg=(v, on))
    # a lighter request of the frame before: the line does not make it deeper
    m, plan = self.last_metre(True, -0.6)
    for _ in range(10):
      self.assertAlmostEqual(run(m, 1.0, plan).a_req, -0.6, places=9)
    # a request of the frame before beyond the cap (the planner's own at the start): the line does not hold it there
    m, plan = self.last_metre(True, -3.0)
    self.assertAlmostEqual(run(m, 5.0, plan, 20).a_req, -DEFAULT.cap, places=9)

  def test_nothing_changes_before_the_last_metre(self):
    m, plan = self.last_metre(True, -DEFAULT.cap, left=1.2)  # 1.15 m left after the frame's travel
    out = run(m, 1.0, plan, 60)
    self.assertAlmostEqual(out.remaining, 1.15, places=6)
    self.assertAlmostEqual(out.a_req, -1.0 / (2.0 * 1.15), places=6)

  def test_the_stopped_state_and_the_end_of_the_target_as_today(self):
    frames, given = approaches()['plain']
    on = replay(StockAccStopTarget(DT, steady_stop=True), frames)
    k = next(i for i, g in enumerate(given) if g[0] == S.STOP)
    self.assertLess(frames[k][0], DEFAULT.v_end)
    self.assertGreaterEqual(frames[k - 1][0], DEFAULT.v_end)
    self.assertEqual([g[0] for g in on], [g[0] for g in given])
    self.assertEqual([g[2] for g in on], [g[2] for g in given])
    n = sum(g[0] == S.STOP for g in on)
    self.assertAlmostEqual(on[k + n - 1][1], -DEFAULT.stop_a, places=9)  # the request while stopped settles at stop_a, as today
    for i in range(k, k + n):
      self.assertLessEqual(on[i][1] - on[i - 1][1], DEFAULT.ju_trust * DT + 1e-9)
    # the target is given up (a green light, a lead): RELEASE in the same frame, and the brake comes off at the same rate
    for name in ('green light in the last metre', 'lead in the last metre'):
      frames, given = approaches()[name]
      on = replay(StockAccStopTarget(DT, steady_stop=True), frames)
      k = next(i for i, g in enumerate(given) if g[0] == S.RELEASE)
      self.assertEqual(next(i for i, g in enumerate(on) if g[0] == S.RELEASE), k, name)
      self.assertAlmostEqual(on[k][1] - on[k - 1][1], DEFAULT.ju_rel * DT, places=9, msg=name)
      self.assertLess(sum(g[0] == S.RELEASE for g in on) * DT, 1.0, name)


def random_frames(seed, n=400):
  """a car that follows some of the need, with plans that come and go, a stop point that moves, leads, bad numbers and the driver's accelerator"""
  r = random.Random(seed)
  v, xs, x, kind, lead, frames = r.uniform(6.5, 17.0), r.uniform(18.0, 90.0), 0.0, 0, (False, 0.0), []
  for _ in range(n):
    if r.random() < 0.04:
      kind = r.choice((0, 0, 0, 0, 1, 2, 3))
    if r.random() < 0.005:
      lead = r.choice(((False, 0.0), (False, 0.0), (True, r.uniform(2.0, 40.0)), (True, math.nan)))
    if r.random() < 0.02:
      xs += r.uniform(-4.0, 4.0)
    d = xs - x
    pos, vel = (plan_stop(v, d) if kind == 0 else plan_stop(v, d, vmin=r.uniform(0.5, 2.8)) if kind == 1 else plan_cruise(v) if kind == 2
                else ([math.nan] * 33, [math.nan] * 33))
    frames.append((v, pos, vel, *lead, r.uniform(-1.5, 0.8), v < 0.2 and r.random() < 0.1, r.random() < 0.001))
    need = v * v / (2.0 * max(d - DEFAULT.margin, 0.7))
    v = max(v + (r.uniform(-1.3, 0.1) * min(need, 3.0) + r.uniform(-0.8, 0.8)) * DT, 0.0)
    x += v * DT
  return frames


class TestUnitProfile(unittest.TestCase):
  """the switches unit_profile (a stop with the stopping profile of the car's own cruise unit) and unit_early, both off by default"""
  P = DEFAULT

  @staticmethod
  def make(early=False):
    return StockAccStopTarget(DT, steady_stop=True, unit_profile=True, unit_early=early)

  def test_off_and_unit_early_alone_change_nothing(self):
    m = StockAccStopTarget(DT)
    self.assertEqual((m.unit_profile, m.unit_early), (False, False))
    self.assertFalse(StockAccStopTarget(DT, unit_early=True).unit_early)
    sets = [f for f, _ in approaches().values()] + [random_frames(s) for s in range(60)]
    for i, frames in enumerate(sets):
      want = replay(StockAccStopTarget(DT, steady_stop=True), frames)
      self.assertEqual(replay(StockAccStopTarget(DT, steady_stop=True, unit_profile=False, unit_early=False), frames), want, i)
      self.assertEqual(replay(StockAccStopTarget(DT, steady_stop=True, unit_early=True), frames), want, i)

  def test_the_factor(self):
    m = self.make()
    self.assertEqual(m._front(0.0), 1.0)
    prev = 1.0
    for v in (0.5, 1.0, 2.0, 5.0, 10.0, 18.0):
      # the car that brakes with a scaled profile c * (prof_a + prof_k v) needs the distance of the factor's constant deceleration
      dx, u = 0.0, v
      while u > 0.0:
        dx += u * 1e-3 / (self.P.prof_a + self.P.prof_k * u)
        u -= 1e-3
      self.assertAlmostEqual(m._front(v), (self.P.prof_a + self.P.prof_k * v) * dx / (v * v / 2.0), delta=0.01)
      self.assertGreater(m._front(v), prev)
      prev = m._front(v)

  def test_never_lighter_than_the_constant_deceleration_before_the_last_metre(self):
    # steady speed and distance: the settled request is the deceleration to the target times the factor, at most the cap
    for v, left in ((10.0, 40.0), (8.0, 25.0), (5.0, 12.0), (3.0, 4.0), (2.0, 1.5), (9.0, 12.0)):
      m = self.make()
      run(m, 10.0, plan_stop(10.0, 40.0), 10)
      for _ in range(80):
        m._raw, m.x_goal = [], m.odo + self.P.margin + left + v * DT
        out = run(m, v, ([self.P.margin + left] * 33, [0.0] * 33))
      self.assertEqual(out.state, S.TRUST)
      const = v * v / (2.0 * left)
      self.assertLessEqual(out.a_req, -min(const, self.P.cap) + 1e-6, (v, left))
      self.assertAlmostEqual(out.a_req, -min(const * m._front(v), self.P.cap), places=2, msg=(v, left))

  def test_against_the_module_without_it_on_the_same_frames(self):
    # both in the target with d_min or more left: lighter only for a moment, after the stop point moved or after the end rule: at most 1.2 m/s^2, only
    # below 3.8 m/s. (Not counted: the 3 s after the two were in different states. A release from a deeper request ends later, so the next stop is
    # armed later; the delay is checked instead.) Never deeper than the cap, and never a faster change than the module's own limits
    lighter = below = total = late = 0
    p = self.P
    for frames in [f for f, _ in approaches().values()] + [random_frames(s) for s in range(150)]:
      a, b, prev, apart, arm = StockAccStopTarget(DT, steady_stop=True), self.make(), INF, -99, None
      for i, f in enumerate(frames):
        oa, ob = a.update(*f), b.update(*f)
        if ob.a_req < INF:
          self.assertGreaterEqual(ob.a_req, min(-p.cap, f[5], prev) - 1e-9)
          if prev < INF:
            self.assertLessEqual(ob.a_req - prev, max(p.ju_trust, p.ju, b._rel_rate) * DT + 1e-9, i)
            self.assertGreaterEqual(ob.a_req - prev, -p.jd_trust * DT - 1e-9 if ob.state != S.RELEASE else -INF, i)
        prev = ob.a_req
        if oa.state != ob.state:
          apart = i
        if oa.state == S.EARLY and ob.state in (S.RELEASE, S.IDLE):  # armed here, not yet there
          arm = i if arm is None else arm
          late = max(late, i - arm + 1)
        else:
          arm = None
        if oa.state == ob.state == S.TRUST and ob.remaining >= p.d_min and i - apart > 60:
          total += 1
          if ob.a_req > oa.a_req + 1e-9:
            lighter += 1
            self.assertLess(f[0], 3.8)
            self.assertLess(ob.a_req - oa.a_req, 1.2)
            below += ob.a_req > -min(f[0] ** 2 / (2.0 * ob.remaining), p.cap) + 0.35
    self.assertGreater(total, 5000)
    self.assertLess(lighter, 0.01 * total)
    self.assertLessEqual(late * DT, 0.5)
    self.assertEqual(below, 0)  # (then still within 0.35 m/s^2 of the constant deceleration)

  def last_metre(self, v, left, a_mod, n=60, a_base=0.0):
    """the speed and the distance stay: the request settles"""
    m = self.make()
    run(m, 10.0, plan_stop(10.0, 40.0), 10)
    m._a_mod, m._soft = a_mod, 0
    for _ in range(n):
      m._raw, m.x_goal = [], m.odo + self.P.margin + left + v * DT
      out = run(m, v, ([0.0] * 33, [0.0] * 33), a_base=a_base)
      if out.state != S.TRUST:
        break
    return m, out

  def test_the_end_line(self):
    p = self.P
    for v in (3.0, 2.0, 1.0):
      _, out = self.last_metre(v, 0.9, -p.cap)
      self.assertAlmostEqual(out.a_req, -max(p.prof_a + p.prof_k * v, v * v / (2.0 * (0.9 + p.end_room))), places=6, msg=v)
    _, out = self.last_metre(3.0, -2.0, -p.cap)  # the margin is nearly used: the need to stop within it is firmer than the line
    self.assertAlmostEqual(out.a_req, -p.cap, places=6)
    _, out = self.last_metre(1.0, 0.9, -0.5)     # never deeper than the frame before
    self.assertAlmostEqual(out.a_req, -0.5, places=6)
    for v in (1.5, 1.0):                         # past end_room: as without the switch
      _, out = self.last_metre(v, -2.7, -p.cap)
      self.assertAlmostEqual(out.a_req, -(p.end_a + p.end_k * (v - p.v_end)), places=6)

  def test_the_early_stop_report_and_its_conditions(self):
    p = self.P
    m, out = self.last_metre(0.7, 0.4, -0.7, n=StockAccStopTarget(DT).flag_n)
    self.assertEqual((out.state, out.should_stop), (S.STOP, True))
    m, out = self.last_metre(0.7, 0.4, -0.7, n=m.flag_n - 1)
    self.assertEqual(out.state, S.TRUST)                                     # not before flag_s
    for kw in ({'v': 0.85, 'left': 0.4}, {'v': 0.7, 'left': 0.7}, {'v': 0.7, 'left': -2.7}, {'v': 0.7, 'left': 0.4, 'a_base': -1.0}):
      self.assertEqual(self.last_metre(a_mod=-0.7, **kw)[1].state, S.TRUST, kw)  # too fast, too far, too far past it, the network brakes harder
    m, out = self.last_metre(0.7, 0.4, -p.cap, n=10)
    self.assertEqual(out.state, S.TRUST)                                     # the request is still deeper than flag_a
    _, out = self.last_metre(0.29, 0.7, -p.cap, n=1)
    self.assertEqual(out.state, S.STOP)                                      # below v_end always, as without the switch

  def rolling(self):
    m, out = self.last_metre(0.7, 0.4, -0.7)
    self.assertEqual(out.state, S.STOP)
    return m, ([0.0] * 33, [0.0] * 33)

  def test_the_stop_after_an_early_report(self):
    m, plan = self.rolling()
    self.assertEqual(run(m, 0.5, plan, 40, model_stop=True).state, S.STOP)   # rolling: the model's stop does not end it, nor the dwell time
    self.assertTrue(m.out.should_stop)
    self.assertEqual(run(m, 0.0, plan, m.dwell_n - 1).state, S.STOP)         # the dwell time runs from the halt
    self.assertEqual(run(m, 0.0, plan).state, S.DONE)
    m, plan = self.rolling()
    self.assertEqual(run(m, 0.5, plan, m.roll_n + m.dwell_n - 1).state, S.STOP)  # a car that does not halt: no longer than roll_s + stop_dwell_s
    self.assertEqual(run(m, 0.5, plan, 2).state, S.DONE)
    m, plan = self.rolling()
    self.assertEqual(run(m, 1.1, plan).state, S.DONE)                        # it moves off
    m, plan = self.rolling()
    self.assertEqual(run(m, 0.5, plan, m.lead_on_n, lead=(True, 4.0)).state, S.RELEASE)
    m, plan = self.rolling()
    self.assertEqual(run(m, 0.5, plan, override=True).state, S.IDLE)

  def test_the_target_is_kept_near_the_stop(self):
    p = self.P
    near, bad = ([0.0] * 33, [0.0] * 33), ([math.nan] * 33, [math.nan] * 33)
    for plan, v, left, want in ((near, 1.5, 0.5, S.TRUST), (bad, 1.5, 5.0, S.TRUST), (plan_cruise(1.5), 1.5, 0.5, S.RELEASE), (bad, 4.0, 5.0, S.RELEASE)):
      for on in (True, False):
        m = self.make() if on else StockAccStopTarget(DT, steady_stop=True)
        run(m, 10.0, plan_stop(10.0, 40.0), 10)
        m._raw, m._a_mod, states = [], -0.8, []
        for _ in range(m.hold_n + 5):
          m.x_goal = m.odo + p.margin + left + v * DT
          states.append(run(m, v, plan).state)
        self.assertEqual(S.RELEASE in states, not (on and want == S.TRUST), (on, v, left, want))

  def test_closed_loop(self):
    for v, xs in ((7.0, 30.0), (11.0, 60.0), (14.0, 90.0)):
      today, unit = (ClosedLoop(v, xs, m=m).run(30.0) for m in (StockAccStopTarget(DT, steady_stop=True), self.make()))
      self.assertEqual(unit.v, 0.0)
      self.assertAlmostEqual(unit.x, today.x, delta=1.0)
      self.assertLess(unit.x, xs)
      last = [next(e for e in c.log if e[2]) for c in (today, unit)]  # the first frame of the stop report
      self.assertLess(last[0][3], self.P.v_end)
      self.assertTrue(0.6 < last[1][3] < self.P.flag_v, last[1])
      self.assertGreater(last[1][1], -self.P.flag_a)

  def test_unit_early(self):
    p = self.P
    for early, limit in ((False, p.a_early), (True, p.a_early_unit)):
      m = self.make(early)
      m.trust_n = 10 ** 9  # (stay in the early stage)
      out = run(m, 12.0, plan_stop(12.0, 40.0), 60)
      self.assertEqual(out.state, S.EARLY)
      self.assertAlmostEqual(out.a_req, -limit, places=6)


if __name__ == '__main__':
  unittest.main()
