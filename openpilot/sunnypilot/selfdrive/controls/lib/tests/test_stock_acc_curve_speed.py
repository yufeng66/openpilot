"""
Controller 4's curve speed rule (stock_acc_curve_speed.py): the braking that brings the car to the speed at which the model's path needs at most
a limit of lateral acceleration (LAT, or with the steering table the lower of LAT and a share of the steering). It only lowers the planner's request,
at a limited jerk in both directions.
"""
import math
import unittest
from types import SimpleNamespace as NS
from unittest import mock

import numpy as np

from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib import stock_acc_curve_speed as C
from openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_curve_speed import StockAccCurveSpeed

T = np.array(ModelConstants.T_IDXS)
G = 9.81


def path(v=20.0, k=0.0, t_curve=0.0, sign=1.0):
  """a path at the planned speed v: straight until t_curve, then a curve of curvature k (yaw rate k * v)"""
  yr = [sign * k * v if t >= t_curve else 0.0 for t in T]
  return NS(position=NS(t=T.tolist()), velocity=NS(x=[v] * len(T)), orientationRate=NS(z=yr))


def expected_need(v_ego, v, k, t_curve, roll=0.0, lat=1.8, sign=1.0):
  best = C.A_FREE
  for t in T:
    if 0.0 < t < 6.0 and t >= t_curve and k > 0:
      va2 = max(lat + sign * G * roll, 0.3) / (k * v / max(v, 3.0))
      best = min(best, (va2 - v_ego ** 2) / (2 * max(v * t, 5.0, v_ego * C.T_MIN)))
  return best


def rule(**kw):
  return StockAccCurveSpeed(**kw)


def run(r, n, m, v_ego=20.0, a_ego=0.0, a_other=0.5, roll=0.0):
  return [r.update(m, roll, v_ego, a_ego, a_other) for _ in range(n)]


class TestConstants(unittest.TestCase):
  def test_the_numbers_of_the_rule(self):
    r = StockAccCurveSpeed()
    self.assertEqual((r.lat, r.cap, r.jerk, r.share, r.tol, r.steer, r.dt), (1.8, 2.0, 1.0, 0.80, 0.10, True, 0.05))


class TestGeometry(unittest.TestCase):
  def test_a_straight_path_needs_nothing(self):
    self.assertEqual(rule().need(path(), 0.0, 20.0), C.A_FREE)

  def test_a_curve_ahead(self):
    for k, t_curve in ((0.01, 3.0), (0.02, 4.0), (0.005, 1.0)):
      with self.subTest(k=k, t_curve=t_curve):
        got = rule().need(path(20.0, k, t_curve), 0.0, 20.0)
        self.assertAlmostEqual(got, expected_need(20.0, 20.0, k, t_curve), places=6)
    # by hand: k = 0.01 from 3 s: the allowed speed^2 = 1.8 / 0.01 = 180; the first curve point after 3 s is at d = 20 * t
    t1 = T[T >= 3.0][0]
    self.assertAlmostEqual(rule().need(path(20.0, 0.01, 3.0), 0.0, 20.0), (180.0 - 400.0) / (2 * 20.0 * t1), places=6)
    r = rule()
    r.need(path(20.0, 0.01, 3.0), 0.0, 20.0)
    self.assertAlmostEqual(r.worst[0], math.sqrt(180.0), places=6)
    self.assertAlmostEqual(r.worst[1], 0.01, places=9)

  def test_the_bank(self):
    # lat = v * yaw_rate - g * roll: a left curve (yaw > 0) on a road that leans right (roll > 0) allows more, a right curve less
    for sign in (1.0, -1.0):
      for roll in (0.03, -0.03):
        with self.subTest(sign=sign, roll=roll):
          got = rule().need(path(20.0, 0.01, 3.0, sign), roll, 20.0)
          self.assertAlmostEqual(got, expected_need(20.0, 20.0, 0.01, 3.0, roll, sign=sign), places=6)
    self.assertLess(rule().need(path(20.0, 0.01, 3.0, -1.0), 0.03, 20.0), rule().need(path(20.0, 0.01, 3.0, 1.0), 0.03, 20.0))

  def test_points_from_0_to_6_s_only_and_the_slow_plan_floor(self):
    m = path(20.0, 0.01, 6.0)  # the curve starts at 6 s: outside the look-ahead
    self.assertEqual(rule().need(m, 0.0, 20.0), C.A_FREE)
    m = path(1.0, 0.0)  # planned at 1 m/s with yaw 0.03: k = 0.03 / 3 = 0.01
    m.orientationRate.z = [0.03] * len(T)
    r = rule()
    r.need(m, 0.0, 20.0)
    self.assertAlmostEqual(r.worst[1], 0.01, places=9)

  def test_empty_and_non_finite_input(self):
    # no usable point: the free constant, above every request the planner can make
    self.assertGreater(C.A_FREE, 2.0)
    empty = NS(position=NS(t=[]), velocity=NS(x=[]), orientationRate=NS(z=[]))
    self.assertEqual(rule().need(empty, 0.0, 20.0), C.A_FREE)
    for v_ego, roll in ((math.nan, 0.0), (20.0, math.nan), (math.inf, 0.0)):
      self.assertEqual(rule().need(path(20.0, 0.05, 1.0), roll, v_ego), C.A_FREE)
    m = path(20.0, 0.05, 3.0)
    m.orientationRate.z[5] = math.nan  # the points after a bad one are not used (their distance is unknown)
    self.assertEqual(rule().need(m, 0.0, 20.0), C.A_FREE)

  def test_the_distance_floor_grows_with_speed(self):
    # a curve right ahead: the nearest points count at v_ego * T_MIN (15 m at 30 m/s), not at their own few metres
    for v_ego in (4.0, 20.0, 30.0):
      with self.subTest(v_ego=v_ego):
        got = rule().need(path(20.0, 0.02, 0.0), 0.0, v_ego)
        self.assertAlmostEqual(got, expected_need(v_ego, 20.0, 0.02, 0.0), places=6)
    self.assertEqual(C.T_MIN, 0.5)
    self.assertAlmostEqual(rule().need(path(20.0, 0.02, 0.0), 0.0, 30.0), (90.0 - 900.0) / (2 * 15.0), places=6)
    r = rule()
    r.need(path(20.0, 0.02, 0.0), 0.0, 30.0)
    self.assertAlmostEqual(r.worst[2], 15.0, places=6)


class TestStates(unittest.TestCase):
  CURVE = path(20.0, 0.02, 3.0)  # a_need about -1.8

  def test_it_starts_after_025_s_and_only_from_25_mph(self):
    r = rule()
    out = run(r, 5, self.CURVE)
    self.assertEqual(out[:4], [0.5] * 4)
    self.assertTrue(r.active)
    self.assertLess(out[4], 0.5)
    r = rule()
    self.assertLess(r.need(path(20.0, 0.05, 1.0), 0.0, 11.0), -0.3)  # a need ...
    self.assertEqual(run(r, 50, path(20.0, 0.05, 1.0), v_ego=11.0), [0.5] * 50)  # ... but below 25 mph it never starts
    self.assertFalse(r.active)
    r = rule()
    run(r, 5, path(20.0, 0.05, 1.0), v_ego=11.2)
    self.assertTrue(r.active)
    run(r, 20, path(20.0, 0.05, 1.0), v_ego=8.0)  # once started it goes on below (a curve that 8 m/s is still too fast for)
    self.assertTrue(r.active)
    self.assertEqual(r.state, 'active')

  def test_the_start_value(self):
    step = 1.0 * 0.05
    for a_other, a_ego, start in ((-0.5, 0.3, -0.5), (1.0, 0.4, 0.4), (1.0, -0.3, 0.0)):
      with self.subTest(a_other=a_other, a_ego=a_ego):
        r = rule()
        out = run(r, 5, self.CURVE, a_other=a_other, a_ego=a_ego)
        self.assertAlmostEqual(r.rq, start - step, places=9)  # the start, then one step toward the need on the same frame
        self.assertAlmostEqual(out[-1], min(a_other, start - step), places=9)

  def test_the_cap_and_the_jerk_limit_in_both_directions(self):
    r = rule(cap=1.0, jerk=1.0)
    sharp, mild = path(20.0, 0.05, 1.0), path(20.0, 0.006, 3.0)
    rqs = []
    for k in range(200):
      r.update(sharp if k < 120 else mild, 0.0, 20.0, 0.0, 1.0)
      rqs.append(r.rq)
    self.assertAlmostEqual(min(rqs), -1.0, places=9)  # the cap
    self.assertLessEqual(max(abs(d) for d in np.diff(rqs)), 0.05 + 1e-9)
    self.assertGreater(max(np.diff(rqs)), 0.04)  # it also rises (toward the milder need) at the limit
    self.assertLess(r.a_need, -0.3)
    self.assertGreater(r.a_need, -1.0)

  def test_the_release_rises_to_the_planners_request_without_a_step(self):
    r = rule()
    run(r, 100, self.CURVE, a_other=0.6)
    self.assertLess(r.rq, -1.0)
    out = []
    with mock.patch.object(C.cloudlog, 'info') as info:
      for _ in range(200):
        out.append(r.update(path(), 0.0, 20.0, 0.0, 0.6))
    self.assertFalse(r.active)
    self.assertEqual(out[-1], 0.6)
    self.assertLessEqual(max(np.diff(out)), 0.05 + 1e-9)  # never more than jerk * dt, also at the end
    self.assertEqual(out.index(0.6), next(i for i, x in enumerate(out) if x >= 0.6))
    self.assertEqual(info.call_count, 1)
    msg = info.call_args[0][0]
    self.assertFalse(msg['on'])
    self.assertLess(msg['rq_min'], -1.0)
    self.assertGreater(msg['seconds_on'], 5.0)

  def test_a_renewed_need_lowers_the_target_again(self):
    r = rule()
    run(r, 100, self.CURVE)
    rqs = [r.rq]
    for m in [path()] * 10 + [self.CURVE] * 10:
      r.update(m, 0.0, 20.0, 0.0, 0.5)
      rqs.append(r.rq)
    self.assertTrue(r.active)
    self.assertGreater(rqs[10], rqs[0])  # it rose on the straight ...
    self.assertLess(rqs[-1], rqs[10])  # ... and falls again for the curve
    self.assertLessEqual(max(abs(d) for d in np.diff(rqs)), 0.05 + 1e-9)

  def test_the_hold_in_a_long_curve(self):
    # at about the allowed speed in the curve a_need is slightly positive: the rule holds the request there (below a_other), it does not hand the
    # car back to the cruise law inside the curve
    r = rule()
    run(r, 100, self.CURVE, v_ego=20.0, a_other=1.0)
    self.assertTrue(r.active)
    m = path(9.4, 0.02, 0.0)  # in the curve: the allowed speed is sqrt(1.8 / 0.02) = 9.49 m/s
    out = run(r, 200, m, v_ego=9.4, a_other=1.0)
    self.assertTrue(r.active)
    self.assertGreater(r.a_need, 0.0)
    self.assertAlmostEqual(out[-1], r.a_need, places=6)
    self.assertLess(out[-1], 0.1)

  def test_the_end_needs_both_conditions(self):
    # (a) rq at or above a_other but the path still asks for braking (a lead car brakes harder in the curve): active, the request is a_other
    r = rule()
    run(r, 100, self.CURVE)
    out = run(r, 50, self.CURVE, a_other=-2.5)
    self.assertTrue(r.active)
    self.assertEqual(out[-1], -2.5)
    self.assertGreaterEqual(r.rq, -2.5)
    # (b) no need any more but rq still below a_other: active, rising at the limit; (c) both: it ends, and the request is a_other
    out = run(r, 2, path(), a_other=0.5)
    self.assertTrue(r.active)
    out += run(r, 200, path(), a_other=0.5)
    self.assertFalse(r.active)
    self.assertEqual(out[-1], 0.5)
    self.assertLessEqual(max(np.diff(out)), 0.05 + 1e-9)

  def test_the_end_comes_only_after_end_s(self):
    r = rule()
    run(r, 100, self.CURVE)
    met_at, end_at = None, None
    for i in range(300):
      r.update(path(), 0.0, 20.0, 0.0, 0.5)
      if met_at is None and r.rq >= 0.5:
        met_at = i
      if end_at is None and not r.active:
        end_at = i
    self.assertEqual(r.end_n, 20)
    self.assertEqual(end_at - met_at, r.end_n - 1)  # rq meets a_other, and the end follows END_S later (the meeting frame counts as the first)

  def test_a_flicker_keeps_it_active_and_the_need_returns_at_once(self):
    r = rule()
    run(r, 30, self.CURVE, a_other=0.3)
    self.assertTrue(r.active)
    rqs, outs = [r.rq], []
    for m in [path()] * 10 + [self.CURVE] * 10:  # 0.5 s without need, then the need again
      outs.append(r.update(m, 0.0, 20.0, 0.0, 0.3))
      rqs.append(r.rq)
    self.assertTrue(r.active)
    self.assertLessEqual(max(outs), 0.3)
    self.assertLessEqual(max(rqs), 0.3)
    self.assertLessEqual(max(abs(d) for d in np.diff(rqs)), 0.05 + 1e-9)
    self.assertAlmostEqual(rqs[11] - rqs[10], -0.05, places=9)  # the first frame of the returned need lowers it at the jerk limit
    # and a flicker that waits at a_other: the rule sits at a_other (the request is a_other) and falls at once when the need returns
    r = rule()
    run(r, 8, self.CURVE, a_other=-0.2)  # (started 4 frames ago: rq about -0.4)
    run(r, 15, path(), a_other=-0.2)
    self.assertTrue(r.active)
    self.assertEqual(r.rq, -0.2)
    self.assertAlmostEqual(r.update(self.CURVE, 0.0, 20.0, 0.0, -0.2), -0.25, places=9)

  def test_a_dip_of_a_other_does_not_pull_rq_down_or_speed_it_up(self):
    r = rule()
    run(r, 30, self.CURVE, a_other=0.5)
    rq0 = r.rq
    run(r, 10, path(20.0, 0.004, 3.0), a_other=-3.0)  # a lead car brakes; the path asks for little braking: rq rises toward it, a_other is lower
    self.assertGreaterEqual(r.rq, rq0)
    rqs = [r.rq]
    for _ in range(10):
      r.update(path(), 0.0, 20.0, 0.0, 0.5)  # a_other back up: rq goes on at the jerk limit, not faster
      rqs.append(r.rq)
    self.assertLessEqual(max(np.diff(rqs)), 0.05 + 1e-9)
    r = rule()
    run(r, 30, self.CURVE, a_other=0.5)
    rq0 = r.rq
    out = run(r, 5, self.CURVE, a_other=rq0 - 1.0)  # a_other below rq: the request is a_other, rq is not pulled down beyond its own step
    self.assertEqual(out[-1], rq0 - 1.0)
    self.assertGreaterEqual(r.rq, rq0 - 5 * 0.05 - 1e-9)

  def test_closed_loop_on_a_long_curve(self):
    # a toy car (request -> acceleration through a 0.3 s lag, a set-speed law as a_other) on a ramp of radius 140 m for 300 m at 45 mph:
    # one start, no acceleration inside the curve after the braking, the sideways acceleration close to the limit of 1.8
    R, length, vset, dt = 140.0, 300.0, 45.0 / 2.2369, 0.05
    tt = [10.0 * (i / 32) ** 2 for i in range(33)]
    def model(s, v):
      yr = [v / R if 150.0 <= s + v * t <= 150.0 + length else 0.0 for t in tt]
      return NS(position=NS(t=tt), velocity=NS(x=[v] * 33), orientationRate=NS(z=yr))
    r = rule()
    v, s, a, a_cr, req, starts, braked, a_max_after, lat_max = vset, 0.0, 0.0, 0.0, 0.0, 0, False, -9.0, 0.0
    with mock.patch.object(C.cloudlog, 'info'):
      for _ in range(2400):
        a_cr += float(np.clip(float(np.clip(vset - v, -0.5, 1.0)) - a_cr, -0.8 * dt, 0.8 * dt))
        was = r.active
        out = r.update(model(s, v), 0.0, v, a, a_cr)
        starts += r.active and not was
        req += float(np.clip(out - req, -1.0 * dt, 0.5 * dt))
        a += (req - a) * dt / 0.3
        v = max(v + a * dt, 0.0)
        s += v * dt
        braked |= a < -0.3
        if 150.0 <= s <= 150.0 + length:
          lat_max = max(lat_max, v * v / R)
          if braked:
            a_max_after = max(a_max_after, a)
        if s > 600.0:
          break
    self.assertEqual(starts, 1)
    self.assertLess(a_max_after, 0.3)
    self.assertLess(lat_max, 1.95)
    self.assertGreater(v, 19.0)  # back near the set speed after the curve

  def test_reset_and_bad_input(self):
    r = rule()
    run(r, 20, self.CURVE)
    with mock.patch.object(C.cloudlog, 'info') as info:
      r.reset()
    self.assertFalse(r.active)
    self.assertIsNone(info.call_args[0][0]['v_ego'])
    self.assertEqual(r.update(path(), 0.0, 20.0, 0.0, 0.5), 0.5)
    r = rule()
    run(r, 60, self.CURVE)
    prev = r.rq
    for _ in range(20):  # no path at all: a frame without need, the request rises at the limit
      out = r.update(NS(position=NS(t=[]), velocity=NS(x=[]), orientationRate=NS(z=[])), math.nan, math.nan, math.nan, 0.5)
      self.assertTrue(math.isfinite(out))
      self.assertLessEqual(r.rq - prev, 0.05 + 1e-9)
      prev = r.rq

  def test_the_start_is_logged(self):
    r = rule()
    with mock.patch.object(C.cloudlog, 'info') as info:
      run(r, 5, self.CURVE)
    msg = info.call_args[0][0]
    self.assertTrue(msg['on'])
    self.assertEqual(msg['v_ego'], 20.0)
    self.assertLess(msg['a_need'], -1.0)
    self.assertAlmostEqual(msg['curvature'], 0.02, places=4)

  def test_random_sequences(self):
    # the request is never above a_other, and the rule's request never changes by more than jerk * dt while active
    rng = np.random.default_rng(5)
    for case in range(40):
      jerk = float(rng.uniform(0.5, 3.0))
      r = rule(jerk=jerk, cap=float(rng.uniform(0.5, 2.5)))
      prev_rq, was = None, False
      for _ in range(400):
        m = path(float(rng.uniform(5, 30)), float(rng.choice([0.0, 0.002, 0.01, 0.03])), float(rng.uniform(0, 6)), float(rng.choice([-1, 1])))
        a_other = float(rng.uniform(-3, 2))
        out = r.update(m, float(rng.normal(0, 0.03)), float(rng.uniform(5, 30)), float(rng.uniform(-2, 2)), a_other)
        self.assertLessEqual(out, a_other, case)
        if was and r.active:
          self.assertLessEqual(abs(r.rq - prev_rq), jerk * 0.05 + 1e-9, case)
        prev_rq, was = r.rq, r.active


class TestReviewFindings(unittest.TestCase):
  def test_a_start_under_harder_braking_starts_at_the_rules_own_target(self):
    # (review 12-21) another rule brakes harder than this rule would when it starts: the rule's request is its own target from the first frame
    # (at most the cap), so when the other braking ends the request is the rule's own, not the other rule's level released at this rule's jerk
    for k, t_curve in ((0.0053, 3.0), (0.03, 1.0)):
      with self.subTest(k=k):
        m = path(k=k, t_curve=t_curve)
        need = expected_need(20.0, 20.0, k, t_curve)
        target = max(need, -2.0)
        self.assertLess(need, C.START_A)
        r = rule()
        out = run(r, 5, m, a_other=-3.0, a_ego=-3.0)
        self.assertTrue(r.active)
        self.assertAlmostEqual(r.rq, target, places=9)
        self.assertEqual(out[-1], -3.0)                       # the other rule's braking is still the request
        out = run(r, 1, m, a_other=0.5, a_ego=-3.0)           # ... and when it ends, the request is the rule's own
        self.assertAlmostEqual(out[-1], target, places=9)
        self.assertGreaterEqual(out[-1], -2.0)                # never below the cap

  def test_an_absurd_speed_does_not_raise(self):
    r = rule()
    out = [r.update(path(k=0.01), 0.0, 1e200, 0.0, 0.5) for _ in range(12)]
    self.assertTrue(all(math.isfinite(x) for x in out))
    self.assertGreaterEqual(min(out), -2.0)


MPH = 1 / 2.23694
# the car's learned factors on 12-21 (route 00000209), 15 to 85 mph
TABLE = ([v * MPH for v in range(15, 90, 5)], [1.73, 1.88, 2.02, 2.15, 2.24, 2.29, 2.31, 2.32, 2.37, 2.48, 2.57, 2.61, 2.66, 2.71, 2.81])


def factor(v, table=TABLE):
  return min(max(float(np.interp(v, *table)), 1.5), 4.0)


def steer_rule(table=TABLE, **kw):
  r = rule(**kw)
  with mock.patch.object(C.cloudlog, 'info'):
    r.set_steer_table(*table)
  return r


def one_point(t, k, v=20.0):
  """a path whose only curved point is at time t (the planned speed is v)"""
  tt = [0.0, t]
  return NS(position=NS(t=tt), velocity=NS(x=[v, v]), orientationRate=NS(z=[0.0, k * v]))


class TestSteeringLimit(unittest.TestCase):
  def test_the_limit_by_speed(self):
    for k, sharp in ((0.05, True), (0.02, True), (0.004, False), (0.002, False)):
      with self.subTest(k=k):
        r = steer_rule()
        r.need(one_point(3.0, k, 25.0), 0.0, 30.0)
        va = r.worst[0]
        self.assertEqual(r.worst_lim[1], 0.0)
        if sharp:  # below about 31 mph 80 % of the steering is less than 1.8: the allowed speed solves v^2 k = 0.8 F(v)
          self.assertLess(va, math.sqrt(1.8 / k) - 0.1)
          self.assertAlmostEqual(va * va * k, 0.8 * factor(va), delta=1e-3)
          self.assertAlmostEqual(r.worst_lim[0], 0.8 * factor(va), delta=1e-3)
        else:
          self.assertEqual(r.worst_lim[0], 1.8)
          self.assertEqual(va, math.sqrt(1.8 / k))

  def test_the_weights_and_the_ceiling(self):
    k = 0.004  # a fast curve: the plan limit is 1.8
    for t, w in ((0.1, 1.0), (0.5, 1.0), (0.75, 0.5), (0.9, 0.2), (1.0, 0.0), (2.0, 0.0)):
      r = steer_rule()
      r.need(one_point(t, k), 0.0, 30.0)
      self.assertAlmostEqual(r.worst_lim[1], w, places=9)
      self.assertAlmostEqual(r.worst_lim[0], 1.8 * (1 + 0.1 * w), places=9)
    r = steer_rule(share=0.95, tol=0.20)  # 0.95 * 1.2 is more than the ceiling: 0.98 of the steering
    r.need(one_point(0.3, 0.05), 0.0, 30.0)
    self.assertAlmostEqual(r.worst_lim[0], 0.98 * factor(r.worst[0]), delta=1e-3)
    # the clip of the learned factor: a very weak and a very strong table
    for f, lim in ((0.6, 0.8 * 1.5), (9.0, 0.8 * 4.0)):
      r = steer_rule(table=([5.0, 30.0], [f, f]), lat=9.0)
      r.need(one_point(3.0, 0.02), 0.0, 30.0)
      self.assertAlmostEqual(r.worst_lim[0], lim, places=9)

  def test_the_bank_is_outside_the_share(self):
    for sign, roll in ((1.0, 0.03), (-1.0, 0.03)):
      r = steer_rule()
      m = one_point(3.0, 0.02)
      m.orientationRate.z[1] *= sign
      r.need(m, roll, 30.0)
      va = r.worst[0]
      self.assertAlmostEqual(va * va * 0.02, 0.8 * factor(va) + sign * G * roll, delta=1e-3)

  def test_no_cliff_in_a_steady_curve(self):
    # the need as a function of the lateral acceleration in the curve: free at the limit of the plan, then falling without a step
    for v in (22 * MPH, 39 * MPH):
      lats = np.arange(1.2, 2.4, 0.005)
      needs = [steer_rule().need(path(v, la / v ** 2, 0.0), 0.0, v) for la in lats]
      self.assertLess(max(-np.diff(needs)), 0.05)
      plan = min(1.8, 0.8 * factor(v))
      at_plan = steer_rule().need(path(v, plan / v ** 2, 0.0), 0.0, v)
      self.assertAlmostEqual(at_plan, 0.0, delta=0.01)
      self.assertGreater(steer_rule().need(path(v, 1.05 * plan / v ** 2, 0.0), 0.0, v), rule(lat=plan).need(path(v, 1.05 * plan / v ** 2, 0.0), 0.0, v) + 0.1)

  def test_a_table_never_allows_more_than_lat_beyond_the_near_points(self):
    rng = np.random.default_rng(3)
    for _ in range(300):
      fs = np.clip(1.5 + np.cumsum(rng.uniform(-0.5, 0.8, 15)), 0.5, 6.0).tolist()
      r, roll, v = steer_rule(table=(TABLE[0], fs)), float(rng.normal(0, 0.03)), 35.0
      m = one_point(float(rng.uniform(1.0, 5.9)), float(rng.uniform(0.001, 0.08)))
      self.assertLessEqual(r.need(m, roll, v), rule().need(m, roll, v))
      self.assertFalse(r.worst_lim[0] > 1.8)  # (nan: no point asks for less than A_FREE)

  def test_off_or_no_usable_table_is_the_fixed_limit(self):
    v, f = TABLE
    bad = {'none': None, 'empty': ([], []), 'not lists': (None, None), 'nan factor': (v, [math.nan] + f[1:]), 'inf speed': (v[:-1] + [math.inf], f),
           'not rising': ([v[1], v[1]] + v[2:], f), 'falling': (v[::-1], f), 'lengths': (v[:-1], f), 'text': (['a'] * 15, f), 'huge': (v, [10 ** 400] + f[1:])}
    rng = np.random.default_rng(4)
    frames = [(path(float(rng.uniform(5, 30)), float(rng.choice([0.0, 0.002, 0.01, 0.03])), float(rng.uniform(0, 6)), float(rng.choice([-1, 1]))),
               float(rng.normal(0, 0.03)), float(rng.uniform(5, 30)), float(rng.uniform(-2, 2)), float(rng.uniform(-3, 2))) for _ in range(400)]

    def out(r):
      return [(r.update(*x), r.rq, r.a_need, r.active, r.worst_lim) for x in frames]
    ref = rule()
    base = out(ref)
    self.assertTrue(any(x[3] for x in base))
    for (m, roll, v_ego, _, _), x in zip(frames, base, strict=True):  # the formula of the one fixed limit, written out again
      need = C.A_FREE
      for t, p, y in zip(T, m.velocity.x, m.orientationRate.z, strict=True):
        if 0.0 < t < 6.0:
          va2 = max(1.8 + float(np.sign(y)) * G * roll, 0.3) / max(abs(y) / max(p, 3.0), 1e-5)
          need = min(need, (va2 - v_ego ** 2) / (2 * max(p * t, 5.0, v_ego * 0.5)))
      self.assertAlmostEqual(x[2], need, places=6)
    for name, table in bad.items():
      with self.subTest(table=name):
        r = steer_rule()
        with mock.patch.object(C.cloudlog, 'info') as info:
          for _ in range(3):
            r.set_steer_table(*(table or ([], [])))
        self.assertEqual(info.call_count, 1)  # one line for the change, not one per message
        self.assertFalse(info.call_args[0][0]['steer'])
        self.assertIsNone(r.table)
        self.assertEqual(out(r), base)
    self.assertNotEqual([x[2] for x in out(steer_rule())], [x[2] for x in base])

  def test_absurd_input_does_not_raise(self):
    for table in (([-1e308, 1e308], [-1e308, 1e308]), ([5.0], [2.0]), ([5.0, 5.0 + 1e-15], [1.6, 3.9])):
      r = steer_rule(table=table)
      for m, roll, v in ((path(k=0.01), 0.0, 1e200), (path(k=1e300), 1e308, 20.0), (path(k=1e300, sign=-1.0), 1e308, 20.0), (path(k=0.02), -0.5, 20.0),
                         (path(k=0.01), math.nan, 20.0), (path(k=math.nan), 0.0, 20.0), (path(v=1e308, k=1.0), 0.0, 20.0)):
        out = [r.update(m, roll, v, 0.0, 0.5) for _ in range(6)]
        self.assertTrue(all(math.isfinite(x) and -2.0 <= x <= 0.5 for x in out))

  def test_the_log_line(self):
    for r, lim, steer in ((steer_rule(), 0.8 * factor(9.0), True), (rule(), 1.8, False)):
      with mock.patch.object(C.cloudlog, 'info') as info:
        run(r, 5, path(20.0, 0.02, 3.0))
      msg = info.call_args[0][0]
      self.assertEqual((msg['steer'], msg['w']), (steer, 0.0))
      self.assertAlmostEqual(msg['lim'], lim, delta=0.03)


if __name__ == "__main__":
  unittest.main()
