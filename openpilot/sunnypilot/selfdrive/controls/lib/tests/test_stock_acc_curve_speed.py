"""
Controller 4's curve speed rule (stock_acc_curve_speed.py): the braking that brings the car to the speed at which the model's path needs at most
LAT of lateral acceleration. It only lowers the planner's request, at a limited jerk in both directions.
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
  return StockAccCurveSpeed(kw.pop('lat', 1.8), kw.pop('cap', 2.0), kw.pop('jerk', 1.0), **kw)


def run(r, n, m, v_ego=20.0, a_ego=0.0, a_other=0.5, roll=0.0):
  return [r.update(m, roll, v_ego, a_ego, a_other) for _ in range(n)]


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


if __name__ == "__main__":
  unittest.main()
