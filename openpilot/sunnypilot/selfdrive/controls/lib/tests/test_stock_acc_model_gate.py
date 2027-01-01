"""
The gate of controller 4 (stock_acc_model_gate.py): when the driving model's request counts.
A "preference" plan (the model would cruise slower than the car drives: the plan settles on a plateau a modest step below the car's
speed) must never open it; a stop, queue or slow-traffic plan (deep drop toward zero) must.
"""
import json
import math
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib import stock_acc_model_gate as G
from openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_model_gate import StockAccModelGate

T = np.array(ModelConstants.T_IDXS)


def preference_plan(v, ratio=0.7, tau=3.0):
  """the speed settles on ratio * v within a few seconds and stays there"""
  vp = ratio * v
  return (vp + (v - vp) * np.exp(-T / tau)).tolist()


def stop_plan(v, t_stop=6.0):
  """the speed falls to zero at t_stop and stays at zero"""
  return (v * np.clip(1.0 - T / t_stop, 0.0, 1.0)).tolist()


def flat_plan(v):
  return [v] * len(T)


def run(gate, n, v, plan, stop=False, curve=0.0, a_model=-1.0, a_ego=0.0):
  out = []
  for _ in range(n):
    out.append(gate.update(v, plan, stop, curve, a_model, a_ego))
  return out


class TestModelGate(unittest.TestCase):
  def test_closed_in_plain_cruising(self):
    gate = StockAccModelGate()
    self.assertFalse(any(run(gate, 400, 25.0, flat_plan(25.0))))
    self.assertFalse(any(run(gate, 400, 25.0, flat_plan(26.0))))  # the model would go faster: nothing to gate

  def test_preference_plans_do_not_open_it(self):
    # the car drives faster than the model would choose; the plan settles on a plateau. The study's worst sustained case on the
    # current model was a plan at 0.74 x the car's speed; the gate opens at 0.65.
    for v in (6.0, 12.0, 20.0, 30.0):
      for ratio in (0.95, 0.85, 0.75, 0.70):
        with self.subTest(v=v, ratio=ratio):
          gate = StockAccModelGate()
          self.assertFalse(any(run(gate, 400, v, preference_plan(v, ratio))))

  def test_stop_shaped_plan_opens_it(self):
    for v in (4.0, 12.0, 20.0, 30.0):
      with self.subTest(v=v):
        gate = StockAccModelGate()
        out = run(gate, 20, v, stop_plan(v))
        self.assertTrue(out[-1])
        self.assertEqual(gate.trigger, 'deep')
        self.assertEqual(out.index(True), gate.open_n - 1)  # after OPEN_S, not before

  def test_deep_drop_without_a_stop_opens_it(self):
    # slow traffic ahead: the plan falls to 40 % of the car's speed and recovers late
    v = 25.0
    plan = (v * (1.0 - 0.6 * np.exp(-((T - 6.0) / 2.5) ** 2))).tolist()
    gate = StockAccModelGate()
    self.assertTrue(run(gate, 20, v, plan)[-1])

  def test_a_single_glitchy_frame_does_not_open_it(self):
    gate = StockAccModelGate()
    for k in range(200):
      plan = stop_plan(20.0) if k % 20 == 7 else flat_plan(20.0)  # one deep frame in twenty
      self.assertFalse(gate.update(20.0, plan, False, 0.0, -1.0, 0.0))
    gate = StockAccModelGate()
    run(gate, gate.open_n - 1, 20.0, stop_plan(20.0))
    self.assertFalse(gate.update(20.0, flat_plan(20.0), False, 0.0, -1.0, 0.0))  # the count starts over
    self.assertFalse(any(run(gate, gate.open_n - 1, 20.0, stop_plan(20.0))))
    self.assertTrue(gate.update(20.0, stop_plan(20.0), False, 0.0, -1.0, 0.0))

  def test_model_should_stop_opens_it_at_once_and_holds(self):
    gate = StockAccModelGate()
    self.assertTrue(gate.update(0.0, flat_plan(0.0), True, 0.0, -1.0, 0.0))
    self.assertEqual(gate.trigger, 'stop')
    self.assertTrue(all(run(gate, 200, 0.0, flat_plan(0.0), stop=True)))  # holds while the model says stop (a long red light)
    out = run(gate, gate.stop_hold_n + 5, 0.0, flat_plan(3.0), stop=False)  # the plan shows a go: the model lets the stop go
    self.assertTrue(all(out[:gate.stop_hold_n]))  # then a short hold (a lead that drives off must not wait for the model's slow restart)
    self.assertFalse(out[-1])
    self.assertLess(gate.stop_hold_n, gate.hold_n)

  def test_standing_with_a_flat_plan_stays_closed(self):
    gate = StockAccModelGate()
    self.assertFalse(any(run(gate, 100, 0.0, flat_plan(0.0))))
    self.assertFalse(any(run(gate, 100, 0.0, stop_plan(0.0))))

  def test_crawling_to_a_stop_opens_it(self):
    # 3 m/s, the plan stops within 3 s: the drop (3 m/s) is above max(OPEN_ABS, 0.35 v)
    gate = StockAccModelGate()
    self.assertTrue(run(gate, 10, 3.0, stop_plan(3.0, 3.0))[-1])

  def test_curve_offset_opens_it(self):
    gate = StockAccModelGate()
    self.assertFalse(any(run(gate, 100, 20.0, flat_plan(20.0), curve=-0.04)))
    out = run(gate, 10, 20.0, flat_plan(20.0), curve=-0.2)
    self.assertTrue(out[-1])
    self.assertEqual(gate.trigger, 'curve')
    # the offset ramps back to zero: closed after the hold
    out = run(gate, gate.hold_n + 5, 20.0, flat_plan(20.0), curve=0.0)
    self.assertFalse(out[-1])

  def test_deep_plan_after_a_stop_keeps_the_long_hold(self):
    # the model's stop ends and the plan still shows a deep drop (a queue ahead): the long hold of a deep plan applies
    gate = StockAccModelGate()
    run(gate, 20, 0.0, flat_plan(0.0), stop=True)
    v = 10.0
    run(gate, 10, v, stop_plan(v))
    out = run(gate, gate.hold_n + 5, v, flat_plan(v))
    self.assertTrue(all(out[:gate.hold_n]))
    self.assertFalse(out[-1])

  def test_release_hysteresis_and_hold(self):
    v = 20.0
    gate = StockAccModelGate()
    run(gate, 10, v, stop_plan(v))
    self.assertTrue(gate.on)
    # the plan recovers to a drop that is below the opening margin (7 m/s) but above the keeping margin (4 m/s): stays open for good
    plan = flat_plan(v - 5.5)
    self.assertTrue(all(run(gate, 400, v, plan)))
    # below the keeping margin: closes after the hold time, not before
    out = run(gate, gate.hold_n + 5, v, flat_plan(v - 2.0))
    self.assertTrue(all(out[:gate.hold_n]))
    self.assertFalse(out[-1])
    # and does not chatter: the same plan that is inside the opening margin does not open it again
    self.assertFalse(any(run(gate, 100, v, plan)))

  def test_a_dip_back_inside_keeps_the_hold_running(self):
    v = 20.0
    gate = StockAccModelGate()
    run(gate, 10, v, stop_plan(v))
    run(gate, gate.hold_n - 3, v, flat_plan(v))
    self.assertTrue(gate.update(v, stop_plan(v), False, 0.0, -1.0, 0.0))  # a new deep frame restarts the hold
    self.assertTrue(all(run(gate, gate.hold_n, v, flat_plan(v))))

  def test_reset(self):
    gate = StockAccModelGate()
    run(gate, 10, 20.0, stop_plan(20.0))
    self.assertTrue(gate.on)
    gate.reset()
    self.assertFalse(gate.on)
    self.assertFalse(gate.update(20.0, flat_plan(20.0), False, 0.0, -1.0, 0.0))

  def test_missing_or_bad_plans_do_not_open_it(self):
    gate = StockAccModelGate()
    for plan in ([], [1.0] * 5, [math.nan] * 33, [math.inf] * 33):
      self.assertFalse(any(run(gate, 20, 20.0, plan)))
    # but the model's stop still counts without a plan
    self.assertTrue(gate.update(0.0, [], True, 0.0, -1.0, 0.0))

  def test_negative_or_nan_speed(self):
    gate = StockAccModelGate()
    self.assertFalse(any(run(gate, 20, -0.5, flat_plan(0.0))))

  def test_edges_are_logged_once_each(self):
    gate = StockAccModelGate()
    with mock.patch.object(G.cloudlog, 'info') as info:
      run(gate, 5, 20.0, flat_plan(20.0))
      self.assertEqual(info.call_count, 0)
      run(gate, 30, 20.0, stop_plan(20.0))
      self.assertEqual(info.call_count, 1)
      msg = info.call_args[0][0]
      self.assertTrue(msg['on'])
      self.assertEqual(msg['trigger'], 'deep')
      self.assertAlmostEqual(msg['v_ego'], 20.0)
      self.assertAlmostEqual(msg['plan_min'], 0.0, places=1)
      run(gate, 30, 20.0, flat_plan(20.0))
      self.assertEqual(info.call_count, 1)  # still inside the hold time
      run(gate, 100, 20.0, flat_plan(20.0))
      self.assertEqual(info.call_count, 2)
      self.assertFalse(info.call_args[0][0]['on'])
      run(gate, 100, 20.0, flat_plan(20.0))
      self.assertEqual(info.call_count, 2)

  def test_slow_approach_to_a_stop_keeps_it_open_until_the_model_stops(self):
    # a final deceleration of 0.3 to 1.2 m/s^2: the drop below the car's speed can never exceed the car's own speed, so below ~1.5 m/s
    # the margins alone would let go; the model's shouldStop comes only at v < 0.3. The plan that ends at zero keeps the gate open.
    for v0 in (4.0, 6.0, 10.0):
      for decel in (0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2):
        with self.subTest(v0=v0, decel=decel):
          gate = StockAccModelGate()
          v, opened, n = v0, False, 0
          while v >= 0.3:
            plan = np.maximum(0.0, v - decel * T).tolist()
            on = gate.update(v, plan, False, 0.0, -1.0, 0.0)
            opened = opened or on
            self.assertTrue(on or not opened, f'closed at v={v:.2f} before shouldStop')
            v -= decel * G.DT
            n += 1
            self.assertLess(n, 2000)
          self.assertTrue(opened)
          self.assertTrue(gate.update(v, np.zeros(len(T)).tolist(), True, 0.0, -1.0, 0.0))

  def test_recorded_stop_without_a_lead_keeps_it_open(self):
    # route 000001e8 (12-17): the car crawled at 0.35-0.4 m/s with the model's plan at 0 and its request still -0.36; the first version of the
    # gate closed at 0.38 m/s (the 1.5 s hold ran out before shouldStop could come) and the cruise law accelerated the car
    with open(os.path.join(os.path.dirname(__file__), 'stock_acc_gate_stop_000001e8.json')) as f:
      rows = json.load(f)['rows']
    gate = StockAccModelGate()
    on = [gate.update(v, [v] * 10 + [low] * 23, bool(ss), cur, a, 0.0) for v, low, a, ss, cur in rows]
    first = next(k for k, row in enumerate(rows) if on[k] and row[0] < 1.0)
    crawl = [k for k in range(first, len(rows)) if rows[k][1] < G.STOP_KEEP_V and rows[k][2] <= G.GO_A]
    self.assertGreater(len(crawl), 40)  # the crawl is in the data (plan at 0, the model's request still negative)
    self.assertTrue(all(on[k] for k in crawl))
    self.assertFalse(on[-1])  # at the end the plan shows a go (v 0.7 m/s, plan 2 m/s): the gate lets go again

  def test_a_stop_plan_wobbling_around_the_margin_while_the_car_rolls_keeps_the_long_hold(self):
    gate = StockAccModelGate()
    run(gate, 10, 8.0, stop_plan(8.0))
    run(gate, 5, 0.8, flat_plan(0.3))  # rolling at 0.8 m/s, the plan ends at a stop: kept by the stop plan
    out = run(gate, gate.hold_n + 5, 0.8, flat_plan(0.6))  # the plan's lowest speed wobbles just above STOP_KEEP_V
    self.assertTrue(all(out[:gate.hold_n]))
    self.assertFalse(out[-1])

  def test_a_stop_plan_opens_it_at_low_speed(self):
    # a slow approach to a stop line: below ~2 m/s the deep trigger cannot open (the drop cannot exceed the speed), the stop plan can
    for v in (0.8, 1.2, 1.8):
      with self.subTest(v=v):
        gate = StockAccModelGate()
        plan = np.maximum(0.0, v - 0.5 * T).tolist()  # stops within 2 s
        self.assertFalse(any(run(gate, 3, v, plan)))
        out = [gate.update(v, plan, False, 0.0, -0.3, 0.0) for _ in range(10)]
        self.assertTrue(out[-1])
        self.assertEqual(out.index(True), gate.open_n - 1 - 3)  # after OPEN_S (3 frames counted above, the count was not reset)
        self.assertEqual(gate.trigger, 'plan stop')
    # not at standstill-like speeds (that is the model's shouldStop)
    gate = StockAccModelGate()
    self.assertFalse(any(gate.update(0.3, flat_plan(0.0), False, 0.0, -0.3, 0.0) for _ in range(20)))

  def test_a_stop_plan_does_not_open_it_when_the_model_asks_to_go(self):
    # a creeping restart: the plan is still low but the model's request is not braking
    v = 1.0
    plan = np.maximum(0.0, v - 0.5 * T).tolist()
    for a_model in (G.STOP_OPEN_A + 0.01, 0.0, G.GO_A + 0.01, 0.3, 1.0):
      gate = StockAccModelGate()
      self.assertFalse(any(gate.update(v, plan, False, 0.0, a_model, 0.0) for _ in range(40)))
    gate = StockAccModelGate()
    self.assertTrue(run(gate, 10, v, plan)[-1])  # no request given: not a go
    # a request that brakes opens it
    gate = StockAccModelGate()
    self.assertTrue([gate.update(v, plan, False, 0.0, G.STOP_OPEN_A - 0.01, 0.0) for _ in range(10)][-1])

  def test_a_short_dropout_of_should_stop_at_standstill_keeps_it_open(self):
    # the model's shouldStop flickers while the car stands and the plan is still a stop (9 dropouts of 0.35-1.35 s in 67 min of standing)
    for drop_s in (0.4, 0.7, 1.0, 1.4):
      with self.subTest(drop_s=drop_s):
        gate = StockAccModelGate()
        self.assertTrue(gate.update(0.0, flat_plan(0.0), True, 0.0, -1.0, 0.0))
        self.assertTrue(all(run(gate, 100, 0.0, flat_plan(0.0), stop=True)))
        self.assertTrue(all(run(gate, round(drop_s / G.DT), 0.0, flat_plan(0.0), stop=False)))
        self.assertTrue(all(run(gate, 100, 0.0, flat_plan(0.0), stop=True)))
    # the model that asks to go (its request above GO_A), or a plan that shows a go, is not a dropout: the gate lets go after the short stop hold
    for plan, a_model in ((flat_plan(0.0), 0.2), (flat_plan(2.0), 0.0), (flat_plan(2.0), 0.2)):
      gate = StockAccModelGate()
      run(gate, 100, 0.0, flat_plan(0.0), stop=True)
      out = [gate.update(0.0, plan, False, 0.0, a_model, 0.0) for _ in range(gate.stop_hold_n + 3)]
      self.assertTrue(all(out[:gate.stop_hold_n]))
      self.assertFalse(out[-1])
    # a request that only wobbles around zero (inside GO_A) does not let go
    gate = StockAccModelGate()
    run(gate, 100, 0.0, flat_plan(0.0), stop=True)
    self.assertTrue(all(gate.update(0.0, flat_plan(0.0), False, 0.0, G.GO_A * 0.9, 0.0) for _ in range(100)))

  def test_onset_starts_at_the_planners_request_and_falls_at_the_onset_jerk(self):
    gate = StockAccModelGate()
    self.assertEqual(gate.onset(-0.3, 0.8), -0.3)  # closed: the model's request, unchanged
    run(gate, 10, 20.0, stop_plan(20.0))
    self.assertTrue(gate.on)
    out = [gate.onset(-0.3, 0.8) for _ in range(40)]
    self.assertAlmostEqual(out[0], 0.8)
    steps = np.diff(out)
    self.assertTrue(np.all(steps <= 1e-9))
    self.assertAlmostEqual(float(-steps.min()), G.ONSET_JERK * gate.dt)
    self.assertAlmostEqual(out[-1], -0.3)  # then it is the model's request
    # the model's request rising above the ramp takes over at once
    self.assertAlmostEqual(gate.onset(0.5, 0.8), 0.5)
    # a planner that brakes already: nothing to ramp
    gate = StockAccModelGate()
    run(gate, 10, 20.0, stop_plan(20.0))
    self.assertAlmostEqual(gate.onset(-0.3, -0.6), -0.3)
    # the start is capped (the cruise law's +2.0 at low speed would delay the model for a second)
    gate = StockAccModelGate()
    run(gate, 10, 20.0, stop_plan(20.0))
    self.assertAlmostEqual(gate.onset(-0.3, 2.0), G.ONSET_START_MAX)

  def test_onset_fall_rate_grows_with_depth_and_there_is_no_cliff(self):
    # the fall of the ramp per second for a constant model request: continuous in the request (no jump at -1.0)
    rates = []
    for a_model in np.arange(-0.2, -2.01, -0.1):
      gate = StockAccModelGate()
      run(gate, 10, 20.0, stop_plan(20.0))
      first, second = gate.onset(a_model, 1.0), gate.onset(a_model, 1.0)
      rates.append((first - second) / gate.dt)
    rates = np.array(rates)
    self.assertAlmostEqual(rates[0], G.ONSET_JERK)  # shallow: the base rate
    self.assertTrue(np.all(np.diff(rates) >= -1e-9))  # deeper is never slower
    self.assertLess(np.max(np.abs(np.diff(rates))), 0.4)  # and no step between neighbouring depths (the old bypass at -1.0 was a cliff)
    self.assertAlmostEqual(rates[-1], G.ONSET_JERK + G.ONSET_JERK_DEEP * (2.0 - G.ONSET_DEEP_FROM), places=3)

  def test_onset_is_a_transition_only(self):
    gate = StockAccModelGate()
    run(gate, 10, 20.0, stop_plan(20.0))
    out = [gate.onset(-0.3, 1.0) for _ in range(40)]
    self.assertAlmostEqual(out[-1], -0.3)
    # once it has met the model's request it follows it directly, in both directions and with any speed of change
    self.assertAlmostEqual(gate.onset(-0.8, 1.0), -0.8)
    self.assertAlmostEqual(gate.onset(0.4, 1.0), 0.4)
    self.assertAlmostEqual(gate.onset(-1.4, 1.0), -1.4)
    # while the ramp is still above the model's request, a change of the request is followed by the ramp (falls) or taken at once (rises)
    gate = StockAccModelGate()
    run(gate, 10, 20.0, stop_plan(20.0))
    self.assertAlmostEqual(gate.onset(-0.3, 1.0), 1.0)
    self.assertLess(gate.onset(-0.3, 1.0), 1.0)
    self.assertAlmostEqual(gate.onset(1.2, 1.0), 1.2)
    self.assertAlmostEqual(gate.onset(-0.3, 1.0), -0.3)  # done at once (the ramp had met the request)
    # a new opening starts a new transition
    run(gate, gate.hold_n + 5, 20.0, flat_plan(20.0))
    self.assertFalse(gate.on)
    self.assertEqual(gate.onset(-0.5, 1.0), -0.5)
    run(gate, 10, 20.0, stop_plan(20.0))
    self.assertAlmostEqual(gate.onset(-0.5, 1.0), 1.0)

  def test_the_stop_triggers_have_no_onset(self):
    gate = StockAccModelGate()
    gate.update(0.0, flat_plan(0.0), True, 0.0, -0.3, 0.0)
    self.assertEqual(gate.trigger, 'stop')
    self.assertEqual(gate.onset(-0.3, 1.0), -0.3)
    gate = StockAccModelGate()
    run(gate, 10, 1.0, np.maximum(0.0, 1.0 - 0.5 * T).tolist(), a_model=-0.3)
    self.assertEqual(gate.trigger, 'plan stop')
    self.assertEqual(gate.onset(-0.3, 1.0), -0.3)
    # a deep plan does
    gate = StockAccModelGate()
    run(gate, 10, 20.0, stop_plan(20.0))
    self.assertEqual(gate.trigger, 'deep')
    self.assertAlmostEqual(gate.onset(-0.3, 1.0), 1.0)

  def test_a_request_that_turns_positive_while_the_car_still_brakes_is_not_a_go(self):
    # a crawl to a stop at 0.3 m/s^2 (the final crawl), the model's request drifting to +0.3 while the car still brakes: the gate holds
    for decel in (0.3, 0.5):
      for r_end in (0.15, 0.3):
        with self.subTest(decel=decel, r_end=r_end):
          gate = StockAccModelGate()
          v, t_low, n, opened = 6.0, None, 0, False
          while v >= 0.3:
            t = n * G.DT
            if v < 0.6 and t_low is None:
              t_low = t
            a_model = -decel if t_low is None else min(-decel + (r_end + decel) * (t - t_low) / 0.3, r_end)
            plan = np.maximum(0.0, v - decel * T).tolist()
            on = gate.update(v, plan, False, 0.0, a_model, -decel)
            opened = opened or on
            self.assertTrue(on or not opened, f'closed at v={v:.2f}')
            v -= decel * G.DT
            n += 1
          self.assertTrue(opened)
          # and the same request with a car that no longer brakes is a go: the gate lets go
          out = [gate.update(0.2, flat_plan(0.0), False, 0.0, 0.3, 0.0) for _ in range(gate.stop_hold_n + 3)]
          self.assertFalse(out[-1])

  def test_the_onset_numbers_are_pinned(self):
    # literal values (not the module's constants), so a changed constant is caught: base rate 1.5 m/s^3, 4.2 at a request of -1.2
    # (1.5 + 3.0 * 0.9), the start capped at 1.5
    for a_model, rate in ((-0.2, 1.5), (-0.3, 1.5), (-1.2, 4.2)):
      with self.subTest(a_model=a_model):
        gate = StockAccModelGate()
        run(gate, 10, 20.0, stop_plan(20.0))
        first, second = gate.onset(a_model, 1.0), gate.onset(a_model, 1.0)
        self.assertAlmostEqual((first - second) / gate.dt, rate, places=6)
    gate = StockAccModelGate()
    run(gate, 10, 20.0, stop_plan(20.0))
    self.assertAlmostEqual(gate.onset(-0.3, 3.0), 1.5)

  def test_the_braking_rule_is_a_crawl_rule_with_a_dead_band(self):
    # below STOP_KEEP_V a request above GO_A is a go once the car's own acceleration is -0.15 or more: a car at -0.05 (no longer braking,
    # sensor noise) lets go of the stop
    gate = StockAccModelGate()
    gate.update(0.2, flat_plan(0.0), True, 0.0, -0.3, -0.5)
    self.assertTrue(gate.on)
    out = [gate.update(0.2, flat_plan(0.0), False, 0.0, 0.3, -0.05) for _ in range(gate.stop_hold_n + 3)]
    self.assertFalse(out[-1])
    # at STOP_KEEP_V and above the car's own acceleration does not matter: a go is a go even while the car brakes (the long hold applies)
    gate = StockAccModelGate()
    plan = np.maximum(0.0, 1.0 - 0.5 * T).tolist()
    run(gate, 10, 1.0, plan, a_model=-0.3, a_ego=-0.5)
    self.assertEqual(gate.trigger, 'plan stop')
    out = run(gate, gate.hold_n + 5, 1.0, plan, a_model=0.3, a_ego=-0.5)
    self.assertFalse(out[-1])

  def test_a_reset_that_closes_an_open_gate_is_logged(self):
    gate = StockAccModelGate()
    run(gate, 10, 20.0, stop_plan(20.0))
    with mock.patch.object(G.cloudlog, 'info') as info:
      gate.reset()
      self.assertEqual(info.call_count, 1)
      msg = info.call_args[0][0]
      self.assertFalse(msg['on'])
      self.assertIsNone(msg['v_ego'])
      gate.reset()
      self.assertEqual(info.call_count, 1)  # nothing to close

  def test_works_on_a_capnp_list(self):
    # the planner hands over modelV2.velocity.x, a capnp list reader (no slicing)
    from openpilot.cereal import messaging
    md = messaging.new_message('modelV2').modelV2
    md.velocity.x = stop_plan(20.0)
    gate = StockAccModelGate()
    self.assertTrue(run(gate, 10, 20.0, md.velocity.x)[-1])


def cd_plan(v, drop):
  """the model plans `drop` m/s less from 1 s on (a curve ahead: too shallow for the deep trigger)"""
  return [v] * G.PLAN_FROM_IDX + [v - drop] * (len(T) - G.PLAN_FROM_IDX)


def cd_run(gate, n, v, drop, pred, stop=False, a_model=-1.0, a_start=None, plan=None):
  out = []
  for _ in range(n):
    on = gate.update(v, cd_plan(v, drop) if plan is None else plan, stop, 0.0, a_model, 0.0, pred)
    out.append(on if a_start is None else gate.onset(a_model, a_start))
  return out


class TestCurveDrop(unittest.TestCase):
  """the third trigger 'curve drop': a drop of more than max(1.0, 0.08 v) AND a predicted lateral acceleration of 2.2 m/s^2 or more"""

  def test_opens_only_when_both_hold_for_open_s(self):
    gate = StockAccModelGate()
    out = cd_run(gate, 10, 20.0, 2.0, 2.3)  # margin max(1.0, 1.6) = 1.6
    self.assertEqual(out.index(True), gate.open_n - 1)
    self.assertEqual(gate.trigger, 'curve drop')
    for drop, pred in ((1.5, 3.0), (2.0, 2.1), (0.0, 2.8), (6.0, 0.0)):  # one sign alone (a drop of 6 is below deep's 7 at 20 m/s)
      with self.subTest(drop=drop, pred=pred):
        self.assertFalse(any(cd_run(StockAccModelGate(), 100, 20.0, drop, pred)))
    gate = StockAccModelGate()  # the least drop is 1.0 m/s at low speed
    self.assertFalse(any(cd_run(gate, 20, 8.0, 0.95, 2.5)))
    self.assertTrue(cd_run(gate, 20, 8.0, 1.05, 2.5)[-1])
    gate = StockAccModelGate()  # a frame without both signs restarts the count
    for k in range(100):
      self.assertFalse(gate.update(20.0, cd_plan(20.0, 2.0), False, 0.0, -1.0, 0.0, 2.3 if k % gate.open_n else 1.0))

  def test_other_triggers_count_through_an_early_opening(self):
    # frames 1-2: curve drop only (drop 1.8 at 20 m/s); from frame 3 on a deep drop (8). The gate without curve drop opens as 'deep' open_n
    # frames after frame 2. The early gate must hand over to the deep trigger at that same frame, not up to open_n - 1 frames later
    def run(curve_drop):
      gate = StockAccModelGate(curve_drop=curve_drop)
      rows = []
      for f in range(1, 14):
        gate.update(20.0, cd_plan(20.0, 1.8 if f <= 2 else 8.0), False, 0.0, -2.0, 0.0, 2.5)
        gate.onset(-2.0, 0.5)
        rows.append((gate.on, gate._early))
      return rows
    off, on = run(False), run(True)
    opens_off = [r[0] for r in off].index(True)
    self.assertLess([r[0] for r in on].index(True), opens_off)  # the curve drop opened it earlier
    self.assertTrue(on[opens_off - 1][1])
    self.assertFalse(on[opens_off][1])

  def test_keep_and_close(self):
    gate = StockAccModelGate()
    cd_run(gate, 10, 20.0, 2.0, 2.3)
    self.assertTrue(gate.on)
    self.assertTrue(all(cd_run(gate, 200, 20.0, 1.25, 1.95)))  # keep: drop > 0.75 * 1.6 = 1.2 and pred >= 2.2 - 0.3
    out = cd_run(gate, gate.hold_n + 2, 20.0, 1.15, 2.5)  # the drop is below the keep margin: closes HOLD_S later
    self.assertTrue(out[gate.hold_n - 1])
    self.assertFalse(out[-1])
    gate = StockAccModelGate()
    cd_run(gate, 10, 20.0, 2.0, 2.3)
    out = cd_run(gate, gate.hold_n + 2, 20.0, 2.0, 1.85)  # the curve is below the keep level
    self.assertFalse(out[-1])

  def test_the_switch_off_never_opens_it_and_the_thresholds(self):
    self.assertFalse(any(cd_run(StockAccModelGate(curve_drop=False), 200, 20.0, 5.0, 2.7)))
    self.assertEqual((G.CURVE_DROP_FRAC, G.CURVE_DROP_LAT), (0.08, 2.2))
    gate = StockAccModelGate()
    self.assertFalse(any(cd_run(gate, 50, 20.0, 1.55, 2.7)))  # margin 0.08 * 20 = 1.6
    self.assertFalse(any(cd_run(gate, 50, 20.0, 1.65, 2.15)))
    self.assertTrue(cd_run(gate, 10, 20.0, 1.65, 2.2)[-1])

  def test_the_onset_ramp_applies(self):
    gate = StockAccModelGate()
    out = cd_run(gate, gate.open_n + 3, 20.0, 2.0, 2.3, a_model=-1.0, a_start=0.5)
    self.assertAlmostEqual(out[gate.open_n - 1], 0.5)  # starts at the planner's own request
    self.assertLess(out[-1], 0.5)
    self.assertGreater(out[-1], -1.0)

  def test_a_stop_during_the_onset_is_not_held_back(self):
    # the gate is open on a curve drop and its ramp runs: a trigger that would have opened the closed gate (without curve drop) gets its own onset
    # at that frame. shouldStop: none (at once)
    gate = StockAccModelGate()
    cd_run(gate, gate.open_n + 1, 20.0, 2.0, 2.3, a_model=-1.0, a_start=1.0)
    self.assertFalse(gate._onset_done)
    out = cd_run(gate, 1, 20.0, 2.0, 2.3, stop=True, a_model=-1.0, a_start=1.0)
    self.assertEqual(out, [-1.0])
    self.assertEqual(gate.trigger, 'stop')
    # a stop plan (plan stop): none, after OPEN_S as for the closed gate
    gate = StockAccModelGate()
    v = 2.0  # at 2 m/s the margin is the least drop 1.0, and a plan to 0 is no deep drop (it needs more than 2.0)
    cd_run(gate, gate.open_n + 1, v, 1.2, 2.3, a_model=-0.8, a_start=1.0)
    self.assertFalse(gate._onset_done)
    ramp = cd_run(gate, gate.open_n, v, 0.0, 2.3, a_model=-0.8, a_start=1.0, plan=flat_plan(0.0))
    self.assertEqual(gate.trigger, 'plan stop')
    self.assertGreater(ramp[-2], -0.8)
    self.assertEqual(ramp[-1], -0.8)
    # a deep plan: the ramp is capped at the start of deep's own fresh ramp (here the planner's request has fallen to -0.2)
    gate = StockAccModelGate()
    cd_run(gate, gate.open_n + 1, 20.0, 2.0, 2.3, a_model=-1.0, a_start=1.5)
    before = cd_run(gate, gate.open_n - 1, 20.0, 8.0, 2.3, a_model=-1.0, a_start=-0.2)[-1]
    self.assertGreater(before, -0.2)
    self.assertEqual(cd_run(gate, 1, 20.0, 8.0, 2.3, a_model=-1.0, a_start=-0.2), [-0.2])
    self.assertEqual(gate.trigger, 'deep')

  def test_never_later_or_weaker_than_without_it(self):
    # random sequences of plans, stops, curves and requests: wherever the gate without curve drop is open, the gate with it is open too and its
    # request (after the onset) is never higher
    rng = np.random.default_rng(7)
    for case in range(120):
      new, old = StockAccModelGate(), StockAccModelGate(curve_drop=False)
      v, a_start, kind = 15.0, 1.0, 'flat'
      for _ in range(400):
        if rng.random() < 0.05:
          kind = str(rng.choice(['flat', 'cd', 'deep', 'stopplan', 'stop']))
        v = float(np.clip(v + rng.normal(0, 0.2), 0.0, 30.0))
        a_start = float(np.clip(a_start + rng.normal(0, 0.1), -1.5, 2.0))
        a_model = float(rng.uniform(-2.0, 0.3))
        pred = float(rng.uniform(1.5, 3.0))
        plan = {'flat': flat_plan(v), 'cd': cd_plan(v, 0.15 * v + 1.0), 'deep': stop_plan(v), 'stopplan': flat_plan(0.0),
                'stop': flat_plan(0.0)}[kind]
        stop = kind == 'stop'
        on_new = new.update(v, plan, stop, 0.0, a_model, 0.0, pred)
        on_old = old.update(v, plan, stop, 0.0, a_model, 0.0, pred)
        a_new, a_old = new.onset(a_model, a_start), old.onset(a_model, a_start)
        if on_old:
          self.assertTrue(on_new, case)
          self.assertLessEqual(a_new, a_old + 1e-9, case)

  def test_the_switch_off_is_the_gate_as_it_was(self):
    # with the switch off, pred_lat changes nothing, frame for frame
    rng = np.random.default_rng(3)
    a, b = StockAccModelGate(curve_drop=False), StockAccModelGate(curve_drop=False)
    for _ in range(2000):
      v = float(rng.uniform(0, 30))
      plan = [stop_plan(v), flat_plan(v), cd_plan(v, 3.0), flat_plan(0.0)][int(rng.integers(4))]
      stop, a_model, curve = bool(rng.random() < 0.02), float(rng.uniform(-2, 0.5)), float(rng.choice([0.0, -0.1]))
      self.assertEqual(a.update(v, plan, stop, curve, a_model, 0.0, float(rng.uniform(0, 4))), b.update(v, plan, stop, curve, a_model, 0.0))
      self.assertEqual(a.onset(a_model, 1.0), b.onset(a_model, 1.0))
      self.assertEqual(a.trigger, b.trigger)

  def test_the_edge_log_names_it_with_pred_lat(self):
    gate = StockAccModelGate()
    with mock.patch.object(G.cloudlog, 'info') as info:
      cd_run(gate, 10, 20.0, 2.0, 2.345)
    msg = info.call_args[0][0]
    self.assertEqual(msg['trigger'], 'curve drop')
    self.assertEqual(msg['pred_lat'], 2.35)
    self.assertIn('curve_offset', msg)
    self.assertIn('plan_min', msg)

  def test_pred_lat_is_curve_speeds_value(self):
    # CurveSpeed slows for a curve exactly when its per-point value reaches MAX_LAT_ACCEL: pred_lat_accel is the largest of those values
    from openpilot.cereal import messaging
    from openpilot.selfdrive.controls.lib import curve_speed as CS
    self.assertEqual(G.LOOKAHEAD_S, CS.LOOKAHEAD_TIME)
    rng = np.random.default_rng(11)
    for _ in range(50):
      md = messaging.new_message('modelV2').modelV2
      md.position.t = T.tolist()
      md.velocity.x = rng.uniform(0, 30, len(T)).tolist()
      md.orientationRate.z = rng.normal(0, 0.1, len(T)).tolist()
      roll = float(rng.normal(0, 0.03))
      pred = G.pred_lat_accel(md, roll)
      self.assertGreater(pred, 0.0)
      for limit, slows in ((pred - 1e-6, True), (pred + 1e-6, False)):
        with mock.patch.object(CS, 'MAX_LAT_ACCEL', limit):
          self.assertEqual(CS.CurveSpeed(0.05).update(md, roll) < 0.0, slows)
    md = messaging.new_message('modelV2').modelV2
    self.assertEqual(G.pred_lat_accel(md, 0.1), 0.0)  # no points
    md.position.t, md.velocity.x, md.orientationRate.z = [0.0, 7.0], [20.0, 20.0], [0.05, 0.5]
    self.assertAlmostEqual(G.pred_lat_accel(md, 0.0), 1.0, places=5)  # the point at 7 s is past the look-ahead


class TestCopyGo(unittest.TestCase):
  """the go latch: the car controller starts the car behind a car that moves off (watch_car), and the gate lets go of the model's stop"""

  def gate(self, **kw):
    """a gate that holds the model's stop at standstill, LongControl stopping and no start sent"""
    g = StockAccModelGate(**{"copy_go": True, **kw})
    self.assertTrue(all(self.frames(g, 20, a_sent=0.0)))
    return g

  def frames(self, g, n, a_sent=0.2, stopping=True, gas=False, lead=True, lead_d=8.0, v=0.0, plan=None, stop=True, a_model=-0.03, curve=0.0):
    out = []
    for _ in range(n):
      g.watch_car(stopping, a_sent, gas, lead, lead_d)
      out.append(g.update(v, plan or stop_plan(v), stop, curve, a_model, 0.0))
    return out

  def test_the_constants_are_the_car_sides(self):
    from opendbc.sunnypilot.car.hyundai.stock_acc import law
    self.assertEqual((G.GO_SENT_A, G.GO_MAX_D), (law.RESTART_A, law.GO_MAX_D))

  def test_it_lets_go_at_once(self):
    g = self.gate()
    self.assertFalse(any(self.frames(g, 10)))
    self.assertFalse(any(self.frames(g, 90, a_sent=0.6, stopping=False, v=0.8)))  # shouldStop and the stop plan do not count
    self.assertTrue(all(self.frames(self.gate(copy_go=False), 50)))  # the switch off

  def test_the_latch_ends(self):
    kw = {'a_sent': 0.6, 'stopping': False, 'v': 0.8, 'a_model': -0.1}
    n = round(G.GO_LATCH_S / G.DT)
    g = self.gate()
    out = self.frames(g, 1) + self.frames(g, n + 1, **kw)
    self.assertEqual(out.index(True), n)  # after GO_LATCH_S the model's shouldStop counts at once
    for name, end in (("speed", {'v': 2.1}), ("gas", {'gas': True}), ("lead", {'lead': False})):
      g = self.gate()
      self.frames(g, 1)
      self.assertFalse(any(self.frames(g, 5, **kw)))
      out = self.frames(g, 20, **{**kw, **end})
      self.assertEqual(out.index(True), round(G.GO_LEAD_LOST_S / G.DT) - 1 if name == "lead" else 0, name)
    g = self.gate()
    self.frames(g, 1)
    self.assertFalse(any(self.frames(g, 9, **{**kw, "lead": False}) + self.frames(g, 1, **kw) + self.frames(g, 9, **{**kw, "lead": False})))  # a short gap
    g.reset()
    self.assertTrue(self.frames(g, 1, **kw)[0])

  def test_a_clear_brake_of_the_model_stops_the_car_and_keeps_it(self):
    g = self.gate()
    self.frames(g, 1)
    kw = {'a_sent': 0.6, 'stopping': False, 'v': 1.0, 'stop': False}
    self.assertFalse(any(self.frames(g, 20, a_model=-0.29, **kw)))
    self.assertEqual(self.frames(g, 6, a_model=-0.6, **kw), [True] * 6)  # at once
    self.assertEqual((g.trigger, g._go_left), ("stop", 0))
    # the request gets lighter near the halt: the stop is held by the normal rules
    self.assertTrue(all(self.frames(g, 100, a_model=-0.1, a_sent=-0.1, stopping=False, v=0.4)))
    self.assertTrue(all(self.frames(g, 100, a_model=-0.03, a_sent=0.0, v=0.0)))
    # shouldStop with a clear brake: at once
    g = self.gate()
    self.frames(g, 1)
    self.assertFalse(self.frames(g, 1, a_model=-0.29, v=0.2)[0])
    self.assertTrue(self.frames(g, 1, a_model=-0.3, v=0.2)[0])

  def test_the_stop_is_handed_back(self):
    """a stop plan that only had to keep the gate open before the start does not have to open it again by the opening rules"""
    n, lost = round(G.GO_LATCH_S / G.DT), round(G.GO_LEAD_LOST_S / G.DT)
    for name, k, kw in (("clear brake between shouldStop and STOP_OPEN_V", 20, {'a_model': -0.3}), ("lead gone", 20 + lost - 1, {'lead': False}),
                        ("time", n - 1, {})):
      for v in (0.35, 0.45, 0.55, 1.4):
        g = self.gate()
        self.frames(g, 1)
        run = {'a_sent': 0.6, 'stopping': False, 'v': v, 'stop': False}
        out = self.frames(g, 20, **run) + self.frames(g, n - 20, **{**run, **kw})
        self.assertEqual(out.index(True), k, name)
        self.assertTrue(all(out[k:]), name)
        self.assertEqual((g.trigger, g._go_left), ("stop", 0), name)
        self.assertEqual(g.onset(-0.6, 0.5), -0.6)  # as for every opening by a stop
        self.assertTrue(all(self.frames(g, 100, **run)))  # the normal rules hold it with a light request
        self.assertFalse(all(self.frames(g, 100, **{**run, 'a_model': 0.2})))  # ... and let go when the model goes

  def test_no_hand_back(self):
    n, lost = round(G.GO_LATCH_S / G.DT), round(G.GO_LEAD_LOST_S / G.DT)
    run = {'a_sent': 0.6, 'stopping': False, 'v': 0.5, 'stop': False}
    fast = {'v': 2.05, 'plan': [2.05] * 10 + [0.4] * 23}  # a stop plan, not a deep one
    for name, kw in (("speed", fast), ("gas", {'gas': True}),
                     ("no stop plan", {'plan': flat_plan(0.6), 'a_model': -0.6}), ("no stop plan, lead gone", {'plan': flat_plan(0.6), 'lead': False}),
                     ("the model goes, lead gone", {'a_model': 0.11, 'lead': False}), ("above -0.3", {'a_model': -0.29}), ("lead short gone", {})):
      g = self.gate()
      self.frames(g, 1)
      out = self.frames(g, lost - 1, **{**run, 'lead': name != "lead short gone"}) + self.frames(g, lost + 5, **{**run, **kw})
      self.assertFalse(any(out), name)
    g = self.gate()
    self.frames(g, 1)
    self.assertEqual(self.frames(g, 9, **{**run, **fast, 'a_model': -0.3}).index(True), g.open_n - 1)  # above GO_END_V a clear brake opens it as always
    self.assertEqual(g.trigger, "plan stop")
    g = StockAccModelGate(copy_go=True)  # without a latch the opening rules are as they were
    self.assertFalse(any(self.frames(g, 2 * n, a_sent=0.0, stopping=False, stop=False, v=0.5, a_model=-0.6)))

  def test_no_new_latch_from_the_same_start(self):
    g = self.gate()
    self.frames(g, 1)
    self.assertTrue(self.frames(g, 1, a_model=-0.3)[0])  # LongControl did not leave its stopping state yet and the sent request is still a start
    self.assertTrue(all(self.frames(g, 50, a_model=-0.03)))
    self.assertEqual(self.frames(g, 1, a_sent=0.0) + self.frames(g, 1), [True, False])  # held again, then the next start

  def test_a_gate_that_a_curve_holds_open_stays_as_it_is(self):
    g = StockAccModelGate(copy_go=True)
    self.frames(g, 20, a_sent=0.0, curve=-0.2)
    self.frames(g, 5, curve=-0.2)
    was = (g.trigger, g._on_frames)
    self.assertTrue(all(self.frames(g, 5, curve=-0.2, a_model=-0.3)))
    self.assertEqual((g.trigger, g._on_frames, g._go_left), (was[0], was[1] + 5, 0))

  def test_no_latch(self):
    sent = float(np.float32(0.05))  # carOutput has 32-bit floats: this is a little above 0.05
    for name, kw in (("model brakes", {"a_model": -0.3}), ("gas", {"gas": True}), ("no lead", {"lead": False}), ("far lead", {"lead_d": 20.0}),
                     ("lead without a distance", {"lead_d": math.nan}), ("not stopping", {"stopping": False}), ("not above", {"a_sent": sent}),
                     ("not known", {"a_sent": math.nan})):
      self.assertTrue(all(self.frames(self.gate(), 50, **kw)), name)
    g = StockAccModelGate(copy_go=True)  # the request of a start still falls when LongControl begins to stop: no start of the car side
    self.assertTrue(all(self.frames(g, 50, a_sent=0.3)))
    self.assertEqual(self.frames(g, 1, a_sent=0.0) + self.frames(g, 1, a_sent=0.3), [True, False])

  def test_deep_and_curve_do_not_know_the_latch(self):
    for kw, trigger in (({'plan': stop_plan(1.9)[:10] + [-0.5] * 23, 'v': 1.9}, "deep"), ({'plan': flat_plan(1.5), 'v': 1.5, 'curve': -0.2}, "curve")):
      g = self.gate()
      self.frames(g, 1)
      out = self.frames(g, 10, a_sent=0.6, stopping=False, stop=False, a_model=-0.1, **kw)
      self.assertEqual((out.index(True), g.trigger), (g.open_n - 1, trigger))
    g = StockAccModelGate(copy_go=True)  # a curve keeps the gate open: the go does not close it
    self.frames(g, 20, a_sent=0.0, curve=-0.2)
    self.assertTrue(all(self.frames(g, 20, curve=-0.2)))

  def test_without_a_start_nothing_changes(self):
    rng = np.random.default_rng(3)
    a, b = StockAccModelGate(copy_go=True), StockAccModelGate()
    for _ in range(5000):
      v, stop, a_model = float(rng.choice((0.0, 0.4, 0.8, 3.0))), bool(rng.random() < 0.3), float(rng.uniform(-0.8, 0.3))
      plan = stop_plan(v) if rng.random() < 0.6 else flat_plan(v)
      a.watch_car(bool(rng.random() < 0.5), float(rng.uniform(-1.0, 0.05)), False, True, 6.0)
      self.assertEqual(a.update(v, plan, stop, 0.0, a_model, 0.0), b.update(v, plan, stop, 0.0, a_model, 0.0))


class TestPlanDrop(unittest.TestCase):
  """the plan drop mode (live tune key plan_drop): the trigger, its times, both hand-overs, and never less braking than the gate without it"""
  V = 20.0

  @staticmethod
  def frames(gate, n, drop, a_model=-0.6, a_start=0.5, v=V, sent=math.nan, stop=False, curve=0.0, pred=0.0, ahead=None):
    """n frames -> [(open, trigger, the model's candidate)]. ahead: what is more than 3 s ahead (None: as pred)"""
    out = []
    for _ in range(n):
      gate.watch_sent(sent)
      on = gate.update(v, cd_plan(v, drop), stop, curve, a_model, 0.0, pred, pred if ahead is None else ahead)
      out.append((on, gate.trigger if on else '', gate.onset(a_model, a_start)))
    return out

  def gate(self, n=100, **kw):
    """a gate that the plan drop holds open since n frames"""
    g = StockAccModelGate(plan_drop=True)
    self.frames(g, g.open_n + n, 3.0, **kw)
    self.assertEqual((g.on, g.trigger, g.base_on), (True, 'plan drop', False))
    return g

  def test_it_opens_above_5_mph_after_open_s(self):
    g = StockAccModelGate(plan_drop=True)
    self.assertFalse(any(o[0] for o in self.frames(g, 200, 2.2)))
    self.assertEqual([o[1] for o in self.frames(g, 5, 2.27)], [''] * 4 + ['plan drop'])
    self.assertFalse(any(o[0] for o in self.frames(StockAccModelGate(), 200, 3.0)))  # the switch off
    g = StockAccModelGate(plan_drop=True)
    for k in range(100):  # one frame without the drop restarts the count
      self.assertFalse(self.frames(g, 1, 3.0 if k % 5 else 0.0)[0][0])

  def test_the_speed_floor(self):
    floor = G.PLAN_DROP_ABS / G.OPEN_FRAC
    self.assertAlmostEqual(floor, 6.386, places=3)
    for v, drop, name in ((floor - 0.1, 2.199, ''), (floor - 0.1, 2.201, 'deep'), (6.0, 3.0, 'deep'),
                          (floor + 0.01, 2.234, ''), (floor + 0.01, 2.237, 'plan drop')):
      self.assertEqual(self.frames(StockAccModelGate(plan_drop=True), 20, drop, v=v)[-1][1], name, (v, drop))
    g = self.gate()  # below the floor the plan drop's keep condition does not count (1.45 is below deep's keep margin of 1.5)
    self.frames(g, g.hold_n + 1, 1.45, v=6.0)
    self.assertEqual(g._release, 1)

  def test_keep_and_hold(self):
    g = self.gate()
    self.assertTrue(all(o[0] and not g._release for o in self.frames(g, 200, 1.36)))  # 60 % of 5 mph = 1.341
    self.frames(g, g.hold_n, 1.32)
    self.assertEqual(g._release, 0)
    self.frames(g, 1, 1.32)
    self.assertEqual(g._release, 1)

  def test_the_least_time_open(self):
    g = StockAccModelGate(plan_drop=True)
    self.frames(g, g.open_n, 3.0)
    self.frames(g, 59, 0.0)
    self.assertEqual((g.on, g._release), (True, 0))
    self.frames(g, 1, 0.0)
    self.assertEqual(g._release, 1)  # 3.0 s after the opening

  def test_the_lockout_is_for_the_plan_drop_alone(self):
    def left():  # the release has just begun
      g = self.gate()
      while not g._release:
        self.frames(g, 1, 0.0)
      return g
    g = left()
    out = [o[1] for o in self.frames(g, 80, 3.0)]
    self.assertEqual(out.index(''), 22)  # the release from -0.6 to 0.5 at 1.0 m/s^3: about 1.1 s, then closed although the drop is there
    self.assertEqual(out.index('plan drop', 22), 59 + g.open_n - 1)  # 3.0 s after the start of the release it counts again
    for kw, name, n in (({'drop': 8.0}, 'deep', 5), ({'drop': 20.0, 'a_model': -0.8}, 'deep', 5), ({'drop': 0.0, 'stop': True}, 'stop', 1)):
      for wait in (5, 40):  # in the release, and closed
        g = left()
        self.frames(g, wait, 0.0)
        self.assertEqual([o[1] for o in self.frames(g, n, **kw)][-2:], (['plan drop' if wait == 5 else ''] * (n - 1) + [name])[-2:], (name, wait))
    g = StockAccModelGate(plan_drop=True)  # after any other close too
    self.frames(g, 5, 8.0)
    while g.on:
      self.frames(g, 1, 0.0)
    self.assertEqual([o[1] for o in self.frames(g, 80, 3.0)].index('plan drop'), 59 + g.open_n - 1)

  def test_the_fall_to_the_models_request(self):
    # (model, planner's own, sent) -> (start, rate)
    for a_model, a_start, sent, start, rate in ((-0.6, 0.5, math.nan, 0.5, 1.0), (-0.6, 0.5, 0.1, 0.1, 0.7), (-0.1, 0.5, 0.0, 0.0, 0.3),
                                                (-0.6, 2.0, math.nan, 1.5, 1.0), (-0.6, 2.0, 1.8, 1.5, 1.0), (-0.6, 0.5, 0.9, 0.5, 1.0),
                                                (-0.6, 0.5, -1.0, -0.6, 0.3), (0.8, 0.5, 0.2, 0.8, 0.3)):
      g = StockAccModelGate(plan_drop=True)
      out = [o[2] for o in self.frames(g, 80, 3.0, a_model, a_start, sent=sent)][g.open_n - 1:]
      want = np.maximum(start - rate * 0.05 * np.arange(len(out)), a_model)
      np.testing.assert_allclose(out, want, atol=1e-9, err_msg=str((a_model, a_start, sent)))
      self.assertEqual(self.frames(g, 1, 3.0, -2.0, a_start)[0][2], -2.0)  # it has met the model's request: followed directly

  def test_the_release(self):
    for a_model, a_start, rate in ((-0.6, 0.2, 0.8), (-0.6, 1.5, 1.0), (0.1, 0.2, 0.3)):
      g = self.gate(a_model=a_model)
      while not g._release:
        out = self.frames(g, 1, 0.0, a_model, a_start)
      out += self.frames(g, 80, 0.0, -3.0, a_start)  # (the model's request does not count in the release)
      n = [o[0] for o in out].index(False)
      ramp = np.array([o[2] for o in out[:n]])
      np.testing.assert_allclose(ramp, np.minimum(a_model + rate * 0.05 * np.arange(1, n + 1), a_start), atol=1e-9)
      self.assertEqual(ramp[-1], a_start)
      self.assertFalse(any(o[0] for o in out[n:]))
    g = self.gate()  # a request of the planner that runs away: over after 3 s
    while not g._release:
      self.frames(g, 1, 0.0)
    self.assertEqual([o[0] for o in self.frames(g, 80, 0.0, a_start=9.0)].index(False), 59)
    g = self.gate(a_model=0.9)  # the model asks for more than the planner: nothing to hand over
    while not g._release:
      out = self.frames(g, 1, 0.0, 0.9, 0.5)
    self.assertEqual(out[0][2], 0.5)
    self.assertFalse(self.frames(g, 1, 0.0, 0.9, 0.5)[0][0])

  def test_a_deep_plan_or_a_stop_takes_over_in_the_fade(self):
    for kw, name, n in (({'drop': 8.0}, 'deep', 5), ({'drop': 3.0, 'stop': True}, 'stop', 1)):
      g = StockAccModelGate(plan_drop=True)
      last = self.frames(g, g.open_n + 1, 3.0, -2.0, 1.2)[-1][2]
      out = self.frames(g, n + 3, a_model=-2.0, a_start=1.2, **kw)
      self.assertEqual([o[1] for o in out], ['plan drop'] * (n - 1) + [name] * 4)
      req = [last] + [o[2] for o in out]
      if name == 'stop':
        self.assertEqual(req[1:], [-2.0] * 4)
      else:
        rate = G.ONSET_JERK + G.ONSET_JERK_DEEP * 1.7
        np.testing.assert_allclose(-np.diff(req) / 0.05, [1.0] * (n - 1) + [rate] * 4)

  def test_a_deep_plan_takes_over_in_the_release(self):
    g = self.gate()
    while not g._release:
      self.frames(g, 1, 0.0)
    out = self.frames(g, 30, 8.0)
    self.assertEqual([o[1] for o in out], ['plan drop'] * 4 + ['deep'] * 26)
    self.assertGreater(out[3][2], out[2][2])
    self.assertLess(out[4][2], out[3][2])  # it turns down again from where it is
    self.assertEqual(out[-1][2], -0.6)

  def test_the_curve_triggers_are_off(self):
    for curve_drop in (True, False):
      g = StockAccModelGate(plan_drop=True, curve_drop=curve_drop)
      self.assertFalse(any(o[0] for o in self.frames(g, 200, 2.0, curve=-0.5, pred=3.0)))
      self.frames(g, 100, 3.0)
      while g.on:
        out = self.frames(g, 1, 0.0, curve=-0.5, pred=3.0)
      self.assertFalse(out[0][0])

  def test_reset(self):
    g = self.gate()
    while not g._release:
      self.frames(g, 1, 0.0)
    with mock.patch.object(G.cloudlog, 'info') as log:
      g.reset()
    self.assertEqual([c.args[0]['on'] for c in log.call_args_list], [False])
    self.assertEqual((g.on, g.base_on, g._release, g._lock), (False, False, 0, 0))
    self.assertEqual([o[1] for o in self.frames(g, 5, 3.0)], [''] * 4 + ['plan drop'])
    self.frames(g, 5, 8.0)
    g.reset()
    self.assertFalse(g.on or g.base_on or self.frames(g, 1, 0.0)[0][0])

  def test_short(self):
    g = StockAccModelGate()  # the switch off
    self.frames(g, 100, 8.0)
    self.assertEqual((g.on, g.short), (True, 0.0))
    g = StockAccModelGate(plan_drop=True)
    self.frames(g, 100, 8.0)  # a deep plan at once: the base alone
    self.assertEqual((g.trigger, g.short), ('deep', 0.0))
    for name, drop, stop in (('plan drop', 2.25, False), ('stop', 2.25, True), ('deep', 5.0, False)):
      g, v, a = StockAccModelGate(plan_drop=True), 8.5, 0.0  # a car that follows the request at once, from 8.5 m/s
      while v > 6.6:
        on, _, a = self.frames(g, 1, 2.3, -0.4, 0.0, v=v, sent=a)[0]
        a *= on
        v += 0.05 * a
        self.assertAlmostEqual(v + g.short, 8.5, delta=0.03)  # the speed without the opening
      self.assertEqual(g.trigger, 'plan drop')
      was = g.short
      self.frames(g, 6, drop, -0.4, 0.0, v=v, stop=stop)
      self.assertEqual(g.trigger, name)
      self.assertAlmostEqual(g.short, was, delta=0.15)
      if name == 'plan drop':
        was = g.short
        self.frames(g, 20, 2.25, 0.5, 1.0, v=v, sent=0.5)  # the car speeds up: 0.5 m/s^2 for 1 s (v is fixed here: 0.5 * v / (v + short))
        self.assertAlmostEqual(g.short, was - 0.39, delta=0.03)
        g.reset()
        self.assertEqual(g.short, 0.0)
        continue
      while g.on:
        self.frames(g, 1, 0.0, -0.4, 0.0, v=v)
      left = g.short
      self.frames(g, 98, 0.0, 0.0, 0.0, v=v)
      self.assertEqual(g.short, left)  # it outlives the gate ...
      self.assertGreater(left, was - 0.15)
      self.frames(g, 3, 0.0, 0.0, 0.0, v=v)
      self.assertEqual(g.short, 0.0)  # ... for 5 s
    g = StockAccModelGate(plan_drop=True)
    self.frames(g, 100, 2.7, -0.4, 0.0, v=8.0)
    self.assertGreater(g.short, 1.0)
    self.frames(g, 1, 0.0, -0.4, 0.0, v=0.9)
    self.assertEqual(g.short, 0.0)
    g = StockAccModelGate(plan_drop=True)  # the planner itself asks for the same braking: nothing is taken
    self.frames(g, 100, 3.0, -0.4, -0.5)
    self.assertEqual((g.trigger, g.short), ('plan drop', 0.0))

  def test_the_log(self):
    g = StockAccModelGate(plan_drop=True)
    with mock.patch.object(G.cloudlog, 'info') as log:
      self.frames(g, 80, 3.0)
      self.frames(g, 80, 0.0)
      self.frames(g, 60, 0.0)
      self.frames(g, 10, 3.0)
      self.frames(g, 10, 8.0)
      self.frames(g, 80, 0.0)
    ev = [(c.args[0]['event'].removeprefix('stock-like cruise model gate'), c.args[0].get('on'), c.args[0].get('trigger')) for c in log.call_args_list]
    self.assertEqual(ev, [('', True, 'plan drop'), (' release', None, None), ('', False, ''), ('', True, 'plan drop'), ('', True, 'deep'), ('', False, '')])

  def test_never_less_braking_than_the_gate_without_it(self):
    seen = self.random_drives()
    for name in (('plan drop', False, False), ('plan drop', False, True), ('deep', True, False), ('stop', True, False), ('plan stop', True, False)):
      self.assertGreater(seen.get(name, 0), 200, name)

  def test_nor_with_the_curve_offset(self):
    seen = self.random_drives(True)
    for name in (('curve offset', False, False), ('plan drop', False, False), ('deep', True, False), ('stop', True, False)):
      self.assertGreater(seen.get(name, 0), 200, name)
    self.assertGreater(seen.get(('curve offset', False, True), 0), 20)

  def random_drives(self, curve=False):
    # random drives: the frame's request (the lower one of the planner's own and the open gate's) is never above that of the gate without the mode, and
    # wherever that gate is open this one is too, with the same name
    rng = np.random.default_rng(12)
    seen, lower = {}, 0
    for _ in range(300):
      pred = far = 0.0
      a, b = StockAccModelGate(plan_drop=True, copy_go=True, plan_drop_curve=curve), StockAccModelGate(curve_drop=False, copy_go=True)
      v, drop, a_model, a_start, stop = float(rng.uniform(0.0, 35.0)), 0.0, 0.0, 0.5, False
      for _ in range(400):
        if rng.random() < 0.04:
          drop = float(rng.choice((0.0, 1.0, 1.4, 1.8, 2.3, 3.0, 0.2 * v, 0.36 * v, 0.5 * v, v)))
        if rng.random() < 0.04:
          a_model = float(rng.uniform(-3.0, 1.0))
        if rng.random() < 0.04:
          a_start = float(rng.uniform(-0.5, 2.0))
        stop = bool(rng.random() < (0.9 if stop else 0.004))
        v = max(0.0, v + 0.05 * float(rng.uniform(-3.0, 3.0)))
        if curve and rng.random() < 0.02:
          pred, far = float(rng.choice((0.0, 0.0, 0.0, 1.7, 1.9, 2.1, 3.0, math.nan))), float(rng.choice((0.0, 0.7, 1.0, 1.0)))
        if rng.random() < 0.002:
          a.reset()
          b.reset()
        car = (bool(v < 0.3), float(rng.uniform(-1.0, 0.3)), bool(rng.random() < 0.01), bool(rng.random() < 0.8), 8.0)
        m, model = a_model + float(rng.normal(0.0, 0.05)), cd_plan(v, min(drop, v))
        a.watch_sent(car[1])
        req = []
        for g in (a, b):
          g.watch_car(*car)
          on = g.update(v, model, stop, 0.0, m, 0.0, pred, far * pred)
          x = g.onset(m, a_start)
          req.append(min(a_start, x) if on else a_start)
        self.assertLessEqual(req[0], req[1] + 1e-9)
        self.assertEqual(a.base_on, b.on)
        if b.on:
          self.assertEqual((a.on, a.trigger), (True, b.trigger))
        name = (a.on and a.trigger, b.on, a._release > 0)
        seen[name] = seen.get(name, 0) + 1
        lower += req[0] < req[1] - 0.05
    self.assertGreater(lower, 5000)
    return seen

  # ---- the small curve slowdown (plan_drop_curve)
  def curve_gate(self, **kw):
    return StockAccModelGate(plan_drop=True, plan_drop_curve=True, **kw)

  def test_the_curve_offset(self):
    c = G.PlanDropCurve()
    was = 0.0
    for pred, want in ((1.9, 0.0), (2.0, 0.0), (2.1, -0.25), (2.2, -0.5), (3.0, -0.5), (2.05, -0.125), (1.9, 0.0)):  # in proportion, at 0.5 m/s^3 both ways
      n = np.arange(1, 26)
      np.testing.assert_allclose([c.update(True, 20.0, pred, 1.8) for _ in n], was + np.sign(want - was) * np.minimum(0.025 * n, abs(want - was)), atol=1e-9)
      was = want
    # below the speed floor, no prediction, the view beyond 3 s is clear: out at the same rate
    for above, pred, ahead in ((False, 3.0, 3.0), (True, math.nan, math.nan), (True, 3.0, math.nan), (True, 3.0, 1.79)):
      for _ in range(30):
        c.update(True, 20.0, 2.5, 2.5)
      np.testing.assert_allclose([c.update(above, 20.0, pred, ahead) for _ in range(20)], -0.5 + 0.025 * np.arange(1, 21), atol=1e-9)
      self.assertFalse(c.continues)
      c.reset()
    c.update(True, 20.0, 2.5, 2.5)
    c.reset()
    self.assertEqual((c.offset, c.target, c.active, c.continues), (0.0, 0.0, False, False))
    self.assertEqual(c.update(True, 20.0, 2.5, 1.7), 0.0)  # (a bend that is less than 3 s ahead does not begin it)

  def test_the_bend_is_judged_at_the_speed_of_the_opening(self):
    c = G.PlanDropCurve()
    c.update(True, 20.0, 1.95, 1.95)
    self.assertEqual((c.active, c.v_ref, c.continues), (False, 20.0, True))  # no offset yet
    c.update(True, 19.0, 2.1, 1.9)
    self.assertEqual((c.active, c.v_ref), (True, 19.0))
    for v, ahead, want in ((18.0, 2.0, True), (15.0, 1.9 * (15 / 19) ** 2, True), (15.0, 1.13, True), (22.0, 1.85, True),
                           (15.0, 1.12, False)):  # 1.8 * (15 / 19)^2 = 1.122
      c.update(True, v, 1.5, ahead)
      self.assertEqual((c.active, c.continues, c.v_ref), (True, want, 19.0), (v, ahead))
    for _ in range(c.hold_n - 1):  # a gap of up to HOLD_S does not end it
      c.update(True, 15.0, 1.5, 0.5)
    c.update(True, 15.0, 1.5, 1.3)
    self.assertEqual((c.active, c.continues, c.v_ref), (True, True, 19.0))
    for _ in range(c.hold_n + 1):
      c.update(True, 15.0, 1.5, 0.5)
    c.update(True, 15.0, 1.5, 1.5)
    self.assertEqual((c.active, c.continues, c.v_ref), (False, False, 15.0))
    c.update(True, 15.0, 2.5, 2.5)
    self.assertEqual((c.active, c.v_ref), (True, 15.0))  # the next bend
    for ahead, want in ((1.0, True), (0.8, False)):  # at half the speed: the factor is 2, not 4
      c.reset()
      c.update(True, 20.0, 2.5, 2.5)
      c.update(True, 10.0, 1.0, ahead)
      self.assertEqual((c.active, c.v_ref, c.continues), (True, 20.0, want))
    g = self.curve_gate()  # the gate: a car that gets slower in a long bend, and the same bend at a speed where the slowdown did not begin
    self.frames(g, 100, 0.0, a_model=0.0, v=20.0, pred=2.5)
    self.assertTrue(all(o[1] == 'curve offset' for o in self.frames(g, 200, 0.0, a_model=0.0, v=15.0, pred=1.4)))
    self.assertEqual((g._release, g._log_v_ref(15.0)), (0, 20.0))
    with mock.patch.object(G.cloudlog, 'info') as log:
      self.frames(g, 40, 0.0, a_model=0.0, v=15.0, pred=1.4, ahead=0.5)
      self.frames(g, 10, 8.0, a_model=0.0, v=15.0, pred=2.5)
    self.assertGreater(g._release + g.base_on, 0)
    self.assertEqual(log.call_args_list[0].args[0]['v_ref'], None)  # the bend is over

  def test_the_prediction_that_counts(self):
    def pred(t0, t1, from_s=G.PLAN_DROP_CURVE_FROM_S, roll=0.0):
      m = SimpleNamespace(position=SimpleNamespace(t=T.tolist()), velocity=SimpleNamespace(x=[20.0] * len(T)),
                          orientationRate=SimpleNamespace(z=[-0.12 if t0 <= t <= t1 else 0.0 for t in T]))
      return G.pred_lat_accel(m, roll, from_s)
    self.assertAlmostEqual(pred(0.0, 2.9), 0.0)  # the rest of the bend is less than 3 s ahead
    self.assertAlmostEqual(pred(2.0, 5.0), 2.4, places=5)
    self.assertAlmostEqual(pred(6.0, 10.0), 0.0)
    self.assertAlmostEqual(pred(0.0, 2.9, 0.0), 2.4, places=5)
    self.assertAlmostEqual(pred(2.0, 5.0, roll=0.05), 2.4 + 0.05 * 9.81, places=3)
    self.assertEqual(pred(0.0, 10.0, roll=math.nan), 0.0)

  def test_the_curve_offset_opens_it(self):
    for g in (StockAccModelGate(plan_drop=True), StockAccModelGate(plan_drop_curve=True, curve_drop=False)):  # each key alone
      self.assertFalse(any(o[0] for o in self.frames(g, 100, 0.0, pred=2.5)))
    g = self.curve_gate()
    self.assertFalse(any(o[0] for o in self.frames(g, 100, 0.0, pred=1.95, curve=-0.5)))  # (the planner's own curve offset has no part)
    self.assertFalse(any(o[0] for o in self.frames(g, 100, 0.0, pred=2.5, v=6.3)))  # the speed floor
    g = self.curve_gate()
    out = self.frames(g, 120, 0.0, a_model=0.1, a_start=0.5, sent=0.3, pred=2.4)
    n = [o[1] for o in out].index('curve offset')
    self.assertEqual(n, 2 + g.open_n - 1)  # the offset is below -0.05 in the third frame, then OPEN_S
    self.assertEqual(out[n][2], 0.3)  # from what the car gets
    step = -np.diff([o[2] for o in out[n:]]) / 0.05
    self.assertLessEqual(step.max(), 0.7 + 1e-9)  # 0.3 to -0.4 in 1 s
    self.assertGreaterEqual(step.min(), -1e-9)
    self.assertAlmostEqual(out[n + 20][2], -0.4)  # the model's request and the offset
    self.assertAlmostEqual(out[-1][2], -0.4)

  def test_the_curve_offset_keeps_it_and_the_release(self):
    g = self.curve_gate()
    self.frames(g, 9, 0.0, pred=2.5)
    self.assertEqual(g.trigger, 'curve offset')
    while not g._release:
      self.frames(g, 1, 0.0, a_model=0.0)
    self.assertEqual(g._on_frames, g.min_on_n)
    g = self.curve_gate()
    self.frames(g, 200, 0.0, a_model=0.0, pred=2.5)
    out = self.frames(g, 120, 0.0, a_model=0.0, a_start=0.5)
    rel = [o[0] for o in out].index(False)
    self.assertEqual(rel, 19 + g.hold_n + 20)  # the offset is out (-0.02) in 1 s, the hold, the release from 0 to 0.5
    for pred in (1.8, 1.95):  # the offset is out, the bend is not over: no release, for any opening
      for first in ({'pred': 2.5}, {'pred': 2.5, 'stop': True}):
        g = self.curve_gate()
        self.frames(g, 100, 0.0, a_model=0.0, **first)
        self.assertTrue(all(o[0] for o in self.frames(g, 400, 0.0, a_model=0.0, pred=pred)))
        self.assertEqual((g._release, g._offset, g._req), (0, 0.0, 0.0))
    self.assertFalse(any(o[0] for o in self.frames(self.curve_gate(), 400, 0.0, pred=1.95)))  # ... but it does not open it
    rng = np.random.default_rng(4)
    for _ in range(40):  # a release never begins with an offset, whatever the prediction, the plan and the speed do
      g, pred, drop, v = self.curve_gate(), 0.0, 0.0, 10.0
      for _ in range(600):
        pred = float(rng.choice((0.0, 1.7, 1.9, 2.03, 2.5))) if rng.random() < 0.03 else pred
        drop = float(rng.choice((0.0, 0.0, 1.5, 2.5))) if rng.random() < 0.03 else drop
        v = float(np.clip(v + rng.normal(0.0, 0.1), 5.5, 12.0))
        self.frames(g, 1, drop, a_model=-0.2, v=v, pred=pred)
        if g._release:
          self.assertEqual(g._offset, 0.0)
          break
    self.assertGreaterEqual(np.diff([o[2] for o in out[:rel]]).min(), -1e-9)
    self.assertLessEqual(np.diff([o[2] for o in out[:rel]]).max(), 0.05 + 1e-9)
    g = self.curve_gate()  # the lockout is for both triggers
    self.frames(g, 200, 0.0, pred=2.5)
    while g.on:
      self.frames(g, 1, 0.0, a_start=-0.6)
    self.assertFalse(any(o[0] for o in self.frames(g, 30, 0.0, pred=2.5)))
    self.assertEqual([o[:2] for o in self.frames(g, 10, 3.0, pred=2.5)], [(False, '')] * 4 + [(True, 'plan drop')] * 6)  # (the gate without the curve)
    self.assertFalse(g.on)  # the layer
    self.frames(g, 15, 0.0, pred=2.5)
    self.assertFalse(g.on)
    self.assertEqual(self.frames(g, 12, 0.0, pred=2.5)[-1][:2], (True, 'curve offset'))

  def test_the_base_takes_over_from_the_curve_offset(self):
    for kw, name, n in (({'drop': 8.0}, 'deep', 5), ({'drop': 0.0, 'stop': True}, 'stop', 1)):
      g = self.curve_gate()
      self.frames(g, 12, 0.0, a_model=-1.0, a_start=1.0, pred=2.5)
      self.assertEqual((g.trigger, g._fading), ('curve offset', True))
      out = self.frames(g, 60, a_model=-1.0, a_start=1.0, pred=2.5, **kw)
      self.assertEqual([o[1] for o in out[:n]], ['curve offset'] * (n - 1) + [name])
      if name == 'stop':
        self.assertLessEqual(out[0][2], -1.0)  # at once the model's request, and the offset comes on top
      self.assertAlmostEqual(out[-1][2], -1.5)

  def test_the_curve_offset_counts_in_short(self):
    g = self.curve_gate()
    self.frames(g, 100, 0.0, a_model=0.0, a_start=0.0, v=10.0, pred=2.5)
    self.assertGreater(g.short, 1.2)
    g = self.curve_gate()  # also on top of the base's request
    self.frames(g, 100, 8.0, a_model=-0.5, a_start=0.0, pred=2.5)
    self.assertEqual((g.trigger, g.base_on), ('deep', True))
    self.assertGreater(g.short, 1.2)

  def test_the_curve_offset_reset_and_log(self):
    g = self.curve_gate()
    with mock.patch.object(G.cloudlog, 'info') as log:
      self.frames(g, 20, 0.0, pred=2.5)
      g.reset()
    self.assertEqual([(c.args[0]['trigger'], c.args[0]['curve_offset'], c.args[0]['pred_ahead'], c.args[0]['pred_lat']) for c in log.call_args_list],
                     [('curve offset', -0.175, 2.5, 2.5), ('', None, None, None)])
    self.assertEqual((g._offset, g._curve.offset), (0.0, 0.0))

  def test_a_plan_drop_after_or_during_a_curve_slowdown(self):
    # the two cases of the review of 12-31. 1: the plan drops just after the release of a bend has begun; 2: the slow fade of a small offset, then a hard brake
    for first, then in (({'n': 200, 'drop': 0.5, 'a_model': 0.0, 'pred': 2.4}, {'n': 100, 'drop': 5.0, 'a_model': -1.0, 'sent': 0.2}),
                        ({'n': 10, 'drop': 0.5, 'a_model': 0.0, 'pred': 2.05, 'sent': 0.15},
                         {'n': 100, 'drop': 4.0, 'a_model': -2.0, 'pred': 2.05, 'sent': 0.15})):
      on, off = self.curve_gate(), StockAccModelGate(plan_drop=True)
      for g in (on, off):
        self.frames(g, **first)
      self.assertEqual((on.trigger, off.on), ('curve offset', False))
      if 'pred' not in then:
        while not on._release:
          self.frames(on, 1, 0.5, 0.0)
          self.frames(off, 1, 0.5, 0.0)
      a, b = (self.frames(g, **then) for g in (on, off))
      self.assertTrue(all(x[0] and x[2] <= (y[2] if y[0] else 0.5) + 1e-9 for x, y in zip(a, b, strict=True)))
      self.assertEqual(a[40][2], b[40][2])  # the model's own request or lower, 2 s later

  def test_never_later_or_weaker_than_with_the_curve_slowdown_off(self):
    rng = np.random.default_rng(31)
    lower = alone = short = 0
    with mock.patch.object(G.cloudlog, 'info'):
      for k in range(150):
        kw = {'copy_go': bool(k % 2), 'plan_drop': True}
        a, b = StockAccModelGate(plan_drop_curve=True, **kw), StockAccModelGate(**kw)
        v, drop, a_model, a_start, pred, far, stop, bad = float(rng.uniform(0.0, 32.0)), 0.0, 0.0, 0.5, 0.0, 1.0, False, 0.01 * (k % 3 == 0)
        for _ in range(400):
          if rng.random() < 0.04:
            drop = float(rng.choice((0.0, 0.5, 1.4, 2.3, 3.0, 5.0, 0.36 * v, v) if k % 5 < 2 else (0.0, 0.0, 2.4)))
          if rng.random() < 0.04:
            a_model = float(rng.uniform(-3.0, 1.0))
          if rng.random() < 0.04:
            a_start = float(rng.uniform(-0.5, 2.0))
          if rng.random() < (0.3 if k % 4 == 0 else 0.02):
            pred, far = float(rng.choice((0.0, 1.7, 1.9, 2.05, 2.1, 3.0))), float(rng.choice((0.0, 0.7, 1.0, 1.0)))
          stop = bool(rng.random() < (0.9 if stop else 0.003))
          v = max(0.0, v + 0.05 * float(rng.uniform(-3.0, 3.0)))
          if rng.random() < 0.002:
            a.reset()
            b.reset()
          sent = float(rng.uniform(-1.0, 0.3))
          x = [math.nan if rng.random() < bad else q for q in (v, a_model, a_start, pred, far * pred, sent)]
          plan = cd_plan(v, math.nan if rng.random() < bad else min(drop, v))
          car = (bool(v < 0.3), x[5], bool(rng.random() < 0.01), bool(rng.random() < 0.8), 8.0)
          out = []
          for g in (a, b):
            g.watch_car(*car)
            g.watch_sent(x[5])
            out.append((g.update(x[0], plan, stop, 0.0, x[1], 0.0, x[3], x[4]), g.onset(x[1], x[2])))
          (on, req), (on_off, req_off) = out
          self.assertEqual(a.base_on, b.base_on)
          self.assertEqual(on, a.on or b.on)
          if on_off:
            self.assertTrue(on)
            self.assertTrue(req <= req_off or math.isnan(req_off), (req, req_off))  # exactly, and no nan where there was none
          if not a.on and on:
            self.assertEqual((req, a.trigger), (req_off, b.trigger)) if req == req else None
            alone += 1
          lower += on and req < (req_off if on_off else a_start) - 0.05
          short += a.short > 0.0
    self.assertGreater(min(lower, short), 5000)
    self.assertGreater(alone, 80)

  def test_the_gate_without_the_curve_slowdown_in_the_log_and_in_short(self):
    g = self.curve_gate(copy_go=True)
    with mock.patch.object(G.cloudlog, 'info') as log:
      self.frames(g, 200, 0.0, a_model=0.0, pred=2.5)
      while not g._release:
        self.frames(g, 1, 0.0, a_model=0.0)
      self.frames(g, 20, 3.0)
      self.assertEqual((g.on, g.trigger, g._closed_n), (False, 'plan drop', 0))
      self.assertGreater(g.short, 0.0)
      while self.frames(g, 1, 0.0)[0][0]:
        pass
      self.assertEqual(g._closed_n, 1)
      self.frames(g, 20, 3.0, v=15.0)
      self.assertEqual(g._plain_alone, False)
      g.reset()
      self.frames(g, 5, 3.0)
      g.reset()
    lines = [c.args[0] for c in log.call_args_list]
    ev = [(x['event'].removeprefix('stock-like cruise model gate'), x.get('on'), x.get('trigger'), x.get('plain')) for x in lines]
    drop = ('', True, 'plan drop', None)
    self.assertEqual(ev, [('', True, 'curve offset', None), (' release', None, None, None), ('', False, '', None),
                          ('', True, 'plan drop', True), ('', False, '', None), drop, ('', False, '', None), drop, ('', False, '', None)])
    self.assertEqual((g.on, g._plain_alone, g._plain.on, g._plain._base.on), (False, False, False, False))


if __name__ == "__main__":
  unittest.main()
