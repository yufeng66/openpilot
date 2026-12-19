"""
The gate of controller 4 (stock_acc_model_gate.py): when the driving model's request counts.
A "preference" plan (the model would cruise slower than the car drives: the plan settles on a plateau a modest step below the car's
speed) must never open it; a stop, queue or slow-traffic plan (deep drop toward zero) must.
"""
import json
import math
import os
import unittest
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


if __name__ == "__main__":
  unittest.main()
