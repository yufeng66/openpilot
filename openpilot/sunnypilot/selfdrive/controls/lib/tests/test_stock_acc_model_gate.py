"""
The gate of controller 4 (stock_acc_model_gate.py): when the driving model's request counts.
A "preference" plan (the model would cruise slower than the car drives: the plan settles on a plateau a modest step below the car's
speed) must never open it; a stop, queue or slow-traffic plan (deep drop toward zero) must.
"""
import math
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


def run(gate, n, v, plan, stop=False, curve=0.0):
  out = []
  for _ in range(n):
    out.append(gate.update(v, plan, stop, curve))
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
      self.assertFalse(gate.update(20.0, plan, False, 0.0))
    gate = StockAccModelGate()
    run(gate, gate.open_n - 1, 20.0, stop_plan(20.0))
    self.assertFalse(gate.update(20.0, flat_plan(20.0), False, 0.0))  # the count starts over
    self.assertFalse(any(run(gate, gate.open_n - 1, 20.0, stop_plan(20.0))))
    self.assertTrue(gate.update(20.0, stop_plan(20.0), False, 0.0))

  def test_model_should_stop_opens_it_at_once_and_holds(self):
    gate = StockAccModelGate()
    self.assertTrue(gate.update(0.0, flat_plan(0.0), True, 0.0))
    self.assertEqual(gate.trigger, 'stop')
    self.assertTrue(all(run(gate, 200, 0.0, flat_plan(0.0), stop=True)))  # holds while the model says stop (a long red light)
    out = run(gate, gate.stop_hold_n + 5, 0.0, flat_plan(0.0), stop=False)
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
    self.assertTrue(gate.update(v, stop_plan(v), False, 0.0))  # a new deep frame restarts the hold
    self.assertTrue(all(run(gate, gate.hold_n, v, flat_plan(v))))

  def test_reset(self):
    gate = StockAccModelGate()
    run(gate, 10, 20.0, stop_plan(20.0))
    self.assertTrue(gate.on)
    gate.reset()
    self.assertFalse(gate.on)
    self.assertFalse(gate.update(20.0, flat_plan(20.0), False, 0.0))

  def test_missing_or_bad_plans_do_not_open_it(self):
    gate = StockAccModelGate()
    for plan in ([], [1.0] * 5, [math.nan] * 33, [math.inf] * 33):
      self.assertFalse(any(run(gate, 20, 20.0, plan)))
    # but the model's stop still counts without a plan
    self.assertTrue(gate.update(0.0, [], True, 0.0))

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

  def test_works_on_a_capnp_list(self):
    # the planner hands over modelV2.velocity.x, a capnp list reader (no slicing)
    from openpilot.cereal import messaging
    md = messaging.new_message('modelV2').modelV2
    md.velocity.x = stop_plan(20.0)
    gate = StockAccModelGate()
    self.assertTrue(run(gate, 10, 20.0, md.velocity.x)[-1])


if __name__ == "__main__":
  unittest.main()
