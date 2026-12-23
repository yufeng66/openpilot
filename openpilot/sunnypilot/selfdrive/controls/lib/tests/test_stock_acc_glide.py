"""
The glide of controller 4 before a planned slowdown (stock_acc_glide.py): when it starts, how its request moves, when it ends.
"""
import math
import unittest
from unittest import mock

import numpy as np

from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib import stock_acc_glide as S
from openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_glide import StockAccGlide

N = ModelConstants.IDX_N
INF = math.inf


def step(g, v=12.0, low=0.0, gate=True, trigger='deep', lead=None, base=0.0, driver=False):
  """one frame: a plan that goes from v to low; lead: its distance (None = no lead). Returns the glide's request"""
  return g.update(v, gate, trigger, np.linspace(v, low, N).tolist(), lead is not None, lead or 0.0, base, driver)


class TestStockAccGlide(unittest.TestCase):
  def test_start_conditions(self):
    for ok, kw in ((True, {}), (True, {'v': 8.1}), (False, {'v': 8.0}), (True, {'v': 18.0}), (False, {'v': 18.1}),
                   (True, {'low': 7.7}), (False, {'low': 7.9}),  # the margin at 12 m/s: 0.35 * 12 = 4.2
                   (False, {'gate': False}), (False, {'trigger': 'curve'}), (False, {'trigger': 'plan stop'}), (False, {'low': math.nan}),
                   (False, {'lead': 79.0}), (True, {'lead': 81.0}), (False, {'lead': math.nan}), (False, {'driver': True})):
      with self.subTest(kw=kw):
        self.assertEqual(step(StockAccGlide(), **kw) < INF, ok)
    self.assertEqual(StockAccGlide().update(12.0, True, 'deep', [], False, 0.0, 0.0, False), INF)  # no plan

  def test_the_fall_and_the_level(self):
    g = StockAccGlide()
    x = [step(g, base=0.2) for _ in range(40)]
    self.assertAlmostEqual(x[0], 0.15)  # from the planner's own request at 1.0 m/s^3
    np.testing.assert_allclose(np.diff(x[:10]), -0.05, atol=1e-9)
    self.assertEqual((S.LEVEL, x[-1]), (0.30, -0.30))
    self.assertEqual(step(StockAccGlide(), base=-1.0), -0.30)  # the planner already brakes harder: at the level, hidden

  def test_the_cap_and_no_second_glide_in_the_same_opening(self):
    g = StockAccGlide()
    x = np.array([step(g) for _ in range(200)])
    self.assertEqual(x[-1], INF)
    self.assertAlmostEqual(-x[x < INF].sum() * 0.05, S.TAKE_MAX, delta=0.08)  # (the rise after the cap takes 0.06)
    for _ in range(3):
      step(g, gate=False)
    self.assertLess(step(g), INF)  # the next opening
    # several glides in one opening share the cap, also across the driver's accelerator
    g, total = StockAccGlide(), 0.0
    for k in range(600):
      r = step(g, low=0.0 if k % 60 < 30 else 11.0, driver=k % 100 == 0)
      total += -min(r, 0.0) * 0.05 if r < INF else 0.0
    self.assertLess(total, S.TAKE_MAX + 0.08)
    # what the planner brakes by itself does not count
    g = StockAccGlide()
    self.assertEqual([step(g, base=-0.5) for _ in range(400)][-1], -0.3)
    self.assertEqual(g.taken, 0.0)

  def test_the_end_and_the_rise_without_a_jump(self):
    for reason, frames, kw in (('plan', 10, {'low': 9.7}), ('plan', 10, {'gate': False}), ('lead', 4, {'lead': 50.0}), ('slow', 1, {'v': 0.9})):
      with self.subTest(reason=reason, kw=kw), mock.patch.object(S.cloudlog, 'info') as log:
        g = StockAccGlide()
        for _ in range(20):
          step(g)
        x = [step(g, **kw) for _ in range(30)]
        k = frames - 1
        np.testing.assert_allclose(x[:k], -0.3)
        np.testing.assert_allclose(np.diff([-0.3] + x[k:k + 7]), 0.04, atol=1e-9)
        self.assertEqual(x[-1], INF)
        self.assertEqual([c.args[0]['reason'] for c in log.call_args_list], ['', reason])
    g = StockAccGlide()
    for _ in range(20):
      step(g)
    for k in range(60):  # a plan or a lead that drops out for less than that does not end it
      step(g, low=11.0 if k % 10 else 0.0, lead=50.0 if k % 4 else None)
      self.assertTrue(g.active)

  def test_the_driver_and_a_reset_clear_it_at_once(self):
    for how in ('driver', 'reset', 'nan'):
      g = StockAccGlide()
      for _ in range(20):
        step(g)
      if how == 'reset':
        g.reset()
      else:
        self.assertEqual(step(g, driver=how == 'driver', v=math.nan if how == 'nan' else 12.0), INF)
      self.assertEqual((g.active, g.request), (False, INF))

  def test_short_is_how_much_slower_the_car_is(self):
    # two cars on the same road, both slowed by 0.2 m/s^2 by the planner: one glides first. short = their difference in speed at the same place
    g, v, w, x, y = StockAccGlide(), 9.0, 9.0, 0.0, 0.0
    for _ in range(400):
      r = step(g, v=v, base=-0.2)
      if v < 4.5:
        break
      x, v = x + v * 0.05, v + min(r, -0.2) * 0.05
      while y < x:
        y, w = y + w * 0.001, w - 0.2 * 0.001
    self.assertGreater(w - v, 0.5)
    self.assertAlmostEqual(g.short, w - v, delta=0.06)
    # the gate closes: it stays; the planner speeds the car up: it falls to 0; not while the glide is still the lower request
    short = g.short
    step(g, v=v, base=-0.2, gate=False)
    for _ in range(40):
      step(g, v=v, base=0.0, gate=False)
    self.assertGreater(g.short, short - 0.01)
    x = []
    for _ in range(400):
      step(g, v=v, base=0.5, gate=False)
      x.append(g.short)
      v += 0.5 * 0.05
    self.assertTrue((np.diff(x) <= 1e-9).all())
    self.assertEqual(x[-1], 0.0)
    g = StockAccGlide()
    x = []
    for _ in range(60):
      step(g, base=0.5)
      x.append(g.short)
    self.assertGreater(x[-1], 0.4)

  def test_what_clears_short(self):
    for how, kept in (('driver', False), ('reset', False), ('standstill', False), ('nan', True), ('none', True)):
      g = StockAccGlide()
      for _ in range(60):
        step(g)
      self.assertGreater(g.short, 0.5)
      if how == 'reset':
        g.reset()
      else:
        step(g, driver=how == 'driver', v={'standstill': 0.9, 'nan': math.nan}.get(how, 12.0))
      self.assertEqual(g.short > 0.0, kept, how)

  def test_short_has_a_limit(self):
    # a glide at 12 m/s, then the car is slow: the energy form alone would give far more than the limit (the early braking must not arm in a slow turn)
    g = StockAccGlide()
    for _ in range(120):
      step(g)
    self.assertGreater(math.sqrt(4.0 ** 2 + 2.0 * g._work) - 4.0, S.SHORT_MAX + 0.5)
    step(g, v=4.0, gate=False)
    self.assertEqual(g.short, S.SHORT_MAX)


if __name__ == "__main__":
  unittest.main()
