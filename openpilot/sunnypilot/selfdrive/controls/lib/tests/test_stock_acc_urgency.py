"""
Urgent braking of controller 4, planner side (stock_acc_urgency.py): the hardness window and its discount, the two-frame persistence with
the instant release, the spectrum, the radar confirmation (lead / steady lead / no lead / lead beyond 160 m), the lowered request (anchored on
the planner's own request: u = 0 changes nothing, small u changes little, never raises) and the handling of unusable input. The equivalence with
the study's reference (urg.py) and the cross-read's independent code (xu.py) on every model frame of the Crumbly Cheddar drives is the script
untracked/stockacc_build/urgent_impl/equiv_check.py (max difference 0 on 272227 frames).
"""
import math
import unittest
from pathlib import Path

import numpy as np

from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.sunnypilot.selfdrive.controls.lib import stock_acc_urgency as S
from openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_urgency import StockAccUrgency

T = np.array(ModelConstants.T_IDXS)
NOLEAD = {'present': False, 'd_rel': 0.0, 'v_rel': 0.0, 'v_lead': 0.0, 'a_lead': 0.0}


def plan(**points):
  """a plan of zeros with the given accelerations at the given indices: plan(i8=-3.0)"""
  a = [0.0] * ModelConstants.IDX_N
  for k, v in points.items():
    a[int(k[1:])] = v
  return a


def idx_of(t):
  return int(np.argmin(np.abs(T - t)))


def feed(m, a, n=3, v=20.0, **lead):
  """n frames of the same plan; returns the last (u, hard2)"""
  lead = lead or NOLEAD
  out = None
  for _ in range(n):
    out = m.update(a, v, **lead)
  return out


class TestGrid(unittest.TestCase):
  def test_the_time_grid_is_the_models(self):
    self.assertEqual(len(S.T_IDXS), ModelConstants.IDX_N)
    np.testing.assert_allclose(S.T_IDXS, ModelConstants.T_IDXS, rtol=0, atol=1e-12)

  def test_the_windows(self):
    # 0.5 to 3.5 s: indices 8 (0.625 s) to 18 (3.164 s); the point at 0.478 s (7) and at 3.525 s (19) are outside
    self.assertEqual((S.HARD_IDX[0], S.HARD_IDX[-1]), (8, 18))
    self.assertAlmostEqual(T[7], 0.4785, places=3)
    self.assertAlmostEqual(T[19], 3.525, places=3)
    # 0 to 2.0 s for the bound: indices 0 to 14 (1.914 s); 15 is 2.197 s
    self.assertEqual((S.BOUND_IDX[0], S.BOUND_IDX[-1]), (0, 14))


class TestHardness(unittest.TestCase):
  def test_the_discount(self):
    # the same -3.0 at 0.625 s and at 3.164 s: later braking counts less, 0.15 (m/s^2) per second after 0.5 s
    self.assertAlmostEqual(S.hardness(plan(i8=-3.0)), 3.0 - 0.15 * (T[8] - 0.5), places=9)
    self.assertAlmostEqual(S.hardness(plan(i18=-3.0)), 3.0 - 0.15 * (T[18] - 0.5), places=9)
    self.assertGreater(S.hardness(plan(i8=-3.0)), S.hardness(plan(i18=-3.0)) + 0.35)

  def test_the_window(self):
    flat = S.hardness(plan())  # no braking anywhere: a hardness just below 0
    self.assertEqual(S.hardness(plan(i7=-5.0)), flat)  # 0.4785 s: the car's own motion, not counted
    self.assertEqual(S.hardness(plan(i19=-5.0)), flat)  # 3.525 s: too late to count
    self.assertEqual(S.hardness(plan(i32=-5.0)), flat)
    self.assertGreater(S.hardness(plan(i8=-5.0)), 4.8)
    self.assertGreater(S.hardness(plan(i18=-5.0)), 4.5)

  def test_the_hardest_point_counts(self):
    a = plan(i8=-1.0, i12=-2.5, i16=-2.0)
    expect = max(1.0 - 0.15 * (T[8] - 0.5), 2.5 - 0.15 * (T[12] - 0.5), 2.0 - 0.15 * (T[16] - 0.5))
    self.assertAlmostEqual(S.hardness(a), expect, places=9)
    self.assertAlmostEqual(expect, 2.5 - 0.15 * (T[12] - 0.5), places=9)

  def test_acceleration_is_negative_hardness(self):
    self.assertLess(S.hardness([1.0] * ModelConstants.IDX_N), 0.0)


class TestSpectrum(unittest.TestCase):
  def test_plan_urgency(self):
    self.assertEqual(S.plan_urgency(1.6), 0.0)
    self.assertEqual(S.plan_urgency(0.0), 0.0)
    self.assertEqual(S.plan_urgency(-4.0), 0.0)
    self.assertEqual(S.plan_urgency(3.0), 1.0)
    self.assertEqual(S.plan_urgency(5.0), 1.0)
    self.assertAlmostEqual(S.plan_urgency(2.3), 0.5, places=9)
    self.assertAlmostEqual(S.plan_urgency(1.6 + 1.4 * 0.25), 0.25, places=9)

  def test_the_spectrum_through_the_class_without_a_lead(self):
    # no lead: the confirmation is 0.6, so u = 0.6 x plan urgency; i8 at -s - 0.15 x 0.125 keeps the hardness exact
    for hard, up in ((1.5, 0.0), (1.6, 0.0), (2.3, 0.5), (3.0, 1.0), (4.0, 1.0)):
      m = StockAccUrgency()
      u, _ = feed(m, plan(i8=-(hard + 0.15 * (T[8] - 0.5))))
      self.assertAlmostEqual(u, up * S.C_NOLEAD, places=9, msg=hard)


class TestPersistence(unittest.TestCase):
  HARD = plan(i10=-3.5)
  SOFT = plan(i10=-0.5)

  def test_one_glitch_frame_cannot_raise_it(self):
    m = StockAccUrgency()
    feed(m, self.SOFT, 5)
    self.assertEqual(feed(m, self.HARD, 1)[0], 0.0)  # the first hard frame: the frame before was soft
    self.assertGreater(feed(m, self.HARD, 1)[0], 0.0)  # two in a row
    self.assertGreater(feed(m, self.HARD, 3)[0], 0.0)

  def test_a_flicker_every_other_frame_never_fires(self):
    m = StockAccUrgency()
    us = []
    for i in range(40):
      us.append(m.update(self.HARD if i % 2 else self.SOFT, 20.0, **NOLEAD)[0])
    self.assertEqual(max(us), 0.0)

  def test_it_is_released_at_once(self):
    m = StockAccUrgency()
    feed(m, self.HARD, 6)
    self.assertGreater(m.u, 0.0)
    u, hard2 = feed(m, self.SOFT, 1)  # the very first frame of a relaxed plan
    self.assertEqual((u, hard2), (0.0, math.inf))

  def test_the_history_is_the_last_two_frames_only(self):
    m = StockAccUrgency()
    feed(m, self.SOFT, 1)
    feed(m, self.HARD, 2)
    self.assertGreater(m.u, 0.0)
    feed(m, self.SOFT, 1)
    feed(m, self.HARD, 1)
    self.assertEqual(m.u, 0.0)  # soft one frame ago: the lower of the two
    feed(m, self.HARD, 1)
    self.assertGreater(m.u, 0.0)

  def test_reset_forgets_the_history(self):
    m = StockAccUrgency()
    feed(m, self.HARD, 3)
    m.reset()
    self.assertEqual(m.u, 0.0)
    self.assertEqual(feed(m, self.HARD, 1)[0], 0.0)  # the first frame after a reset is not confirmed by an earlier one
    self.assertGreater(feed(m, self.HARD, 1)[0], 0.0)


class TestConfirmation(unittest.TestCase):
  HARD = plan(i10=-4.0)  # hardness 3.9: plan urgency 1, so u = the confirmation

  def u(self, **lead):
    return feed(StockAccUrgency(), self.HARD, 3, **lead)[0]

  def test_no_lead(self):
    self.assertAlmostEqual(self.u(**NOLEAD), 0.6, places=9)

  def test_a_lead_beyond_160_m_counts_as_no_lead(self):
    # a lead closing fast at 200 m: the no-lead factor (the radar floor does not apply)
    far = {'present': True, 'd_rel': 200.0, 'v_rel': -20.0, 'v_lead': 0.0, 'a_lead': 0.0}
    self.assertAlmostEqual(self.u(**far), 0.6, places=9)
    near = dict(far, d_rel=159.9)  # a closing speed of 20 m/s at 159.9 m needs 400 / (2 x 155.9) = 1.28 m/s^2: c = 0.3 + 0.7 x 0.78
    self.assertAlmostEqual(self.u(**near), 0.3 + 0.7 * (400 / (2 * 155.9) - 0.5), places=6)
    # a steady lead at 120 m is a lead now (it was "no lead" with the range of 90 m): the floor 0.3
    self.assertAlmostEqual(self.u(**dict(far, d_rel=120.0, v_rel=0.0, v_lead=20.0)), 0.3, places=9)

  def test_a_steady_lead_gets_the_floor(self):
    steady = {'present': True, 'd_rel': 30.0, 'v_rel': 0.0, 'v_lead': 20.0, 'a_lead': 0.0}
    self.assertAlmostEqual(self.u(**steady), 0.3, places=9)
    slow_closing = dict(steady, v_rel=-1.0)  # need = 1 / (2 x 26) = 0.02
    self.assertAlmostEqual(self.u(**slow_closing), 0.3, places=9)

  def test_a_braking_or_fast_closing_lead_is_confirmed(self):
    # closing at 10 m/s with 30 m: need = 100 / (2 x 26) = 1.92 m/s^2 -> 1
    closing = {'present': True, 'd_rel': 30.0, 'v_rel': -10.0, 'v_lead': 10.0, 'a_lead': 0.0}
    self.assertAlmostEqual(self.u(**closing), 1.0, places=9)
    # the lead brakes at 4 m/s^2 from 10 m/s, 40 m ahead, the car at 20 m/s: stopping lead needs 20^2 / (2 x (40 + 12.5 - 4)) = 4.1
    braking = {'present': True, 'd_rel': 40.0, 'v_rel': -10.0, 'v_lead': 10.0, 'a_lead': -4.0}
    self.assertAlmostEqual(self.u(**braking), 1.0, places=9)

  def test_in_between(self):
    # need = 1.0 (the middle of 0.5 to 1.5): c = 0.3 + 0.7 x 0.5 = 0.65. closing 7 m/s with d - 4 = 24.5
    mid = {'present': True, 'd_rel': 28.5, 'v_rel': -7.0, 'v_lead': 13.0, 'a_lead': 0.0}
    self.assertAlmostEqual(S.radar_need(20.0, 28.5, -7.0, 13.0, 0.0), 1.0, places=9)
    self.assertAlmostEqual(self.u(**mid), 0.65, places=9)

  def test_the_radar_need(self):
    # a lead that brakes: the larger of the stopping need and the closing need; below 0.3 m/s^2 it does not count as braking
    self.assertEqual(S.radar_need(20.0, 50.0, 0.0, 20.0, -0.2), 0.0)
    self.assertAlmostEqual(S.radar_need(20.0, 50.0, 0.0, 20.0, -2.0), 400 / (2 * (50 + 100 - 4)), places=9)
    # at least 1 m/s^2 is assumed for the lead's stop (A_L_MIN) while it brakes: a lead decelerating at 0.5 m/s^2 stops in v^2 / 2
    self.assertAlmostEqual(S.radar_need(20.0, 50.0, 0.0, 20.0, -0.5), 400 / (2 * (50 + 200 - 4)), places=9)
    # the lead's deceleration counts up to 8 m/s^2; a lead with a negative speed counts as standing
    self.assertAlmostEqual(S.radar_need(20.0, 50.0, -20.0, 20.0, -20.0), max(400 / (2 * (50 + 400 / 16 - 4)), 400 / (2 * 46)), places=9)
    self.assertAlmostEqual(S.radar_need(10.0, 30.0, 0.0, -5.0, -2.0), 100 / (2 * (30 - 4)), places=9)
    # an opening lead does not close
    self.assertEqual(S.radar_need(20.0, 50.0, 5.0, 25.0, 0.0), 0.0)

  def test_a_lead_with_unusable_values_gets_the_floor(self):
    for bad in (math.nan, math.inf):
      lead = {'present': True, 'd_rel': 30.0, 'v_rel': bad, 'v_lead': 10.0, 'a_lead': 0.0}
      self.assertAlmostEqual(self.u(**lead), 0.3, places=9)

  def test_no_plan_urgency_no_radar_read(self):
    # the radar part is not even looked at while the plan is soft
    m = StockAccUrgency()
    u, b = feed(m, plan(i10=-0.5), 3, present=True, d_rel=math.nan, v_rel=math.nan, v_lead=math.nan, a_lead=math.nan)
    self.assertEqual((u, b), (0.0, math.inf))


class TestLowerRequest(unittest.TestCase):
  def test_no_urgency_nothing_changes(self):
    self.assertEqual(S.lower_request(-0.5, -4.0, 0.0), -0.5)
    self.assertEqual(S.lower_request(0.7, -4.0, 0.0), 0.7)
    m = StockAccUrgency()
    self.assertEqual(feed(m, plan(), 5), (0.0, math.inf))
    self.assertEqual(S.lower_request(0.7, math.inf, 0.0), 0.7)

  def test_the_formula(self):
    a = plan(i0=-0.3, i7=-2.5, i10=-3.0, i14=-2.0)  # the hardest planned acceleration within 2.0 s is -3.0
    self.assertEqual(S.hard2_of(a), -3.0)
    for pre in (0.7, 0.0, -0.5):
      for u in (0.2, 0.5, 1.0):
        self.assertAlmostEqual(S.lower_request(pre, -3.0, u), pre + u * (-3.0 - pre), places=9)

  def test_small_urgency_changes_little(self):
    # the request moves by u x (the distance to the hardest planned accel): continuous at u -> 0
    for u in (0.01, 0.05, 0.1):
      self.assertAlmostEqual(S.lower_request(0.7, -3.5, u), 0.7 - u * 4.2, places=9)
      self.assertGreater(S.lower_request(0.7, -3.5, u), 0.7 - 0.43)

  def test_only_the_next_two_seconds_count(self):
    a = plan(i15=-3.5, i20=-4.0)  # 2.197 s and later
    self.assertEqual(S.hard2_of(a), 0.0)
    self.assertEqual(S.lower_request(-0.5, S.hard2_of(a), 1.0), -0.5)  # the plan is milder than the request: nothing

  def test_never_raises_the_request(self):
    rng = np.random.default_rng(3)
    for _ in range(500):
      a = (rng.uniform(-4, 1, ModelConstants.IDX_N)).tolist()
      pre = float(rng.uniform(-3, 1.5))
      u = float(rng.uniform(0.01, 1.0))
      out = S.lower_request(pre, S.hard2_of(a), u)
      self.assertLessEqual(out, pre)
      self.assertGreaterEqual(out, min(pre, S.hard2_of(a)) - 1e-12)  # never lower than the hardest planned accel (or the request itself)
    self.assertEqual(S.lower_request(-1.0, -0.2, 1.0), -1.0)  # the plan is milder than the request

  def test_u_one_is_the_plans_hardest_braking(self):
    m = StockAccUrgency()
    u, hard2 = feed(m, plan(i9=-3.4, i12=-2.0), 3, present=True, d_rel=20.0, v_rel=-12.0, v_lead=8.0, a_lead=-3.0)
    self.assertEqual(u, 1.0)
    self.assertAlmostEqual(hard2, -3.4, places=9)
    self.assertAlmostEqual(S.lower_request(0.7, hard2, u), -3.4, places=9)

  def test_it_goes_through_the_class(self):
    m = StockAccUrgency()
    u, hard2 = feed(m, plan(i10=-3.0), 3)
    self.assertAlmostEqual(u, 0.6 * S.plan_urgency(3.0 - 0.15 * (T[10] - 0.5)), places=9)
    self.assertAlmostEqual(hard2, -3.0, places=9)
    self.assertEqual(m.hard2, hard2)

  def test_golden_vectors_of_the_cross_read(self):
    """the independent implementation of the cross-read (xread/xu.py) on 4 windows of real drives: frames are consecutive, the persistence state starts
    at the first frame of each window. u must agree (the golden u is for LEAD_MAX 90 m: windows with a lead beyond 90 m can differ, so the radar
    state is cut at 90 m for this check); hard2 is checked against the plan."""
    # the data is in the repo's untracked/ folder (never committed), found from this file's place: <repo>/openpilot/sunnypilot/selfdrive/controls/lib/tests.
    # The test skips on a checkout (or a machine) that does not have the folder.
    g = Path(__file__).resolve().parents[6] / 'untracked' / 'stockacc_build' / 'urgent' / 'xread' / 'golden_urgent.npz'
    if not g.exists():
      self.skipTest('golden vectors not on this machine')
    z = np.load(g)
    for r in ('000001f4', '000001e7', '000001ef', '000001e8'):
      m = StockAccUrgency()
      n = len(z[f'{r}_t'])
      us = np.zeros(n)
      for k in range(n):
        d = float(z[f'{r}_d'][k])
        pres = bool(z[f'{r}_present'][k]) and d < 90.0  # the golden file was made with LEAD_MAX 90: a lead beyond it counts as none
        us[k], hard2 = m.update(z[f'{r}_A'][k].tolist(), float(z[f'{r}_v'][k]), pres, d, float(z[f'{r}_vrel'][k]), float(z[f'{r}_vlead'][k]),
                                float(z[f'{r}_alead'][k]))
        if us[k] > 0:
          self.assertAlmostEqual(hard2, float(np.min(z[f'{r}_A'][k][:15])), places=6)
      # the first frame of a window has no history here (-inf by design): skip it
      np.testing.assert_allclose(us[1:], z[f'{r}_u'][1:], atol=1e-6)


class TestUnusableInput(unittest.TestCase):
  def test_short_or_nan_plan_gives_nothing_and_clears_the_history(self):
    m = StockAccUrgency()
    feed(m, plan(i10=-4.0), 3)
    self.assertGreater(m.u, 0.0)
    for bad in ([-4.0] * 10, [], plan(i10=math.nan), plan(i3=math.inf), plan(i10=-math.inf)):
      feed(m, plan(i10=-4.0), 3)
      self.assertEqual(m.update(bad, 20.0, **NOLEAD), (0.0, math.inf))
      self.assertEqual(m.u, 0.0)
      # the history is gone: the next hard frame alone cannot fire (a glitch frame right after a reset), the second one can
      self.assertEqual(m.update(plan(i10=-4.0), 20.0, **NOLEAD)[0], 0.0)
      self.assertGreater(m.update(plan(i10=-4.0), 20.0, **NOLEAD)[0], 0.0)

  def test_points_outside_the_windows_may_be_anything(self):
    a = plan(i10=-4.0)
    a[25] = math.nan  # not read
    m = StockAccUrgency()
    self.assertGreater(feed(m, a, 3)[0], 0.0)

  def test_a_capnp_like_sequence_is_accepted(self):
    m = StockAccUrgency()
    self.assertGreater(feed(m, tuple(plan(i10=-4.0)), 3)[0], 0.0)
    self.assertGreater(feed(StockAccUrgency(), np.array(plan(i10=-4.0)), 3)[0], 0.0)

  def test_the_result_is_a_plain_float(self):
    u, b = feed(StockAccUrgency(), np.array(plan(i10=-4.0), dtype=np.float32), 3)
    self.assertIs(type(u), float)
    self.assertTrue(math.isfinite(b))


class TestKeepsOldNumbers(unittest.TestCase):
  """the balanced_strict constants of the study (variants_final.json), with LEAD_MAX 160 m (the cross-read of 2026-12-19: the radar's lead range)"""

  def test_constants(self):
    self.assertEqual((S.T_LO, S.T_HI, S.LAM, S.N_ATT, S.S0, S.S1), (0.5, 3.5, 0.15, 2, 1.6, 3.0))
    self.assertEqual((S.C_LO, S.C_NOLEAD, S.R0, S.R1, S.LEAD_MAX, S.TAU1, S.GAIN, S.D0, S.A_L_MIN), (0.3, 0.6, 0.5, 1.5, 160.0, 2.0, 1.0, 4.0, 1.0))


if __name__ == "__main__":
  unittest.main()
