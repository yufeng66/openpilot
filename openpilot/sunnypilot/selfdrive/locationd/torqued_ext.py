"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import math

import numpy as np

from opendbc.car.structs import car
from openpilot.cereal import log

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.params import Params
from openpilot.common.realtime import DT_MDL
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot import PARAMS_UPDATE_PERIOD

RELAXED_MIN_BUCKET_POINTS = np.array([1, 200, 300, 500, 500, 300, 200, 1])

ALLOWED_CARS = ['toyota', 'hyundai', 'rivian', 'honda']

# Default speed bins — used when car has no speed_dependent.toml entry.
DEFAULT_SPEED_BIN_BOUNDS = [(5, 8), (8, 12), (12, 18), (18, 24), (24, 29), (29, 35), (35, 40)]
DEFAULT_SPEED_BIN_CENTERS = [6.5, 10.0, 15.0, 21.0, 26.5, 32.0, 37.5]

# Moment-mode default bins: a uniform 5-mph grid (5-85 mph). Highway cruise
# speeds cluster on 5-mph multiples (posted limits, long-press cruise steps), so
# nodes centered on that lattice accrue in-bin evidence at exactly the speeds
# drivers actually hold, and the nearest-learned clamp is never more than
# ~2.5 mph from a learned node. Only viable with the moment store: the point
# store at this bin count would starve on ~1/15 of the data per bin, so point
# mode keeps the coarse DEFAULT bins.
# The 5 and 10 mph nodes were added 2026-12 as a road trial (the grid was 15-85
# mph before): logged drives fit a clearly lower latAccelFactor there than the
# 15 mph value the controller used to hold below 15 mph. See
# LOW_NODE_MIN_LAF_RATIO for their bounds; a cache of the older grid migrates.
MOMENT_SPEED_BIN_CENTERS = [round(mph * 0.44704, 3) for mph in range(5, 90, 5)]
# Lowest speed the moment learner accepts: half a node spacing below the 5 mph
# node, so the midpoint rule gives that node 2.5-7.5 mph. Point mode and TOML
# grids keep the 5 m/s edge of DEFAULT_SPEED_BIN_BOUNDS.
MOMENT_MIN_SPEED = 2.5 * 0.44704
# Points below the old lower edge feed only the nodes below 15 mph. The edge was
# there because the steer -> lateral acceleration relation below it is a
# different regime, so the 15-85 mph nodes keep receiving exactly the points
# they did before the low nodes existed: the low-speed trial must not move the
# values that are known to work, nor the 15 mph reference of their bound.
MOMENT_LOW_NODE_ONLY_BELOW = DEFAULT_SPEED_BIN_BOUNDS[0][0]

# Nodes below 15 mph may not apply a latAccelFactor below this share of the
# 15 mph node's applied value. Below ~17 mph the learner's lateral acceleration
# (vEgo * yaw_rate - g * sin(roll)) is almost all road roll, and the command
# there is mostly the controller's own roll compensation plus the proportional
# term, both divided by the latAccelFactor in use. So these nodes partly fit the
# controller's own output: when the wheel weaves, a lower value gives larger
# torque swings, which fit to a still lower value, and without a bound that can
# run down to MOMENT_MIN_LAT_ACCEL_FACTOR. The same self-reference works
# upwards (a higher value gives smaller torque swings), so they may not apply
# more than LOW_NODE_MAX_LAF_RATIO of it either; their friction may not exceed
# the 15 mph node's. Grids without a 15 mph node (the point-mode default) get
# no bound.
LOW_NODE_MIN_LAF_RATIO = 0.70
LOW_NODE_MAX_LAF_RATIO = 1.0
LOW_NODE_REF_SPEED = round(15 * 0.44704, 3)  # the 15 mph node
# Readiness for nodes below 15 mph: in-range weight a node needs before it is
# applied (MOMENT_MIN_IN_BIN_ESS for the others). Low-speed data comes slowly
# and is mostly roll, so at the general gate these nodes went valid on seconds
# of in-range data and their first values swung widely (replay of the car's cache
# plus the December 2026 drives: 10 mph latAccelFactor 2.44 -> 1.29 within two
# drives, 5 mph friction down to 0.03). At 1000 the same replay first applies
# them in the 9th/10th drive; the 10 mph latAccelFactor still moves 15 %, with
# the 15 mph node it is bound to.
LOW_NODE_MIN_IN_BIN_ESS = 1000.0

# --- Moment-matrix learner (experimental, SpeedDependentTorqueMomentToggle) ---
# Tuned offline against 39k C3 points (untracked/learner_analysis_2026-08-09).
# MOMENT_ESS_CAP is in POINTS, not seconds: one observation can take at most
# ceiling/(cap+ceiling) of the state, which is what bounds a bad sample's impact.
# At the device's 20 Hz deviceMotion rate a saturated bin holds ~20 min of in-bin
# driving (half-life ~14 min); the offline replay ran on 4x-decimated qlogs, so
# its wall-clock horizon looked 4x longer for the same cap. Raised from 6000
# (3.5 min half-life) after road feedback 2026-08-23: at that horizon a single
# 5-8 min pass through a speed range rewrote 65-80% of those bins' state, which
# read as the learner chasing the most recent drive. Raising the cap is cache
# compatible in one direction only - load_cache rejects rows with S above the
# cap, so old (smaller-S) rows still load, but lowering it would drop them all.
MOMENT_ESS_CAP = 24000.0
MOMENT_DENSITY_CEILING = 7.0    # max inverse-density up-weight, at MOMENT_DENSITY_CEILING_V[0] and below
MOMENT_DENSITY_CEILING_HI = 15.0  # ... and at MOMENT_DENSITY_CEILING_V[1] and above
# 15 and 85 mph, the ends of the grid the ramp was tuned on. Kept as values, not
# derived from the grid, so adding the 5/10 mph nodes left every other node's
# ceiling unchanged; the new nodes sit below the low anchor and get its ceiling.
MOMENT_DENSITY_CEILING_V = (round(15 * 0.44704, 3), round(85 * 0.44704, 3))
MOMENT_DENSITY_FLOOR = 0.1      # min down-weight for over-represented steer ranges
MOMENT_SPEED_KERNEL_H = 3.0     # m/s, Gaussian speed kernel width
MOMENT_KERNEL_MIN = 0.01        # ignore bins further than ~3 kernel widths away
MOMENT_MIN_ESS = 60.0           # readiness: accumulated weight
MOMENT_MIN_IN_BIN_ESS = 15.0    # readiness: weight that came from the bin's own speed range
MOMENT_MIN_BUCKET_ESS = 3.0     # readiness: weight in every inner steer bucket (edges exempt, like relaxed)
MOMENT_MIN_XSTD = 0.06          # readiness: steer spread, i.e. the fit is identifiable
# Output smoothing and clip floor for the applied fit. The filter decay is in
# FirstOrderFilter's rc units (dt=DT_MDL) but the estimate runs at 4 Hz, so the
# wall-clock ramp is ~5x the rc: rc=1.0 -> ~5 s. The floor exists because
# latAccelFactor is a divisor in the controller and the relaxed sanity window's
# lower clip bound is (1 - 1.0) * seed = 0.0.
MOMENT_FILTER_DECAY = 1.0
MOMENT_MIN_LAT_ACCEL_FACTOR = 0.5
MOMENT_CACHE_ROW = 16           # 6 unique moments + S + S_in + 8 density counters


def moment_density_ceiling(centers):
  """Per-bin cap on the inverse-density up-weight, ramped with speed.

  The steer distribution narrows as speed rises. Measured on the Palisade cache
  2026-08-23, |steer| > 0.3 is ~9% of accepted points at 25 mph but ~1% above
  60 mph, so the inverse-density ratio the road asks for runs ~4 in the city and
  17-43 on the highway. One flat ceiling therefore has to be either inert in the
  city or clipped to a third of the intended big-move leverage on the highway —
  and the highway bins are the ones whose slope is hardest to identify, because
  large-steer points are what carry it. Ramping tracks the distribution instead:
  inert at and below the low anchor, where bins already reach the equal-share
  target that upstream's fixed-capacity steer buckets aim for, and opening up
  only where the clip actually binds.

  Deliberately stops well short of the ratio the top bins ask for: those tail
  buckets hold ~1% of arrivals, so buying full equal-share up there costs most of
  the bin's effective sample size (Kish ESS ~15% of raw evidence at ceiling 30 vs
  ~23% at 15, measured on the same cache).

  The anchors are absolute speeds — 15 and 85 mph — deliberately NOT
  re-derived from the grid actually in use: the distribution narrowing is a
  property of road speed, so the same speed must get the same ceiling whatever
  grid spans it. np.interp clamps outside the anchors, so a TOML speed_bp grid
  wider or narrower than the default stays well defined.
  """
  return np.interp(np.asarray(centers, dtype=float), MOMENT_DENSITY_CEILING_V,
                   (MOMENT_DENSITY_CEILING, MOMENT_DENSITY_CEILING_HI))


def is_low_node(centers):
  """Nodes centered below the 15 mph node's speed. By speed, like the density
  ceiling, so the single-node reference and the bank agree."""
  return np.asarray(centers, dtype=float) < LOW_NODE_REF_SPEED - 0.01


def moment_min_in_bin_ess(centers):
  """Per-node in-range weight for readiness: LOW_NODE_MIN_IN_BIN_ESS for the
  nodes below 15 mph, MOMENT_MIN_IN_BIN_ESS from it up."""
  return np.where(is_low_node(centers), LOW_NODE_MIN_IN_BIN_ESS, MOMENT_MIN_IN_BIN_ESS)


class SpeedBinMoment:
  """Reference implementation: one speed bin's moment state as a standalone object.

  Production uses SpeedBinMomentBank (same math, all bins in stacked arrays); this
  class is kept as the readable single-bin reference and as the oracle the bank is
  tested against, and it doubles as the cache-row decoder for offline analysis.

  For any replay that must match the device, pass center= (the bin's speed) so
  the density ceiling follows the bank's speed ramp. Constructed bare, the
  ceiling is the flat pre-ramp value — fine for decoding cache rows (the ceiling
  only weights ingested points) but silently different from the device on
  highway bins if points are then added.

  Running second-moment matrix of p = [steer, 1, lateral_accel] for one speed bin.

  Upstream fits latAccelFactor with a total-least-squares SVD of the stacked point
  matrix A; the slope it takes is the smallest right-singular vector of A, which is
  identically the smallest eigenvector of A^T A. So the fit only ever needed the 3x3
  moment matrix, never the points — friction (the spread perpendicular to the fitted
  line) falls out of the same moments. That makes this O(1) in memory: ~10k stored
  points per bin collapse to MOMENT_CACHE_ROW floats.

  Forgetting is data-clocked. Once the accumulated weight reaches ess_cap the whole
  matrix is rescaled, which is exactly an exponential moving average over the rank-1
  updates with the decay back-solved to pin the total weight:

      M <- lambda*M + (w*C/(C+w))*pp^T,   lambda = C/(C+w)

  A bin therefore only ages when it actually sees driving in its speed range.
  """

  def __init__(self, steer_bucket_bounds, ess_cap=MOMENT_ESS_CAP,
               density_ceiling=None, center=None):
    self.bounds = list(steer_bucket_bounds)
    self.ess_cap = float(ess_cap)
    if density_ceiling is None:
      density_ceiling = float(moment_density_ceiling(center)) if center is not None else MOMENT_DENSITY_CEILING
    self.density_ceiling = float(density_ceiling)
    self.min_in_bin_ess = float(moment_min_in_bin_ess(center)) if center is not None else MOMENT_MIN_IN_BIN_ESS
    self.M = np.zeros((3, 3))
    self.S = 0.0
    self.S_in = 0.0  # weight that came from inside this bin's own speed range
    self.dens = np.zeros(len(self.bounds))

  def _density_weight(self, steer, kernel_weight):
    """Continuous replacement for upstream's fixed-capacity steer buckets: weight a
    point by how under-represented its steer range currently is. Counters advance
    by the kernel weight, so a far-speed point claims proportionally less
    representation of its steer range. Returns 0 outside the tracked range, which
    upstream drops as well."""
    for i, (lo, hi) in enumerate(self.bounds):
      if lo <= steer < hi:
        total = self.dens.sum()
        mean_d = total / len(self.dens) if total > 0 else 1.0
        w = float(np.clip(mean_d / max(self.dens[i], 0.5),
                          MOMENT_DENSITY_FLOOR, self.density_ceiling))
        self.dens[i] += kernel_weight
        if self.dens.sum() > self.ess_cap:
          self.dens *= self.ess_cap / self.dens.sum()
        return w
    return 0.0

  def add(self, steer, lateral_acc, kernel_weight, in_bin=True):
    w = self._density_weight(steer, kernel_weight) * kernel_weight
    if w <= 0.0:
      return
    p = np.array([steer, 1.0, lateral_acc])
    self.M += w * np.outer(p, p)
    self.S += w
    if in_bin:
      self.S_in += w
    if self.S > self.ess_cap:
      f = self.ess_cap / self.S
      self.M *= f
      self.S_in *= f
      self.S = self.ess_cap

  def x_std(self):
    if self.S <= 0.0:
      return 0.0
    m = self.M / self.S
    return math.sqrt(max(m[0, 0] - m[0, 1] ** 2, 0.0))

  def is_valid(self):
    """Mirrors point-mode validity invariants: enough total evidence, at least some
    evidence from inside the bin's own speed range (so a bin cannot go valid on
    neighbour-speed data alone and override a per-car seed), enough steer spread
    for the slope to be identifiable, and coverage of every inner steer bucket
    (edges exempt, matching the relaxed min-bucket profile). The fitted value stays
    neighbour-informed either way — this only gates when it is applied."""
    if self.S < MOMENT_MIN_ESS or self.S_in < self.min_in_bin_ess or self.x_std() < MOMENT_MIN_XSTD:
      return False
    return bool((self.dens[1:-1] >= MOMENT_MIN_BUCKET_ESS).all())

  def fit(self, friction_factor):
    """Returns (latAccelFactor, frictionCoefficient), or None if not identifiable.
    Same algebra as upstream's estimate_params(), evaluated on the moments."""
    if self.S <= 0.0:
      return None
    try:
      _, vecs = np.linalg.eigh(self.M)
    except np.linalg.LinAlgError:
      return None
    v = vecs[:, 0]
    if abs(v[2]) < 1e-12:
      return None
    slope = -v[0] / v[2]

    m = self.M / self.S
    e_x, e_y = m[0, 1], m[1, 2]
    e_xx, e_xy, e_yy = m[0, 0], m[0, 2], m[2, 2]
    # project onto the direction perpendicular to the fit, i.e. upstream's slope2rot
    a = -math.sqrt(slope ** 2 / (slope ** 2 + 1))
    b = math.sqrt(1 / (slope ** 2 + 1))
    e_sp = a * e_x + b * e_y
    e_sp2 = a * a * e_xx + 2 * a * b * e_xy + b * b * e_yy
    friction = math.sqrt(max(e_sp2 - e_sp * e_sp, 0.0)) * friction_factor
    if math.isnan(slope) or math.isnan(friction):
      return None
    return float(slope), float(friction)

  def to_cache(self):
    """Flat row for the lateralTorqueParameters cache. Density counters are included so
    a reboot does not hand the first few points the full rare-range up-weight."""
    return [float(self.M[0, 0]), float(self.M[0, 1]), float(self.M[0, 2]),
            float(self.M[1, 1]), float(self.M[1, 2]), float(self.M[2, 2]),
            float(self.S), float(self.S_in)] + [float(d) for d in self.dens]

  def load_cache(self, row):
    row = list(row)
    # Width is derived from the bucket count, so a change to STEER_BUCKET_BOUNDS
    # (or to the row layout) invalidates old caches instead of misreading them.
    if len(row) != 8 + len(self.bounds):
      return False
    if not all(math.isfinite(v) for v in row):
      return False
    m00, m01, m02, m11, m12, m22, s, s_in = row[:8]
    if s <= 0.0 or s > self.ess_cap * 1.01:
      return False
    if s_in < 0.0 or s_in > s * 1.01:
      return False
    self.M = np.array([[m00, m01, m02], [m01, m11, m12], [m02, m12, m22]])
    self.S = float(s)
    self.S_in = float(s_in)
    self.dens = np.array(row[8:], dtype=float)
    return True


class SpeedBinMomentBank:
  """Every speed bin's moment state in stacked arrays, updated with one numpy
  call chain per point instead of one per bin.

  Semantically identical to looping SpeedBinMoment.add over bins (that class is
  the reference this one is tested against): each bin's row only ever sees its
  own data, so vectorizing across bins changes evaluation order, never results.
  The kernel cutoff is applied by zeroing weights instead of skipping bins —
  the update stays dense for one-call math, while out-of-reach bins get +0
  everywhere and their state, including data-clocked forgetting, stays frozen
  exactly as with the loop-skip.

  Why this exists: on the device's in-order cores numpy per-call overhead
  dominates 3x3-scale math (~100 us per touched bin measured on the per-object
  path at 20 Hz), so per-bin objects priced the bin count. Stacked state makes
  ingest and fit roughly O(1) in bins, which is what affords the 5-mph grid.
  """

  def __init__(self, centers, bounds, steer_bucket_bounds, ess_cap=MOMENT_ESS_CAP,
               density_ceiling=None):
    self.centers = np.asarray(centers, dtype=float)
    self.bounds = [(float(lo), float(hi)) for lo, hi in bounds]
    self.n = len(self.bounds)
    steer_bounds = [(float(lo), float(hi)) for lo, hi in steer_bucket_bounds]
    # searchsorted bucket lookup needs contiguous ranges; both the speed bins
    # (midpoint-derived) and STEER_BUCKET_BOUNDS satisfy it today. Fail loudly
    # if a future layout gaps them instead of silently misrouting points.
    assert len(self.centers) == self.n
    assert all(a[1] == b[0] for a, b in zip(self.bounds[:-1], self.bounds[1:], strict=False))
    assert all(a[1] == b[0] for a, b in zip(steer_bounds[:-1], steer_bounds[1:], strict=False))
    self.n_buckets = len(steer_bounds)
    self.steer_edges = np.array([b[0] for b in steer_bounds] + [steer_bounds[-1][1]])
    self.speed_edges = np.array([b[0] for b in self.bounds] + [self.bounds[-1][1]])
    self.ess_cap = float(ess_cap)
    # per-bin, so np.clip below applies each bin's own ceiling elementwise; a
    # scalar override broadcasts, and a wrong-length array fails here, not silently
    self.density_ceiling = (moment_density_ceiling(self.centers) if density_ceiling is None else
                            np.broadcast_to(np.asarray(density_ceiling, dtype=float), (self.n,)).copy())
    self.min_in_bin_ess = moment_min_in_bin_ess(self.centers)
    self.low_node = is_low_node(self.centers)
    self.M = np.zeros((self.n, 3, 3))
    self.S = np.zeros(self.n)
    self.S_in = np.zeros(self.n)
    self.dens = np.zeros((self.n, self.n_buckets))

  def add(self, steer, lateral_acc, vego):
    """One accepted point updates all bins at once, weighted by the speed kernel.

    Below the lowest bound (parking/creep) the steer->lat-accel relation leaves
    the regime the fit models, so the point is dropped — the same envelope the
    point store enforces implicitly by having no bin there."""
    if not (self.speed_edges[0] <= vego < self.speed_edges[-1]):
      return
    b = int(np.searchsorted(self.steer_edges, steer, side='right')) - 1
    if b < 0 or b >= self.n_buckets:
      return  # outside the tracked steer range, which upstream drops as well
    k = np.exp(-0.5 * ((vego - self.centers) / MOMENT_SPEED_KERNEL_H) ** 2)
    k = np.where(k >= MOMENT_KERNEL_MIN, k, 0.0)
    # below the old lower edge only the low nodes take part (see
    # MOMENT_LOW_NODE_ONLY_BELOW); the other rows stay untouched, the counter
    # rescale included, so their state is bit-identical to a bank without them
    takes = self.low_node if vego < MOMENT_LOW_NODE_ONLY_BELOW else True
    k = np.where(takes, k, 0.0)
    # inverse-density up/down-weight per bin, read before this point advances
    # the counters (mirrors SpeedBinMoment._density_weight exactly)
    totals = self.dens.sum(axis=1)
    mean_d = np.where(totals > 0.0, totals / self.n_buckets, 1.0)
    w = k * np.clip(mean_d / np.maximum(self.dens[:, b], 0.5),
                    MOMENT_DENSITY_FLOOR, self.density_ceiling)
    self.dens[:, b] += k
    totals = self.dens.sum(axis=1)
    self.dens *= np.where((totals > self.ess_cap) & takes,
                          self.ess_cap / np.maximum(totals, 1e-12), 1.0)[:, None]
    p = np.array([steer, 1.0, lateral_acc])
    self.M += w[:, None, None] * np.outer(p, p)
    self.S += w
    i = int(np.searchsorted(self.speed_edges, vego, side='right')) - 1
    self.S_in[i] += w[i]
    over = self.S > self.ess_cap
    f = np.where(over, self.ess_cap / np.maximum(self.S, 1e-12), 1.0)
    self.M *= f[:, None, None]
    self.S_in *= f
    self.S = np.where(over, self.ess_cap, self.S)

  def x_std(self):
    m = self.M / np.maximum(self.S, 1e-12)[:, None, None]
    xs = np.sqrt(np.maximum(m[:, 0, 0] - m[:, 0, 1] ** 2, 0.0))
    return np.where(self.S > 0.0, xs, 0.0)

  def is_valid(self):
    """Vector of per-bin validity, same gates as the reference."""
    ok = (self.S >= MOMENT_MIN_ESS) & (self.S_in >= self.min_in_bin_ess) \
         & (self.x_std() >= MOMENT_MIN_XSTD)
    return ok & (self.dens[:, 1:-1] >= MOMENT_MIN_BUCKET_ESS).all(axis=1)

  def fit(self, friction_factor):
    """Batched fit of every bin. Returns (slopes, frictions, ok) arrays; ok False
    where the reference per-bin fit would return None (no evidence, degenerate
    eigenvector, or NaN). np.linalg.eigh is a gufunc, so the (n,3,3) stack goes
    through LAPACK in one call."""
    ok = self.S > 0.0
    ok &= np.isfinite(self.M.reshape(self.n, 9)).all(axis=1)
    m_safe = np.where(ok[:, None, None], self.M, np.eye(3))
    try:
      _, vecs = np.linalg.eigh(m_safe)
      v = vecs[:, :, 0]
    except np.linalg.LinAlgError:
      # a batched eigh fails as a unit; retry bins one at a time like the reference
      v = np.zeros((self.n, 3))
      for i in range(self.n):
        if ok[i]:
          try:
            v[i] = np.linalg.eigh(m_safe[i])[1][:, 0]
          except np.linalg.LinAlgError:
            ok[i] = False
    identifiable = np.abs(v[:, 2]) >= 1e-12
    ok &= identifiable
    slope = -v[:, 0] / np.where(identifiable, v[:, 2], 1.0)
    m = self.M / np.maximum(self.S, 1e-12)[:, None, None]
    e_x, e_y = m[:, 0, 1], m[:, 1, 2]
    e_xx, e_xy, e_yy = m[:, 0, 0], m[:, 0, 2], m[:, 2, 2]
    # project onto the direction perpendicular to the fit, i.e. upstream's slope2rot
    a = -np.sqrt(slope ** 2 / (slope ** 2 + 1.0))
    b = np.sqrt(1.0 / (slope ** 2 + 1.0))
    e_sp = a * e_x + b * e_y
    e_sp2 = a * a * e_xx + 2.0 * a * b * e_xy + b * b * e_yy
    friction = np.sqrt(np.maximum(e_sp2 - e_sp * e_sp, 0.0)) * friction_factor
    ok &= ~np.isnan(slope) & ~np.isnan(friction)
    return slope, friction, ok

  def reset_bin(self, i):
    self.M[i] = 0.0
    self.S[i] = 0.0
    self.S_in[i] = 0.0
    self.dens[i] = 0.0

  def to_cache(self, i):
    """Flat row for the lateralTorqueParameters cache, identical layout to the
    reference so device caches decode with either implementation."""
    mi = self.M[i]
    return [float(mi[0, 0]), float(mi[0, 1]), float(mi[0, 2]),
            float(mi[1, 1]), float(mi[1, 2]), float(mi[2, 2]),
            float(self.S[i]), float(self.S_in[i])] + [float(d) for d in self.dens[i]]

  def load_cache(self, i, row):
    row = list(row)
    # Width is derived from the bucket count, so a change to STEER_BUCKET_BOUNDS
    # (or to the row layout) invalidates old caches instead of misreading them.
    if len(row) != 8 + self.n_buckets:
      return False
    if not all(math.isfinite(val) for val in row):
      return False
    m00, m01, m02, m11, m12, m22, s, s_in = row[:8]
    if s <= 0.0 or s > self.ess_cap * 1.01:
      return False
    if s_in < 0.0 or s_in > s * 1.01:
      return False
    self.M[i] = np.array([[m00, m01, m02], [m01, m11, m12], [m02, m12, m22]])
    self.S[i] = float(s)
    self.S_in[i] = float(s_in)
    self.dens[i] = np.asarray(row[8:], dtype=float)
    return True


class TorqueEstimatorExt:
  """SP extension mixed into TorqueEstimator via multiple inheritance.

  Adds per-speed-bin learning on top of upstream's single-value torqued.
  Gated by SpeedDependentTorqueToggle + EnforceTorqueControl (both offroad-only).

  Data flow:
    1. torqued calls _on_torque_point() for each quality-filtered sample → routed to speed bin
    2. _estimate_params_speed_binned() runs independent SVD fit per bin (same algo as upstream)
    3. Per-bin validity uses upstream's is_valid() — requires sufficient steer-range coverage
    4. _extend_msg() writes per-bin values to cereal; invalid bins fall back to seed/global values
    5. The lateral controller interpolates latAccelFactor and friction by speed each frame

  Bin configuration:
    - Cars with a speed_dependent.toml entry use per-car bin centers (and derived bounds)
    - Cars without an entry use DEFAULT_SPEED_BIN_BOUNDS and seed all bins with global offline values
  """

  def __init__(self, CP: car.CarParams):
    self.CP = CP
    self._params = Params()
    self.frame = -1

    self.enforce_torque_control_toggle = self._params.get_bool("EnforceTorqueControl")  # only during init
    self.use_params = self.CP.brand in ALLOWED_CARS and self.CP.lateralTuning.which() == 'torque'
    self.use_live_torque_params = self._params.get_bool("LiveTorqueParamsToggle")
    self.custom_torque_params = self._params.get_bool("CustomTorqueParams")
    self.torque_override_enabled = self._params.get_bool("TorqueParamsOverrideEnabled")
    # Not restricted by ALLOWED_CARS brand list. Requires EnforceTorqueControl:
    # the speed-dep settings live behind the Enforce-gated torque customization
    # panel, so the feature must not run while its controls are unreachable.
    self.speed_binned = (self.CP.lateralTuning.which() == 'torque'
                         and self.enforce_torque_control_toggle
                         and self._params.get_bool("SpeedDependentTorqueToggle"))
    # Experimental estimator swap: same bins and same cereal output, but each bin
    # keeps a running moment matrix instead of a point store. Strictly a sub-mode
    # of speed-dep, so it cannot arm on its own.
    self.moment_learner = (self.speed_binned
                           and self._params.get_bool("SpeedDependentTorqueMomentToggle"))
    # Defaults — overwritten by TorqueEstimator.__init__ before initialize_custom_params runs
    self.min_bucket_points = RELAXED_MIN_BUCKET_POINTS
    self.factor_sanity = 0.0
    self.friction_sanity = 0.0
    self.offline_latAccelFactor = 0.0
    self.offline_friction = 0.0

  def initialize_custom_params(self, decimated=False):
    self.update_use_params()

    if self.enforce_torque_control_toggle:
      if self._params.get_bool("LiveTorqueParamsRelaxedToggle"):
        self.min_bucket_points = (RELAXED_MIN_BUCKET_POINTS / (10 if decimated else 1)).tolist()
        self.factor_sanity = 0.5 if decimated else 1.0
        self.friction_sanity = 0.8 if decimated else 1.0

      if self._params.get_bool("CustomTorqueParams"):
        self.offline_latAccelFactor = float(self._params.get("TorqueParamsOverrideLatAccelFactor", return_default=True))
        self.offline_friction = float(self._params.get("TorqueParamsOverrideFriction", return_default=True))

    # Init speed bins and restore cached values before first get_msg
    if self.speed_binned:
      self._post_reset()
      self._restore_ext_cache()

  def _update_params(self):
    if self.frame % int(PARAMS_UPDATE_PERIOD / DT_MDL) == 0:
      self.use_live_torque_params = self._params.get_bool("LiveTorqueParamsToggle")
      self.custom_torque_params = self._params.get_bool("CustomTorqueParams")
      self.torque_override_enabled = self._params.get_bool("TorqueParamsOverrideEnabled")

  def update_use_params(self):
    self._update_params()

    if self.enforce_torque_control_toggle:
      if self.custom_torque_params and self.torque_override_enabled:
        self.use_params = False
      else:
        self.use_params = self.use_live_torque_params

    self.frame += 1

  # --- Speed-binned learning hooks (called from TorqueEstimator) ---

  @staticmethod
  def _centers_to_bounds(centers, lower_edge=None):
    """Derive bin bounds from centers using midpoints between consecutive centers.
    First bin starts at lower_edge (default: the default lower edge, 5 m/s), last bin ends at default upper edge (40 m/s)."""
    if lower_edge is None:
      lower_edge = DEFAULT_SPEED_BIN_BOUNDS[0][0]
    bounds = []
    for i, c in enumerate(centers):
      lo = lower_edge if i == 0 else (centers[i - 1] + c) / 2
      hi = DEFAULT_SPEED_BIN_BOUNDS[-1][1] if i == len(centers) - 1 else (c + centers[i + 1]) / 2
      bounds.append((lo, hi))
    return bounds

  def _post_reset(self):
    """Initializes per-speed-bin buckets and filters. Must run after factor_sanity/offline values are set."""
    if not self.speed_binned:
      return

    from openpilot.selfdrive.locationd.torqued import TorqueBuckets, STEER_BUCKET_BOUNDS, \
      POINTS_PER_BUCKET, MIN_FILTER_DECAY
    from opendbc.sunnypilot.car.interfaces import get_speed_dep_config

    cfg = get_speed_dep_config().get(self.CP.carFingerprint, {})

    if 'speed_bp' in cfg:
      self.speed_bin_centers = list(cfg['speed_bp'])
      self.speed_bin_bounds = self._centers_to_bounds(self.speed_bin_centers)
    elif self.moment_learner:
      # Grid density is an estimator property: the moment store affords the fine
      # 5-mph grid, the point store does not, so each mode carries its own
      # default. The centers mismatch also makes cross-mode caches self-reject.
      self.speed_bin_centers = list(MOMENT_SPEED_BIN_CENTERS)
      self.speed_bin_bounds = self._centers_to_bounds(self.speed_bin_centers, MOMENT_MIN_SPEED)
    else:
      self.speed_bin_bounds = list(DEFAULT_SPEED_BIN_BOUNDS)
      self.speed_bin_centers = list(DEFAULT_SPEED_BIN_CENTERS)

    n_bins = len(self.speed_bin_bounds)

    # Exactly one store is authoritative; the other stays empty so a stray index
    # is a no-op rather than a silently half-fed learner.
    if self.moment_learner:
      self.speed_bin_points = []
      self.moment_bank = SpeedBinMomentBank(self.speed_bin_centers, self.speed_bin_bounds, STEER_BUCKET_BOUNDS)
    else:
      self.speed_bin_points = [self._make_speed_bin_bucket(TorqueBuckets, STEER_BUCKET_BOUNDS, POINTS_PER_BUCKET) for _ in range(n_bins)]
      self.moment_bank = None
    self._speed_bin_last_len = [0] * n_bins
    self._speed_bin_last_valid = [False] * n_bins

    # Seed values: from TOML if configured, otherwise global offline values for all bins
    ref_lafs = cfg.get('laf_bp', [self.offline_latAccelFactor] * n_bins)
    ref_frictions = cfg.get('friction_bp', [self.offline_friction] * n_bins)
    self.speed_bin_decays = [float(MIN_FILTER_DECAY)] * n_bins
    self.speed_bin_filtered = [
      {'latAccelFactor': FirstOrderFilter(ref_lafs[i], self.speed_bin_decays[i], DT_MDL),
       'frictionCoefficient': FirstOrderFilter(ref_frictions[i], self.speed_bin_decays[i], DT_MDL)}
      for i in range(n_bins)
    ]
    # SVD results get clipped to ±sanity% of seeds to prevent runaway learning
    self.speed_bin_lat_accel_factor_bounds = [
      ((1.0 - self.factor_sanity) * factor, (1.0 + self.factor_sanity) * factor)
      for factor in ref_lafs
    ]
    self.speed_bin_friction_bounds = [
      ((1.0 - self.friction_sanity) * f, (1.0 + self.friction_sanity) * f)
      for f in ref_frictions
    ]

  def _make_speed_bin_bucket(self, TorqueBuckets, STEER_BUCKET_BOUNDS, POINTS_PER_BUCKET):
    """Create a single speed-bin TorqueBuckets instance.
    Per-bucket minimums are scaled down from the global learner since each
    speed bin sees a fraction of the total data."""
    scaled_min = np.maximum(np.asarray(self.min_bucket_points) // len(self.speed_bin_bounds), 1)
    return TorqueBuckets(x_bounds=STEER_BUCKET_BOUNDS,
                         min_points=scaled_min,
                         min_points_total=int(scaled_min.sum()),
                         points_per_bucket=POINTS_PER_BUCKET,
                         rowsize=3)

  def _on_torque_point(self, steer, lateral_acc, vego):
    """Called from handle_log. Routes quality-filtered points to speed bins.

    Hard bin assignment for the point-store learner. The moment learner instead
    feeds every nearby bin with a Gaussian speed weight, so a bin is informed by
    its neighbours rather than starving until its own range is driven — the whole
    reason the top bin can report anything at all."""
    if not self.speed_binned:
      return
    if self.moment_learner:
      self.moment_bank.add(steer, lateral_acc, vego)
      return
    for i, (lo, hi) in enumerate(self.speed_bin_bounds):
      if lo <= vego < hi:
        self.speed_bin_points[i].add_point(steer, lateral_acc)
        break

  def _restore_ext_cache(self, cache_ltp=None):
    """Restores per-bin filter values and points from cache.
    Reads from Params when cache_ltp is not provided; that path also requires the
    global learner's restore key to match (same car, offline baseline, and learner
    version), so the speed bins live and die with the global cache. Passing
    cache_ltp directly bypasses the key gate (test seam)."""
    if not self.speed_binned:
      return
    try:
      from openpilot.selfdrive.locationd.torqued import MIN_FILTER_DECAY, VERSION
      if cache_ltp is None:
        cache = self._params.get("LiveTorqueParameters")
        if not cache:
          return
        with log.Event.from_bytes(cache) as evt:
          cache_ltp = evt.lateralTorqueParameters
        params_cache = self._params.get("CarParamsPrevRoute")
        if params_cache is None:
          cloudlog.info("speed-dep: no previous CarParams, restarting learning")
          return
        with car.CarParams.from_bytes(params_cache) as cache_CP:
          if self.get_restore_key(cache_CP, cache_ltp.version) != self.get_restore_key(self.CP, VERSION):
            cloudlog.info("speed-dep: cache from different car or version, restarting learning")
            return
      n_bins = len(self.speed_bin_bounds)
      # Map cached nodes onto today's by center; a cache that does not fit the
      # node list (see _cache_node_map) restarts learning
      cached_centers = list(cache_ltp.speedBinCenters)
      node_map = self._cache_node_map(cached_centers)
      if node_map is None:
        cloudlog.info("speed-dep: config changed, restarting learning")
        return
      n_cached = len(node_map)
      if n_cached != n_bins:
        cloudlog.info(f"speed-dep: loading {n_cached} cached nodes into {n_bins}, the others start at the seed")
      if (len(cache_ltp.speedBinLatAccelFactors) == n_cached and
          len(cache_ltp.speedBinFrictions) == n_cached):
        loaded = []
        for j, i in enumerate(node_map):
          laf, fric = cache_ltp.speedBinLatAccelFactors[j], cache_ltp.speedBinFrictions[j]
          # A non-finite value would be published as learned and turn the
          # controller's integrator NaN. The device never writes one, but a
          # hand-made cache could: that node keeps its seed and relearns.
          if not (math.isfinite(laf) and math.isfinite(fric)):
            cloudlog.warning(f"speed-dep: cached node {j} not finite, relearning it")
            continue
          self.speed_bin_filtered[i]['latAccelFactor'].x = laf
          self.speed_bin_filtered[i]['frictionCoefficient'].x = fric
          loaded.append((j, i))
        # the cache may hold low-node values from before the 15 mph node moved
        self._clamp_low_nodes()
        if len(cache_ltp.speedBinPoints) == n_cached:
          for j, i in loaded:
            rows = cache_ltp.speedBinPoints[j]
            # Point rows are [steer, latAccel] pairs; a moment cache is a single
            # wider row. A cache written by the other mode (or an older row
            # layout — load_cache checks the exact width) is silently dropped
            # and the bin relearns from the restored seed.
            if self.moment_learner:
              if len(rows) == 1 and len(rows[0]) > 2:
                self.moment_bank.load_cache(i, rows[0])
            elif all(len(r) == 2 for r in rows):
              self.speed_bin_points[i].load_points(rows)
        # self.decay doesn't exist yet at init time (set by upstream reset()), fallback is intentional
        self.speed_bin_decays = [getattr(self, 'decay', MIN_FILTER_DECAY)] * n_bins
        cloudlog.info("restored speed-bin torque params from cache")
    except Exception:
      cloudlog.exception("speed-dep: failed to restore cache")

  def _cache_node_map(self, cached_centers):
    """Configured node index for each cached node, or None when the cache must not load.

    The same node list loads one to one. The moment learner also loads a cache
    whose every node is one of today's nodes, so adding nodes to the grid (the
    5 and 10 mph nodes, 2026-12) keeps what the others learned: each cached node
    goes to the node with the same center and the added nodes start at the seed.
    A moment row holds only its own node's state, so it loads unchanged. The
    point store keeps the strict rule."""
    n_bins = len(self.speed_bin_centers)
    if len(cached_centers) == n_bins and np.allclose(cached_centers, self.speed_bin_centers, atol=0.01):
      return list(range(n_bins))
    if not self.moment_learner or not cached_centers:
      return None
    node_map = []
    for c in cached_centers:
      hits = np.flatnonzero(np.isclose(self.speed_bin_centers, c, atol=0.01))
      if len(hits) != 1:
        return None
      node_map.append(int(hits[0]))
    # strictly increasing: same order, and no configured node takes two cached rows
    if any(b <= a for a, b in zip(node_map[:-1], node_map[1:], strict=True)):
      return None
    return node_map

  def _estimate_params_moment(self):
    """Fit each bin straight from its moment matrix.

    Long-horizon smoothing happens in the data domain via the ESS window, but the
    output still goes through the bin's FirstOrderFilter with a short dedicated
    decay (~5 s wall-clock at the 4 Hz estimate cadence): it ramps the transition
    when a bin first validates or re-validates instead of stepping the live
    steering gain between two 250 ms messages, and it keeps any single degenerate
    fit from being applied whole. The filter is also fed while the bin is not yet
    valid, so by the time the valid flag flips the filtered value has already
    converged near the fit and the fallback→learned switch is seamless.

    latAccelFactor is additionally floored: it is a divisor in the controller,
    and the relaxed sanity window's lower clip bound is 0.0. Nodes below 15 mph
    also take the low-node bounds (see _finish_low_nodes)."""
    from openpilot.selfdrive.locationd.torqued import FRICTION_FACTOR

    bank = self.moment_bank
    valid_all = bank.is_valid()
    slopes, frictions, fit_ok = bank.fit(FRICTION_FACTOR)
    limits = self._low_node_limits()
    results = []
    for i in range(bank.n):
      if not fit_ok[i]:
        if valid_all[i]:
          # Ill-conditioned despite enough evidence: drop this bin's history and rebuild.
          cloudlog.warning(f"speed-dep moment: bin {i} not identifiable with valid weight, resetting bin")
          bank.reset_bin(i)
        self._speed_bin_last_valid[i] = False
        results.append((i, False))
        continue

      valid = bool(valid_all[i])
      (factor_lo, factor_hi), (fric_lo, fric_hi) = self._node_windows(i, limits)
      for key, value, lo, hi in (('latAccelFactor', float(slopes[i]), factor_lo, factor_hi),
                                 ('frictionCoefficient', float(frictions[i]), fric_lo, fric_hi)):
        self.speed_bin_filtered[i][key].update_alpha(MOMENT_FILTER_DECAY)
        self.speed_bin_filtered[i][key].update(float(np.clip(value, lo, hi)))
      self._speed_bin_last_valid[i] = valid
      results.append((i, valid))
    return self._finish_low_nodes(results)

  def _low_node_indices(self):
    """(index of the 15 mph node, indices of the nodes below it), or (None, [])
    for a grid without a 15 mph node (the point-mode default), which gets no
    low-node bounds."""
    centers = self.speed_bin_centers
    ref = next((j for j, c in enumerate(centers) if abs(c - LOW_NODE_REF_SPEED) <= 0.01), None)
    if ref is None:
      return None, []
    return ref, [i for i, c in enumerate(centers) if c < centers[ref]]

  def _low_node_limits(self):
    """{node below 15 mph: (latAccelFactor low, high, friction high)} against the
    15 mph node's applied (filtered) values as they stand now.

    The reference is the 15 mph node's applied value, valid or not: it exists
    from the first estimate (the seed until that node has data), it is what the
    node publishes once valid, and it does not come from the nodes it bounds.
    The latAccelFactor stays within [LOW_NODE_MIN_LAF_RATIO, LOW_NODE_MAX_LAF_RATIO]
    of it, the friction at or under it (the low-speed friction fit measures
    mostly road-roll scatter). A non-finite reference bounds nothing."""
    ref, low = self._low_node_indices()
    if ref is None:
      return {}
    ref_laf = float(self.speed_bin_filtered[ref]['latAccelFactor'].x)
    ref_fric = float(self.speed_bin_filtered[ref]['frictionCoefficient'].x)
    laf_lo, laf_hi = -math.inf, math.inf
    if math.isfinite(ref_laf) and ref_laf > 0.0:
      laf_lo, laf_hi = LOW_NODE_MIN_LAF_RATIO * ref_laf, LOW_NODE_MAX_LAF_RATIO * ref_laf
    fric_hi = ref_fric if math.isfinite(ref_fric) else math.inf
    return dict.fromkeys(low, (laf_lo, laf_hi, fric_hi))

  @staticmethod
  def _narrow(lo, hi, b_lo, b_hi):
    """[lo, hi] narrowed to [b_lo, b_hi]. The window wins where they do not
    overlap, so the result never leaves it and never inverts."""
    lo2 = max(lo, min(b_lo, hi))
    return lo2, min(hi, max(b_hi, lo2))

  def _node_windows(self, i, limits):
    """The node's clip windows (latAccelFactor, friction): the sanity window,
    in moment mode the latAccelFactor floor, and for a node below 15 mph the
    low-node limits."""
    factor_lo, factor_hi = self.speed_bin_lat_accel_factor_bounds[i]
    fric_lo, fric_hi = self.speed_bin_friction_bounds[i]
    if self.moment_learner:
      factor_lo = max(factor_lo, MOMENT_MIN_LAT_ACCEL_FACTOR)
      factor_hi = max(factor_hi, factor_lo)
    if i in limits:
      b_lo, b_hi, b_fric = limits[i]
      factor_lo, factor_hi = self._narrow(factor_lo, factor_hi, b_lo, b_hi)
      fric_lo, fric_hi = self._narrow(fric_lo, fric_hi, -math.inf, b_fric)
    return (factor_lo, factor_hi), (fric_lo, fric_hi)

  def _clamp_low_nodes(self):
    """Clamp the low nodes' filter state into their windows against the 15 mph
    node's values as they stand now. The fit clip alone is not enough: it uses
    the reference from before the pass, and both filters lag, so the published
    ratio could sit under the bound for seconds."""
    limits = self._low_node_limits()
    for i in limits:
      for key, (lo, hi) in zip(('latAccelFactor', 'frictionCoefficient'), self._node_windows(i, limits), strict=True):
        f = self.speed_bin_filtered[i][key]
        f.x = float(np.clip(f.x, lo, hi))

  def _finish_low_nodes(self, results):
    """End of an estimate pass: clamp the low nodes against this pass's 15 mph
    values, and publish a low node as valid only while the 15 mph node is valid
    too. Without that, low nodes learned alone would be the only learned nodes,
    and the controller's nearest-learned rule would apply them at every speed."""
    ref, low = self._low_node_indices()
    if ref is None:
      return results
    self._clamp_low_nodes()
    ref_valid = dict(results)[ref]
    return [(i, valid and (ref_valid or i not in low)) for i, valid in results]

  def _estimate_params_speed_binned(self):
    """Run independent SVD fit per speed bin. Resets bin on NaN with valid data."""
    if self.moment_learner:
      return self._estimate_params_moment()

    from openpilot.selfdrive.locationd.torqued import TorqueBuckets, STEER_BUCKET_BOUNDS, \
      POINTS_PER_BUCKET, FRICTION_FACTOR, FIT_POINTS_TOTAL, slope2rot, MIN_FILTER_DECAY, MAX_FILTER_DECAY

    limits = self._low_node_limits()
    results = []
    for i, bucket in enumerate(self.speed_bin_points):
      if not bucket.is_calculable():
        results.append((i, False))
        continue

      # Skip bins with no new data since last fit
      cur_len = len(bucket)
      if cur_len == self._speed_bin_last_len[i]:
        results.append((i, self._speed_bin_last_valid[i]))
        continue

      # Same total least squares SVD as upstream's estimate_params()
      points = bucket.get_points(FIT_POINTS_TOTAL)
      try:
        _, _, v = np.linalg.svd(points, full_matrices=False)
        slope, offset = -v.T[0:2, 2] / v.T[2, 2]  # slope = latAccelFactor
        _, spread = np.matmul(points[:, [0, 2]], slope2rot(slope)).T
        friction_coeff = np.std(spread) * FRICTION_FACTOR
        if not any(np.isnan(val) for val in [slope, friction_coeff]):
          (factor_lo, factor_hi), (fric_lo, fric_hi) = self._node_windows(i, limits)
          self.speed_bin_decays[i] = min(self.speed_bin_decays[i] + DT_MDL, MAX_FILTER_DECAY)  # slow down filter over time
          self.speed_bin_filtered[i]['latAccelFactor'].update(np.clip(slope, factor_lo, factor_hi))
          self.speed_bin_filtered[i]['latAccelFactor'].update_alpha(self.speed_bin_decays[i])
          self.speed_bin_filtered[i]['frictionCoefficient'].update(np.clip(friction_coeff, fric_lo, fric_hi))
          self.speed_bin_filtered[i]['frictionCoefficient'].update_alpha(self.speed_bin_decays[i])
          self._speed_bin_last_len[i] = cur_len
          self._speed_bin_last_valid[i] = bucket.is_valid()
          results.append((i, self._speed_bin_last_valid[i]))
          continue
      except np.linalg.LinAlgError:
        pass

      # NaN with valid data = poisoned bucket, reset to recover
      if bucket.is_valid():
        cloudlog.warning(f"speed-dep: bin {i} produced NaN with valid data, resetting bin")
        self.speed_bin_points[i] = self._make_speed_bin_bucket(TorqueBuckets, STEER_BUCKET_BOUNDS, POINTS_PER_BUCKET)
        self.speed_bin_decays[i] = MIN_FILTER_DECAY
        self._speed_bin_last_len[i] = 0
      self._speed_bin_last_valid[i] = False
      results.append((i, False))
    return self._finish_low_nodes(results)

  def _extend_msg(self, ltp, with_points):
    """Appends per-bin values to the cereal msg. with_points=True on cache writes (every 60s)."""
    if not self.speed_binned:
      return
    bin_results = self._estimate_params_speed_binned()
    n_bins = len(self.speed_bin_bounds)

    lat_factors, frictions, valid_flags = [], [], []
    bin_points = [] if with_points else None
    for i in range(n_bins):
      lat_factors.append(float(self.speed_bin_filtered[i]['latAccelFactor'].x))
      frictions.append(float(self.speed_bin_filtered[i]['frictionCoefficient'].x))
      _, valid = bin_results[i]
      valid_flags.append(valid)
      if with_points:
        # speedBinPoints is List(List(List(Float32))): per bin, a list of rows.
        # The point store writes N rows of [steer, latAccel]; the moment learner
        # writes a single MOMENT_CACHE_ROW-wide row, which is how restore tells
        # the two cache formats apart.
        bin_points.append([self.moment_bank.to_cache(i)] if self.moment_learner
                          else self.speed_bin_points[i].get_points()[:, [0, 2]].tolist())

    ltp.speedBinCenters = self.speed_bin_centers
    ltp.speedBinLatAccelFactors = lat_factors
    ltp.speedBinFrictions = frictions
    ltp.speedBinValid = valid_flags
    if with_points:
      ltp.speedBinPoints = bin_points
