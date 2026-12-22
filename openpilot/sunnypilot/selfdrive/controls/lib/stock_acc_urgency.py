"""
Controller 4 (HyundaiStockLikeAcc = 3): urgent braking. The planner side: the urgency u (0 to 1) and the hardest planned braking that lowers the request.

Why: the driving model plans a hard stop (a red light, the last car of a queue, a lead that brakes hard) about 0.3 s before the car's
own cruise law asks for more than a light brake, and the law's request then follows the lead at the table's jerk limits. The model's plan
says how HARD the braking will be. This rule reads the model's hardest planned braking in the next 3.5 s and, when it is hard enough,
(1) lowers the planner's request toward the model's own hardest braking of the next 2 s and (2) lets the car controller (law.py,
StockAccParams.urgent) ramp the request down faster. The pieces are a spectrum (u), not a switch: u = 0 changes nothing, and a small u
changes little.

The algorithm and the numbers come from the study of 2026-12-19 (untracked/stockacc_build/urgent/DESIGN.md, set "balanced_strict" of
variants_final.json; urg.py there is the reference, test_stock_acc_urgency.py compares this file with it on every model frame of the
Crumbly Cheddar drives). Every planner frame (20 Hz):

  1. hardness  s = max over the plan points T = 0.5 ... 3.5 s of ( -accel(T) - LAM * (T - 0.5) ), in m/s^2. The model's plan has points at
     T = 10 s * (i / 32)^2, so the points that count are i = 8 ... 18, i.e. T = 0.625 ... 3.164 s (the next point after is 3.516 s: outside).
     A hard stop planned in 1.5 s counts more than the same one in 3 s; nothing later counts. The plan before 0.5 s is the car's own motion.
  2. persistence  s_f = the lower of s of this frame and of the last N_ATT - 1 frames (0.1 s for 2): one glitch frame cannot raise it, and
     when the plan relaxes s_f falls at once (instant release). The first frame after a reset has no earlier frame: s_f = -inf (no urgency).
  3. plan urgency  u_plan = clip((s_f - S0) / (S1 - S0), 0, 1): 0 below 1.6 m/s^2, 1 from 3.0 m/s^2, linear between.
  4. radar confirmation  c, a factor between C_LO and 1. With a lead within LEAD_MAX: c = C_LO + (1 - C_LO) * clip((need - R0) / (R1 - R0), 0, 1),
     need = the constant deceleration that stops the car where the lead stops (the lead's own deceleration at least A_L_MIN, only while it
     brakes) or that takes out its closing speed within the gap (D0 margin). A steady lead (the plan is hard, the lead does not brake): C_LO.
     No lead (or farther than LEAD_MAX): C_NOLEAD.
  5. u = u_plan * c.
  6. the request  a = the planner's own request (the lowest of its candidates: the cruise law and, after its onset, the gated model request),
     then a = a + u * min(hard2 - a, 0), where hard2 = the hardest planned accel of the plan points T <= TAU1 (2.0 s). u = 0: nothing
     changes (the request is not even touched); u = 1: the request is hard2 when that is lower. The rule never raises the request.
     (Anchored on the planner's own request, not on the model's request da: da would cut the request to da at once for any u > 0.)

The rule needs no gate. The car controller's soft stop still floors the request after this (law.py: item 4). Nothing here talks to the
car: the lowered request is the planner's request (CarControl.actuators.accel), and u goes out as LongitudinalPlanSP.urgency ->
CarControlSP.urgency (controlsd_ext.py, 0 when the planner message is old), where law.py makes the fall of the request faster
(StockAccParams.urgent_jl, at most 4.0 m/s^3).

After the rule: StockAccUrgentRelease holds the lowered request for a moment and then lets it rise slowly, because u flickers (21 of 26
returns on the logged drives came within 0.3 s) and each flicker was a dip: brake, let go, brake again. It only delays the let-go: its
output is never above its input, and u goes out unchanged. Its own switch is the key "urgent_release" (params.urgent_release_from_tune).

Constants are code constants (no live tune of the numbers). The one switch is the key "urgent" of the live tune HyundaiStockAccTune
({"urgent": false} = off; read at start, see params.urgent_from_tune). Pure Python; no imports but math, so the tests and the replay
scripts can use it alone.
"""
import math

IDX_N = 33
# the model's time grid, ModelConstants.T_IDXS = 10 s * (i / 32)^2 (compared with ModelConstants in the tests)
T_IDXS = tuple(10.0 * ((i / 32) ** 2) for i in range(IDX_N))

T_LO = 0.5       # s, plan points from here ...
T_HI = 3.5       # s, ... to here count for the hardness
LAM = 0.15       # (m/s^2) per s: the discount of the hardness for a stop that is planned later than T_LO
N_ATT = 2        # frames (0.05 s each): s_f is the lowest hardness of this many frames in a row
S0 = 1.6         # m/s^2: u_plan = 0 at or below this hardness
S1 = 3.0         # m/s^2: u_plan = 1 at or above this hardness
C_LO = 0.3       # the radar confirmation of a lead that is steady (need <= R0)
R0 = 0.5         # m/s^2: the lead's need at which the confirmation starts to rise ...
R1 = 1.5         # m/s^2: ... and where it is 1
C_NOLEAD = 0.6   # the confirmation without a lead (or one farther than LEAD_MAX)
LEAD_MAX = 160.0  # m: a lead farther than this does not confirm (the radar's lead range)
D0 = 4.0         # m, the standstill gap that the radar need counts with
A_L_MIN = 1.0    # m/s^2, the least deceleration that the stopping lead is assumed to have
A_L_BRAKING = 0.3  # m/s^2: the lead counts as braking above this deceleration
A_L_MAX = 8.0    # m/s^2: the lead's deceleration counts up to this
TAU1 = 2.0       # s: the request reaches toward the hardest planned acceleration within this time
GAIN = 1.0       # the request uses GAIN * (hardest planned accel within TAU1)
RELEASE_HOLD_S = 0.3  # s: the lowered request is held this long after its lowest value (it covers 21 of the 26 measured returns)
RELEASE_RATE = 1.0    # m/s^3: then the request rises at most this fast (the user's limit for the curve speed rule)
RELEASE_V_MIN = 4.0   # m/s: no hold below this speed (it must not reach the end of a stop)
RELEASE_A_MIN = -3.5  # m/s^2: the held value stops here (ACCEL_MIN, the planner's own clip): braking that is never sent must not lengthen the hold
EPS = 1e-9       # the grid comparison of the reference (urg.py IDX)

HARD_IDX = tuple(i for i, t in enumerate(T_IDXS) if T_LO - EPS <= t <= T_HI + EPS)
# (index, discount) pairs of the hardness
HARD_TERMS = tuple((i, LAM * (T_IDXS[i] - T_LO)) for i in HARD_IDX)
BOUND_IDX = tuple(i for i, t in enumerate(T_IDXS) if 0.0 - EPS <= t <= TAU1 + EPS)
USED_IDX = tuple(sorted(set(HARD_IDX) | set(BOUND_IDX)))


def hardness(plan_a) -> float:
  """s: the hardest planned braking in m/s^2 (positive = braking), later braking discounted. plan_a: the 33 plan accelerations"""
  s = -math.inf
  for i, disc in HARD_TERMS:
    x = -plan_a[i] - disc
    if x > s:
      s = x
  return s


def plan_urgency(s_f: float) -> float:
  return min(max((s_f - S0) / (S1 - S0), 0.0), 1.0)


def radar_need(v: float, d: float, vrel: float, vlead: float, alead: float) -> float:
  """m/s^2: the constant braking that stops the car behind the lead where the lead stops (its deceleration, at least A_L_MIN, while it
  brakes), or that takes out the closing speed within the gap. For a lead that is present."""
  vlead = max(vlead, 0.0)
  al = min(max(-alead, 0.0), A_L_MAX)
  need_stop = 0.0
  if al > A_L_BRAKING:
    ls = vlead * vlead / (2.0 * max(al, A_L_MIN))
    need_stop = v * v / (2.0 * max(d + ls - D0, 1.0))
  cl = max(-vrel, 0.0)
  need_cl = cl * cl / (2.0 * max(d - D0, 1.0))
  return max(need_stop, need_cl)


def confirmation(present: bool, d: float, need: float) -> float:
  """c: the factor of the radar confirmation; present and d: the radar's lead one"""
  if present and d < LEAD_MAX:
    return C_LO + (1.0 - C_LO) * min(max((need - R0) / (R1 - R0), 0.0), 1.0)
  return C_NOLEAD


def hard2_of(plan_a) -> float:
  """the hardest planned accel of the plan points T <= TAU1 (the lowest value; the plan point at T = 0 is the car's own acceleration)"""
  cap = math.inf
  for i in BOUND_IDX:
    if plan_a[i] < cap:
      cap = plan_a[i]
  return GAIN * cap


def lower_request(a: float, hard2: float, u: float) -> float:
  """the planner's request a lowered toward hard2 by the urgency u: a + u * min(hard2 - a, 0). u <= 0 (or no hard2): a itself."""
  if not u > 0.0 or not hard2 < a:
    return a
  return a + u * (hard2 - a)


class StockAccUrgency:
  """Call update() once per planner frame while controller 4 runs, reset() when it does not (not engaged). Allocation: one list per call."""

  def __init__(self):
    self.reset()

  def reset(self) -> None:
    self._prev = []  # the last N_ATT - 1 hardness values
    self.s = 0.0
    self.s_f = 0.0
    self.u = 0.0
    self.conf = 0.0
    self.hard2 = math.inf

  def update(self, plan_a, v_ego: float, present: bool, d_rel: float, v_rel: float, v_lead: float, a_lead: float) -> tuple[float, float]:
    """plan_a: modelV2.acceleration.x (33 values), v_ego: carState.vEgo, the rest radarState.leadOne
    (present, dRel, vRel, vLead, aLeadK). Returns (u, hard2): feed them to lower_request(). A plan that is not usable (not 33 values, not
    finite at the points that are used) gives (0, inf) and clears the history.
    A lead with a non-finite value counts as a lead with no need (the confirmation floor)."""
    plan = list(plan_a)
    if len(plan) != IDX_N:
      return self._off()
    for i in USED_IDX:
      if not math.isfinite(plan[i]):
        return self._off()
    s = hardness(plan)
    s_f = s
    for p in self._prev:
      if p < s_f:
        s_f = p
    if len(self._prev) < N_ATT - 1:
      s_f = -math.inf  # the first frame after a reset (engagement): nothing confirms it yet
    self._prev.append(s)
    if len(self._prev) > N_ATT - 1:
      del self._prev[0]
    u_plan = plan_urgency(s_f)
    if u_plan > 0.0:
      present = bool(present)
      v = float(v_ego)
      if present and not all(math.isfinite(x) for x in (d_rel, v_rel, v_lead, a_lead)):
        need = 0.0
        d = 0.0
      elif present and math.isfinite(v):
        need = radar_need(v, d_rel, v_rel, v_lead, a_lead)
        d = d_rel
      else:
        need = 0.0
        d = d_rel if present and math.isfinite(d_rel) else 0.0
      c = confirmation(present, d, need)
      u = u_plan * c
    else:
      c = 0.0
      u = 0.0
    self.s, self.s_f, self.conf, self.u = s, s_f, c, u
    self.hard2 = hard2_of(plan) if u > 0.0 else math.inf
    return self.u, self.hard2

  def _off(self) -> tuple[float, float]:
    self.reset()
    return 0.0, math.inf


class StockAccUrgentRelease:
  """Holds the request that the urgent rule has lowered for RELEASE_HOLD_S, then lets it rise at most RELEASE_RATE until it has caught up with
  the planner's own request. Call update() once per planner frame after lower_request(), reset() where the urgent rule is reset."""

  def __init__(self, dt: float = 0.05):
    self.dt = dt
    self.hold_frames = round(RELEASE_HOLD_S / dt)
    self.reset()

  def reset(self) -> None:
    self.held = None  # the request that the output may not exceed, None = not at work
    self.n = 0        # frames left of the hold

  def update(self, a: float, u: float, v_ego: float, driver_accel: bool) -> float:
    """a: the request after lower_request(), u: its urgency, driver_accel: accelerator pressed or override. Returns at most a."""
    if driver_accel or not math.isfinite(a) or not math.isfinite(v_ego) or v_ego < RELEASE_V_MIN:
      self.reset()
      return a
    if self.held is None:
      if u > 0.0:
        self.held = max(a, RELEASE_A_MIN)
      return a
    if a <= self.held:
      self.held = max(a, RELEASE_A_MIN)
      self.n = self.hold_frames
    elif self.n > 0:
      self.n -= 1
    else:
      self.held = min(a, self.held + RELEASE_RATE * self.dt)
    out = min(a, self.held)
    if self.held >= a and not u > 0.0:
      self.held = None  # caught up, and the rule is off
    return out
