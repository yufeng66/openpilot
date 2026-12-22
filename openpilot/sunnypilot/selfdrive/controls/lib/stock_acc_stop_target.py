"""
Controller 4 (HyundaiStockLikeAcc = 3): the stop-point target and the gentle early braking, the planner's side.

Why: at stop signs and red lights the car "could stop by itself, but several feet over the line" (user, 12-19), and it brakes later and harder than
a driver (study of 12-19, untracked/c3x_logs_2026-12-19/analysis_stops/README.txt). In the no-lead approaches the request that the car gets is the
driving model's own action.desiredAcceleration. It starts gently (-0.3 to -0.5 m/s^2 for seconds) and gets steeper later. The model's plan
(modelV2.position.x / velocity.x on ModelConstants.T_IDXS) shows the stop long before: the plan's lowest speed is below 2.5 m/s a median of 10 s
before the car's lowest speed. The plan's stop point (the plan's position where its speed is lowest) lies 0.4 to 5.4 m past the painted bar
(median 3.2 m, 5 events). At many signs the plan is a ROLL (lowest planned speed 0.5 to 1.6 m/s): the request turns positive at 1.4 to 2.3 m/s, the
model's shouldStop never rises, LongControl never enters 'stopping' and the car's stop hold never starts. The urgent-braking rule does nothing there.

This module lowers the request in two steps (it never raises it: the planner takes the minimum with its other candidates, and the urgent rule works
on the new minimum):

  1. EARLY (gentle early braking). "Rule H" (study): no lead within LEAD_D, the car's speed in V_ARM_MIN..V_ARM_MAX, and the plan's lowest speed
     (plan points 1.5 to 9 s ahead) below H_LOW and below H_FRAC x the car's speed, held for ARM_S. Then the request falls (at most JD_EARLY m/s^3)
     toward -min(A_EARLY, the constant deceleration that stops the car at the plan's stop point minus M). It is released gently (at most JU m/s^3)
     when the plan stops showing a slowdown (REL_S) or a lead appears.
  2. TRUST (the stop-point target). When the plan's lowest speed is below TRUST_V (held TRUST_S): X* = the plan's stop point in the ground frame
     (the integral of the car's speed plus the plan's position), the target = X* - M (M = 3 m). Request = -v^2 / (2 x the distance left to the
     target), recomputed every frame, at most CAP, at least FLOOR_A at a crawl, falling at most JD_TRUST m/s^3. X* moves nearer at once but farther
     only at R_FAR m/s (a brief wrong plan must not release the brake), a frame or two without a stop in the plan are held (HOLD_S), and a plan that
     no longer shows a stop for HOLD_S ends the trust (a green light: the car is released gently).
  3. STOP. From v < V_END the module reports should_stop, so LongControl enters 'stopping' and the car controller's network stop hold holds the car.
     The hold ends when the model's own shouldStop takes over, or STOP_DWELL_S after the stop, or on gas / a lead / a reset. The module never holds
     the car longer than that: the network's own decision (shouldStop, its request) decides the go as before.
  5. EVEN BRAKING (switch "even_brake", 12-22). A second request next to the steps above; the module asks for the lower of the two. It only
     adds braking; to the state changes of steps 1 to 4 it adds the approach context below. Why: step 1 stops at
     A_EARLY although the need is known and higher, a plan that shows 2.5 to 4 m/s ahead of a sign arms nothing, and the target's formula gets steeper
     at the end because the car answers late (study: untracked/c3x_logs_2026-12-22/design_stop/README.txt). Trigger: as rule H, but the plan's lowest
     speed below EVEN_LOW, and the place of that lowest speed stands still on the ground (_place_stands). Request: -min(EVEN_CAP, need), need = the
     constant deceleration that reaches the plan's lowest speed (0 when it is below H_LOW: a stop) at that place, less M and less EVEN_TAU x v. It stays
     on in the target down to EVEN_V_OFF. Once it is on and the H_FRAC test fails (the car is near the plan's lowest speed), its request goes to 0 and
     stays there: no braking of its own, but no acceleration toward the slow point.
     The approach context: from the start of step 5 until EVEN_CTX_M after the last of step 5, EARLY and TRUST, rule H arms also below V_ARM_MIN and
     without the H_FRAC test, and step 5 arms below V_ARM_MIN: a car that this step has slowed must still get the target when the
     roll plan becomes a stop. A stop (also the network's own) ends it.
     With the switch the target also brakes at least FLOOR_A2 below FLOOR_V2 (the car gives about 0.25 m/s^2 less than asked there: the crawl).
  4. DONE. After a stop the module is silent until the car has moved off (REARM_V): at a stop sign the network drives away after the stop as today.

The numbers come from the study of 12-19/20 and the closed-loop what-if of this build (untracked/stockacc_build/stop_target/README.txt).
Switches (live tune HyundaiStockAccTune, read at the planner's start, params.planner_switches_from_tune): "stop_target" (steps 2 to 4) and
"early_brake" (step 1), both on for controller 4; "even_brake" (step 5) works only with both on.
Pure Python: the logger and math only, so the tests and the replay scripts can use it alone.
"""
import math
from dataclasses import dataclass

from openpilot.common.swaglog import cloudlog

DT = 0.05
IDX_N = 33
# the model's time grid, ModelConstants.T_IDXS = 10 s * (i / 32)^2 (compared with ModelConstants in the tests)
T_IDXS = tuple(10.0 * ((i / 32) ** 2) for i in range(IDX_N))
PLAN_N = 31  # plan points 0 ... 8.8 s: the lowest speed of these (the study's rule H)

# states (published as LongitudinalPlanSP.stopTargetState)
IDLE, EARLY, TRUST, STOP, DONE, RELEASE = 0, 1, 2, 3, 4, 5


@dataclass(frozen=True)
class StopTargetParams:
  # rule H (the trigger)
  v_arm_min: float = 6.0     # m/s, the car must be faster than this to arm
  v_arm_max: float = 18.0    # m/s, ... and not faster than this (a stop plan at highway speed is not a sign: leave it to the network)
  h_low: float = 2.5         # m/s, the plan's lowest speed (1.5 to 9 s ahead) below this ...
  h_frac: float = 0.55       # ... and below this fraction of the car's speed
  t_min: float = 1.5         # s, the lowest speed is at least this far ahead (a plan that is already at its minimum is the car's own motion) ...
  t_max: float = 9.0         # s, ... and not beyond the horizon's end
  arm_s: float = 0.2         # s, the trigger must hold this long ...
  arm_gap: int = 1           # frames: ... a gap of this many frames in a row does not restart the count (the plan's lowest speed flickers around the limit)
  rel_s: float = 0.5         # s, the early braking is released this long after the plan stopped showing a slowdown
  lead_d: float = 80.0       # m, a radar lead nearer than this switches the module off (the cruise law handles leads)
  lead_on_s: float = 0.2     # s, a lead counts after this long
  lead_margin: float = 5.0   # m, with a trusted stop point (target and stop) a lead counts only when nearer than the distance left to the target plus this ...
  lead_final_d: float = 8.0  # m, ... but a lead nearer than this always counts. The radar often shows the far side of a T or an intersection (13 to 20 m)
  lead_final_v: float = 3.0  # m/s, with no stop point known (no goal): below this speed only a lead nearer than lead_final_d counts (the old rule)
  # early braking
  a_early: float = 0.7       # m/s^2, the deepest request of the early braking
  jd_early: float = 1.0      # m/s^3, the fall of the request while early
  ju: float = 0.8            # m/s^3, the rise of the request while early
  ju_trust: float = 1.5      # m/s^3, the rise of the request in the target
  ju_rel: float = 3.0        # m/s^3, the rise of the request when the module lets go (the plan shows no stop any more: the brake comes off at once)
  # the stop-point target
  trust_v: float = 1.5       # m/s, the plan shows a real stop when its lowest speed is below this
  trust_s: float = 0.2       # s, ... for this long
  keep_trust_v: float = 2.5  # m/s, the stop reading stays valid while the plan's lowest speed is below this
  read_min_pos: float = 1.5  # m, a reading counts only while the plan's stop point is at least this far ahead (the plan's own end of the stop is not a target)
  margin: float = 3.0        # m, M: the car stops this far short of the plan's stop point
  cap: float = 2.0           # m/s^2, the deepest request of the target
  floor_a: float = 0.35      # m/s^2, the least braking of the target at a crawl ...
  floor_v: float = 2.0       # m/s, ... below this speed
  d_min: float = 1.0         # m, the distance left counts at least this much in the formula
  jd_trust: float = 1.5      # m/s^3, the fall of the request in the target
  r_far: float = 2.0         # m/s, X* may move farther away at this rate (nearer: at once)
  hold_s: float = 1.0        # s, a plan without a stop reading is held this long
  crawl_v: float = 1.0       # m/s, below this speed the target is held without a reading until the car has stopped (the plan has no stop point ahead any more)
  # even braking (step 5)
  even_cap: float = 1.2      # m/s^2, its deepest request
  even_low: float = 4.0      # m/s, the plan's lowest speed below this ...
  even_low_keep: float = 0.5  # ... and it stays on up to this much above
  even_tau: float = 0.5      # s, it aims this long x the car's speed short of the target (the car's answer time): more braking early, less at the end
  even_ctx_m: float = 30.0   # m, the approach context: this far after the last of step 5, EARLY and TRUST, rule H and step 5 arm also below v_arm_min
  even_v_off: float = 3.0    # m/s, in the target it lets go below this speed
  even_place_n: int = 20     # frames: the window of _place_stands
  even_place_f: float = 0.5  # the place may move at most this share of the car's own speed
  floor_a2: float = 0.6      # m/s^2, the least braking of the target ...
  floor_v2: float = 1.2      # m/s, ... below this speed
  # the end
  v_end: float = 0.3         # m/s, the car is stopped below this: should_stop
  stop_a: float = 0.5        # m/s^2, the request while stopped (negative)
  stop_dwell_s: float = 1.5  # s, the module's own hold of a stop at most (the model's shouldStop takes over when it rises)
  v_go: float = 1.0          # m/s, a stopped car that moves faster than this is no longer stopped
  rearm_v: float = 3.0       # m/s, after a stop the module is silent until the car is faster than this


DEFAULT = StopTargetParams()


class StopTargetOut:
  __slots__ = ('a_req', 'remaining', 'should_stop', 'state')

  def __init__(self):
    self.a_req = math.inf      # the request that the module asks for (inf = none: the planner's other candidates stand)
    self.should_stop = False   # the module reports a stop (v < V_END with the target)
    self.state = IDLE
    self.remaining = 0.0       # m: the distance left to the target (0 when there is none)


def _median3(a, b, c):
  return a + b + c - min(a, b, c) - max(a, b, c)


class StockAccStopTarget:
  """Call update() once per planner frame while controller 4 runs and the planner is engaged, reset() when it is not. Allocation: none per call
  but the output object (reused)."""

  def __init__(self, dt: float = DT, stop_target: bool = True, early_brake: bool = True, params: StopTargetParams = DEFAULT,
               even_brake: bool = True):
    self.dt = dt
    self.p = params
    self.stop_target = bool(stop_target)
    self.early_brake = bool(early_brake)
    self.even_brake = bool(even_brake and stop_target and early_brake)  # needs both: it is the same braking, spread better
    n = lambda s: max(1, round(s / dt))  # noqa: E731
    self.arm_n, self.rel_n, self.trust_n = n(params.arm_s), n(params.rel_s), n(params.trust_s)
    self.hold_n, self.lead_on_n, self.dwell_n = n(params.hold_s), n(params.lead_on_s), n(params.stop_dwell_s)
    self.out = StopTargetOut()
    self.state = IDLE
    self.reset()

  def reset(self) -> None:
    if getattr(self, 'state', IDLE) != IDLE:
      self._edge(IDLE, math.nan)
    self.state = IDLE
    self.odo = 0.0         # m, the car's travel since the reset (the ground frame)
    self.x_goal = None     # m, X* in the ground frame (None = no stop point)
    self._raw = []         # the last readings of X* (median of 3)
    self._arm_count = 0
    self._arm_gap = 0
    self._rel_count = 0
    self._rel_rate = self.p.ju_rel  # the rise of the request in RELEASE (set when it starts)
    self._trust_count = 0
    self._no_read = 0
    self._lead_count = 0
    self._lead_off = 0
    self._a_mod = math.inf  # the module's request (rate limited); inf = not active
    self._dwell = 0
    self._even_on = False
    self._even_count = 0
    self._even_off = 0
    self._a_even = math.inf  # the request of the even braking (rate limited); inf = none
    self._ctx_until = 0.0    # m (odo): the approach context lasts until here
    self._places = []        # the place of the plan's lowest speed in the ground frame, the last even_place_n frames
    self.remaining = 0.0
    self.out.a_req = math.inf
    self.out.should_stop = False
    self.out.state = IDLE
    self.out.remaining = 0.0

  # ---- the plan
  def _plan(self, plan_pos, plan_v):
    """(lowest speed, its time, its position) of plan points 0 ... PLAN_N-1; None when the plan is not usable (too short, not finite)"""
    if len(plan_v) < PLAN_N or len(plan_pos) < PLAN_N:
      return None
    low, q = math.inf, -1
    for i in range(PLAN_N):
      x = plan_v[i]
      if not math.isfinite(x):
        return None
      if x < low:
        low, q = x, i
    pos = plan_pos[q]
    if not math.isfinite(pos):
      return None
    return float(low), T_IDXS[q], float(pos)

  def update(self, v_ego: float, plan_pos, plan_v, lead_present: bool, lead_d: float, a_base: float, model_stop: bool,
             override: bool = False) -> StopTargetOut:
    """v_ego: carState.vEgo; plan_pos, plan_v: modelV2.position.x and velocity.x (33 values); lead_present, lead_d: radarState.leadOne.present and
    dRel; a_base: the planner's own request before this module (the lowest of its candidates); model_stop: the model's own shouldStop (only counts
    while the planner's model gate is open: the caller says so); override: the driver is on the pedals (the module resets).
    Returns the output object (a_req = inf: no opinion). Never raises on bad numbers: a frame that is not usable has no trigger and no reading."""
    p, out = self.p, self.out
    if override or not (self.stop_target or self.early_brake):
      if self.state != IDLE or override:
        self.reset()
      return out
    if not math.isfinite(v_ego):  # not a usable frame: nothing changes (no step in the request)
      return out
    v = max(float(v_ego), 0.0)
    self.odo += v * self.dt
    a_base = float(a_base) if math.isfinite(a_base) else 0.0
    plan = self._plan(plan_pos, plan_v)

    # the lead: counts after lead_on_s, and is gone after rel_s
    lead_lim = p.lead_d
    if self.state in (TRUST, STOP):
      if self.x_goal is not None:  # a trusted stop point: only a lead before the target (plus the margin) can be the reason to let go, at any speed
        lead_lim = min(p.lead_d, max(p.lead_final_d, self.x_goal - p.margin - self.odo + p.lead_margin))
      elif v < p.lead_final_v:
        lead_lim = p.lead_final_d
    near = bool(lead_present) and not lead_d >= lead_lim  # a lead with no distance (NaN) counts as near
    if near:
      self._lead_count += 1
      self._lead_off = 0
    else:
      self._lead_off += 1
      if self._lead_off >= self.rel_n:
        self._lead_count = 0
    lead = self._lead_count >= self.lead_on_n

    # the plan's reading
    low = tq = pos = math.nan
    read_ok = False
    if plan is not None:
      low, tq, pos = plan
      read_ok = low < p.keep_trust_v and pos > p.read_min_pos and tq < p.t_max
    if read_ok:
      x_raw = self.odo + pos
      self._raw.append(x_raw)
      if len(self._raw) > 3:
        del self._raw[0]
      x_m = _median3(*self._raw) if len(self._raw) == 3 else x_raw
      if self.x_goal is None or x_m <= self.x_goal:
        self.x_goal = x_m
      else:
        self.x_goal = min(x_m, self.x_goal + p.r_far * self.dt)
      self._no_read = 0
    else:
      self._no_read += 1
      if self._no_read > 3:
        self._raw = []
      if self._no_read > self.hold_n and self.state != STOP and not (self.state == TRUST and v < p.crawl_v):
        self.x_goal = None

    st = self.state
    if st == IDLE:
      self._idle(plan, low, tq, v, lead)
    elif st == EARLY or st == TRUST:
      self._active(v, plan, low, tq, read_ok, lead)
    elif st == STOP:
      self._stopped(v, lead, model_stop)
    elif st == DONE:
      if v > p.rearm_v:
        self._to(IDLE, v)
    # RELEASE is handled below (its request rises)

    # the request
    a_des = math.inf
    if self.state == EARLY:
      if self.early_brake:
        need = self._need(v)
        a_des = -(p.a_early if need is None else min(p.a_early, need))
    elif self.state == TRUST:
      need = self._need(v)
      a = p.cap if need is None else min(p.cap, need)
      if v < p.floor_v:
        a = max(a, p.floor_a)
      end = self.even_brake and v < p.floor_v2
      if end:
        a = max(a, p.floor_a2)
      a_des = -a
      if self._no_read > 0 and not end and math.isfinite(self._a_mod):
        a_des = max(a_des, self._a_mod)  # the plan shows no stop reading: the brake does not get deeper (a false stop plan of 0.4 s must not cost 1.5 m/s^2)
    elif self.state == STOP:
      a_des = -p.stop_a
    if self.state in (EARLY, TRUST, STOP):
      if not math.isfinite(self._a_mod):
        self._a_mod = min(a_base, self._a_even)  # the request starts at the planner's own (or step 5's, inf = none) and falls from there: no step
      jd = p.jd_early if self.state == EARLY else p.jd_trust
      if not math.isfinite(a_des):  # early braking switched off: follow the planner
        a_des = a_base
      if a_des < self._a_mod:
        self._a_mod = max(a_des, self._a_mod - jd * self.dt)
      else:
        self._a_mod = min(a_des, self._a_mod + (p.ju if self.state == EARLY else p.ju_trust) * self.dt)
    elif self.state == RELEASE:
      self._a_mod = min(a_base, self._a_mod + self._rel_rate * self.dt)
      if self._a_mod >= a_base:
        self._to(IDLE, v)
        self._a_mod = math.inf
    else:
      self._a_mod = math.inf

    out.a_req = self._a_mod if (self.state in (TRUST, STOP, RELEASE) or (self.state == EARLY and self.early_brake)) else math.inf
    if self.even_brake:
      self._even(plan, low, tq, pos, v, lead, a_base)
      out.a_req = min(out.a_req, self._a_even)
    out.should_stop = self.state == STOP
    out.state = self.state
    self.remaining = (self.x_goal - p.margin - self.odo) if (self.x_goal is not None and self.state in (EARLY, TRUST, STOP)) else 0.0
    out.remaining = self.remaining
    return out

  # ---- the parts
  def _need(self, v: float):
    """the constant deceleration that stops the car at the target (X* - M); None without a stop point"""
    if self.x_goal is None:
      return None
    d = self.x_goal - self.p.margin - self.odo
    return v * v / (2.0 * max(d, self.p.d_min))

  def _place_stands(self, v: float) -> bool:
    """the place of the plan's lowest speed stands on the ground (a stop line, a junction): the mean of the newer half of the window lies within
    EVEN_PLACE_F of the car's travel from the mean of the older half. The end of a plan that only gets slower moves along with the car"""
    n, x = self.p.even_place_n, self._places
    h = n // 2
    return len(x) == n and abs(sum(x[h:]) - sum(x[:h])) / h <= self.p.even_place_f * v * h * self.dt

  def _even(self, plan, low, tq, pos, v, lead, a_base) -> None:
    """step 5: sets self._a_even"""
    p = self.p
    need = None
    if plan is not None:
      self._places.append(self.odo + pos)
      if len(self._places) > p.even_place_n:
        del self._places[0]
      if (not lead and low < p.even_low + (p.even_low_keep if self._even_on else 0.0) and p.t_min < tq < p.t_max and pos > p.read_min_pos
          and (self._even_on or (low < p.h_frac * v and self._place_stands(v)))):
        v_to, d = low, pos - p.margin
        if low < p.h_low:  # a stop: to the target, from the same X* as the other steps
          v_to = 0.0
          d = d if self.x_goal is None else self.x_goal - p.margin - self.odo
        need = max(v * v - v_to * v_to, 0.0) / (2.0 * max(d - p.even_tau * v, p.d_min))
        if low >= p.h_frac * v:  # (only while on) near the plan's speed: no braking from here, the formula gets too steep close to the place
          need = 0.0
    ju = p.ju_trust if self.state == TRUST else self._rel_rate if self.state == RELEASE else p.ju  # (lets go as fast as the step that it goes with)
    if not self._even_on:
      ready = need is not None and (p.v_arm_min < v or self._ctx()) and v <= p.v_arm_max and self.state in (IDLE, EARLY, RELEASE)
      self._even_count = self._even_count + 1 if ready else 0
      if self._even_count >= self.arm_n:
        self._even_set(True, v)
        self._a_even = min(self._a_even, max(a_base, -p.even_cap))  # starts at the planner's own request (no step), never deeper than EVEN_CAP
    else:
      self._even_off = 0 if need is not None else self._even_off + 1
      if (self._even_off >= self.rel_n or lead or v < p.v_end or self.state in (STOP, DONE) or (self.state == TRUST and v < p.even_v_off)):
        self._even_set(False, v)
    if self._even_on or (self._ctx() and self.state in (EARLY, TRUST)):
      self._ctx_until = self.odo + p.even_ctx_m
    if self._even_on:
      if need is not None:  # (a frame without a reading: the request is held)
        a_des = -min(p.even_cap, need)
        self._a_even = max(a_des, self._a_even - p.jd_early * self.dt) if a_des < self._a_even else min(a_des, self._a_even + ju * self.dt)
    elif self.state in (STOP, DONE):
      self._a_even = math.inf
    elif self._a_even < math.inf:  # let go: rises to the request that stands without it
      self._a_even += ju * self.dt
      if self._a_even >= min(a_base, self._a_mod):
        self._a_even = math.inf
    if v < p.v_end:  # a standstill ends the approach, also one that the network made alone
      self._ctx_until = 0.0

  def _ctx(self) -> bool:
    """the approach context of step 5 (never with the switch off)"""
    return self.even_brake and self.odo < self._ctx_until

  def _even_set(self, on: bool, v: float) -> None:
    self._even_on = on
    self._even_count = self._even_off = 0
    cloudlog.info({"event": "stock-like cruise even braking", "on": on, "v_ego": round(v, 2)})

  def _idle(self, plan, low, tq, v, lead) -> None:
    p = self.p
    ctx = self._ctx()
    trig = (plan is not None and not lead and (p.v_arm_min < v or ctx) and v <= p.v_arm_max and low < p.h_low and (low < p.h_frac * v or ctx)
            and p.t_min < tq < p.t_max)
    if trig:
      self._arm_count += 1
      self._arm_gap = 0
    else:
      self._arm_gap += 1
      if self._arm_gap > p.arm_gap:
        self._arm_count = 0
    if self._arm_count >= self.arm_n:
      self._arm_count = 0
      self._to(EARLY, v)
      self._rel_count = 0
      self._trust_count = 0
      self._a_mod = math.inf

  def _active(self, v, plan, low, tq, read_ok, lead) -> None:
    p = self.p
    if lead:
      self._to(RELEASE, v)
      return
    if self.state == EARLY:
      self._rel_count = 0 if read_ok else self._rel_count + 1  # (read_ok: the plan's lowest speed is below keep_trust_v, its stop point is ahead)
      if v < p.v_end:  # stopped without a trusted stop: the network's own decision stands
        self._to(RELEASE, v)
        return
      if self._rel_count >= self.rel_n:
        self._to(RELEASE, v)
        return
      shows_stop = self.stop_target and read_ok and low < p.trust_v
      self._trust_count = self._trust_count + 1 if shows_stop else 0
      if self._trust_count >= self.trust_n:
        self._to(TRUST, v)
        self._no_read = 0
      return
    # TRUST
    if v < p.v_end:
      self._to(STOP, v)
      self._dwell = 0
      return
    if self._no_read > self.hold_n and v >= p.crawl_v:  # the plan no longer shows a stop (at a crawl the car finishes the stop)
      self._to(RELEASE, v)

  def _stopped(self, v, lead, model_stop) -> None:
    p = self.p
    self._dwell += 1
    if lead or v > p.v_go or model_stop or self._dwell >= self.dwell_n:
      self._to(DONE, v)
      self._a_mod = math.inf

  def _to(self, state: int, v: float) -> None:
    if state == self.state:
      return
    old = self.state
    self.state = state
    if state == IDLE:
      self.x_goal = None
      self._raw = []
      self._a_mod = math.inf
    if state == DONE:
      self.x_goal = None
    if state in (STOP, DONE):  # the end of the approach
      self._ctx_until = 0.0
    if state == RELEASE:  # from the early braking the brake comes off at the early rise rate, from the target at the release rate
      self._rel_rate = self.p.ju if old == EARLY else self.p.ju_rel
    cloudlog.info({"event": "stock-like cruise stop target", "from": old, "to": state, "v_ego": round(v, 2)})

  def _edge(self, state: int, v: float) -> None:
    cloudlog.info({"event": "stock-like cruise stop target", "from": self.state, "to": state, "v_ego": None if not math.isfinite(v) else round(v, 2)})
