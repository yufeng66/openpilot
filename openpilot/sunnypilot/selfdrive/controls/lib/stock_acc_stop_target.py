"""
Stock+Model (HyundaiStockLikeAcc = 3): the stop-point target and the gentle early braking, the planner's side.

Why: at stop signs and red lights the car "could stop by itself, but several feet over the line" (user, 12-19), and it brakes later and harder than
a driver (study of 12-19). In the no-lead approaches the request that the car gets is the
driving model's own action.desiredAcceleration. It starts gently (-0.3 to -0.5 m/s^2 for seconds) and gets steeper later. The model's plan
(modelV2.position.x / velocity.x on ModelConstants.T_IDXS) shows the stop long before: the plan's lowest speed is below 2.5 m/s a median of 10 s
before the car's lowest speed. The plan's stop point (the plan's position where its speed is lowest) lies 0.4 to 5.4 m past the painted bar
(median 3.2 m, 5 events). At many signs the plan is a ROLL (lowest planned speed 0.5 to 1.6 m/s): the request turns positive at 1.4 to 2.3 m/s, the
model's shouldStop never rises, LongControl never enters 'stopping' and the car's stop hold never starts. The urgent-braking rule does nothing there.

This module lowers the request in four steps (it never raises it: the planner takes the minimum with its other candidates, and the urgent rule works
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
     The end of the stop (switch "steady_stop", on by default): once less than D_MIN is left the formula is only v^2 / 2, so the request falls
     away with the speed, the car creeps on for one to two seconds at 0.4 m/s and the car's own hold then grabs. With the switch on the request
     is released along a line over the speed instead: END_A at V_END, END_K more per m/s. The line is never deeper than the request of the frame
     before: it only slows the release, it never adds braking, and in this stop the module's own request is never lighter than without it. (When
     the target is given up, RELEASE starts from a deeper request, so the module is back in IDLE, and ready for a next stop, up to about half a
     second later. The planner's final request can differ in rare cases, because its forced deceleration and the curve speed rule see the deeper
     request: review of 2026-12-27, findings marked LOW.)
  3. STOP. From v < V_END the module reports should_stop, so LongControl enters 'stopping' and the car controller's network stop hold holds the car.
     The hold ends when the model's own shouldStop takes over, or STOP_DWELL_S after the stop, or on gas / a lead / a reset. The module never holds
     the car longer than that: the network's own decision (shouldStop, its request) decides the go as before.
  4. DONE. After a stop the module is silent until the car has moved off (REARM_V): at a stop sign the network drives away after the stop as today.

The numbers come from the study of 12-19/20 and a closed-loop what-if.
Switches (live tune HyundaiStockAccTune, read at the planner's start): "stop_target" (steps 2 to 4), "early_brake" (step 1) and "steady_stop"
(the end of step 2), all on by default: {"steady_stop": false} switches the last one off.
The defaults are in opendbc's PlannerSwitches, and the planner always passes all three (the constructor below keeps steady_stop=False: a module made
without the switch is the one before it existed).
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
  # the end of the target (only with the switch steady_stop, on by default)
  end_a: float = 1.0         # m/s^2, the request that is left at v_end (the car then brakes about 0.8, the level that its own hold keeps after the stop flag)
  end_k: float = 0.7         # 1/s, ... and this much more per m/s above it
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
  """Call update() once per planner frame while Stock+Model runs and the planner is engaged, reset() when it is not. Allocation: none per call
  but the output object (reused)."""

  def __init__(self, dt: float = DT, stop_target: bool = True, early_brake: bool = True, params: StopTargetParams = DEFAULT,
               steady_stop: bool = False):
    self.dt = dt
    self.p = params
    self.stop_target = bool(stop_target)
    self.early_brake = bool(early_brake)
    self.steady_stop = bool(steady_stop)
    n = lambda s: max(1, round(s / dt))  # noqa: E731
    self.arm_n, self.rel_n, self.trust_n = n(params.arm_s), n(params.rel_s), n(params.trust_s)
    self.hold_n, self.lead_on_n, self.dwell_n = n(params.hold_s), n(params.lead_on_s), n(params.stop_dwell_s)
    self.out = StopTargetOut()
    self.state = IDLE
    self.reset()

  def reset(self) -> None:
    if self.state != IDLE:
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
             override: bool = False, v_short: float = 0.0) -> StopTargetOut:
    """v_ego: carState.vEgo; plan_pos, plan_v: modelV2.position.x and velocity.x (33 values); lead_present, lead_d: radarState.leadOne.present and
    dRel; a_base: the planner's own request before this module (the lowest of its candidates); model_stop: the model's own shouldStop (only counts
    while the planner's model gate is open: the caller says so); override: the driver is on the pedals (the module resets); v_short: m/s, how much
    slower the car is because of a glide (StockAccGlide.short), counted only in the arming test of rule H.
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
      self._idle(plan, low, tq, v, lead, v_short if math.isfinite(v_short) and v_short > 0.0 else 0.0)
    elif st == EARLY or st == TRUST:
      self._active(v, low, read_ok, lead)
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
      left = math.inf if need is None else self.x_goal - p.margin - self.odo
      if self.steady_stop and left < p.d_min and math.isfinite(self._a_mod):
        # the target is reached: let go along the line, never deeper than the request of the frame before
        a = max(a, min(p.end_a + p.end_k * max(v - p.v_end, 0.0), -self._a_mod, p.cap))
      a_des = -a
      if self._no_read > 0 and math.isfinite(self._a_mod):
        a_des = max(a_des, self._a_mod)  # the plan shows no stop reading: the brake does not get deeper (a false stop plan of 0.4 s must not cost 1.5 m/s^2)
    elif self.state == STOP:
      a_des = -p.stop_a
    if self.state in (EARLY, TRUST, STOP):
      if not math.isfinite(self._a_mod):
        self._a_mod = a_base  # the request starts at the planner's own and falls from there: no step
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
    out.should_stop = self.state == STOP
    out.state = self.state
    out.remaining = (self.x_goal - p.margin - self.odo) if (self.x_goal is not None and self.state in (EARLY, TRUST, STOP)) else 0.0
    return out

  # ---- the parts
  def _need(self, v: float):
    """the constant deceleration that stops the car at the target (X* - M); None without a stop point"""
    if self.x_goal is None:
      return None
    d = self.x_goal - self.p.margin - self.odo
    return v * v / (2.0 * max(d, self.p.d_min))

  def _idle(self, plan, low, tq, v, lead, v_short) -> None:
    p = self.p
    v_arm = v + v_short  # the speed without the glide: a glide must not take the early braking away. The upper limit is on the real speed
    trig = (plan is not None and not lead and p.v_arm_min < v_arm and v <= p.v_arm_max and low < p.h_low and low < p.h_frac * v_arm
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

  def _active(self, v, low, read_ok, lead) -> None:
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
    old = self.state
    self.state = state
    if state == IDLE:
      self.x_goal = None
      self._raw = []
      self._a_mod = math.inf
    if state == DONE:
      self.x_goal = None
    if state == RELEASE:  # from the early braking the brake comes off at the early rise rate, from the target at the release rate
      self._rel_rate = self.p.ju if old == EARLY else self.p.ju_rel
    cloudlog.info({"event": "stock-like cruise stop target", "from": old, "to": state, "v_ego": round(v, 2)})

  def _edge(self, state: int, v: float) -> None:
    cloudlog.info({"event": "stock-like cruise stop target", "from": self.state, "to": state, "v_ego": None if not math.isfinite(v) else round(v, 2)})
