"""
Stock+Model (HyundaiStockLikeAcc = 3): the gate that decides when the driving model's request counts.

The tuned cruise law of Stock+Model drives to the set speed. The driving model's request may only slow the car when the model plans a
slowdown for something: a stop (a stop sign, a red light, a queue), a curve, or slow traffic ahead. When the model merely prefers a speed
below the set speed, the gate stays closed and the car drives to the set speed.

The gate reads the model's 10 s speed plan (modelV2.velocity.x on ModelConstants.T_IDXS). A "preference" plan settles on a plateau and
drops modestly below the speed of the car. A stop, queue or slow-traffic plan drops deep (toward zero). Triggers:
  stop   the model's own action.shouldStop (it is raised only when the car is nearly stopped: it holds the stop, it does not give lead time)
  deep   the lowest planned speed from ~1 s to 10 s is below the car's speed by more than max(OPEN_ABS, OPEN_FRAC * v), held for OPEN_S
  curve  the curve offset (CurveSpeed) is below CURVE_ON, held for OPEN_S
  curve drop  both signs of a curve at lower thresholds, held for OPEN_S: the plan's drop (as for deep) exceeds max(CURVE_DROP_ABS,
             CURVE_DROP_FRAC * v) AND the model's path predicts a lateral acceleration (pred_lat_accel(): CurveSpeed's per-point value, the
             largest within its look-ahead) of at least CURVE_DROP_LAT. Keeps while the drop exceeds CURVE_DROP_KEEP of that margin and pred_lat
             is at least CURVE_DROP_LAT - CURVE_DROP_LAT_KEEP. It does not use the curve offset, so it also works when Smart Cruise
             Control Vision replaces CurveSpeed. Live tune (planner start): the switch "curve_drop" (on). Off, the gate is the gate without
             it, frame for frame.
  plan stop  the plan ends at a near stop (see below) while the car rolls at STOP_OPEN_V or faster and the model's request brakes (below
             STOP_OPEN_A), held for OPEN_S: the slow approach to a stop. A creeping restart has a positive request and does not open it
The gate opens on a trigger and closes after the plan has been inside the smaller release margins for HOLD_S (hysteresis plus hold).
A plan that comes to a near stop (lowest speed below STOP_KEEP_V) also keeps the gate open, unless the model's own request asks to go (above
GO_A; below STOP_KEEP_V only once the car no longer brakes, its own acceleration at least GO_A_EGO_MIN: in the final crawl the request can
turn positive while the car still brakes to the stop). The drop below the car's speed can never exceed the car's own speed, so at low
speed the margins above cannot hold the gate until the model's shouldStop (v < 0.3) arrives. When only a stop keeps it open (the plan or
shouldStop, no deep drop and no curve), the gate closes
STOP_HOLD_S after the model lets go of the stop: the car must not wait for the model's slow restart when the tuned cruise wants to go (a lead
drives off). A short dropout of shouldStop while the plan still shows the stop does not close the gate.

When the gate opens on a deep plan, a curve or a curve drop, the model's request does not cut an ongoing acceleration at once: onset() starts it at the
planner's own request (the cruise law's, at most ONSET_START_MAX) and lets it fall to the model's request at ONSET_JERK, faster the deeper
the request (plus ONSET_JERK_DEEP per m/s^2 below -ONSET_DEEP_FROM, so there is no cliff). It is a transition only: once the ramp has met the
model's request, the model's request is followed directly. The stop triggers have no onset. The planner cannot see the request that
the car controller's tuned law sends (it differs from the car's own acceleration by up to 1 m/s^2), so the ramp starts high and the car
controller's lower-of-two rule hides it until it falls below the tuned law's own request. Closing is unchanged.
A curve drop can open the gate before the other triggers would (the gate without it would still be closed). The gate then keeps counting
the other triggers as the closed gate does; at the frame where they would open it, the trigger takes their name, and their onset rule
applies to the ramp that runs: a stop trigger ends it, a deep plan or a curve caps it at the start that a fresh ramp would have. So braking is
never later or weaker than without the curve drop.

The copy decides the go (live tune key "copy_go" and the user setting HyundaiStockAccCopyGo, on by default; user decision of 12-30). The car
controller may start the car behind a
car that moves off while this gate still holds the stop (opendbc, law.py CopyGo). watch_car() sees that start: LongControl is stopping, the request that
was sent was at most GO_SENT_A in this stop and is above it now, without the accelerator, and the planner has a lead nearer than GO_MAX_D too. The gate
then lets go of the stop at once and a go latch runs. During the latch the stop triggers (shouldStop, a stop plan) count only while the model's own
request is at or below GO_VETO_A: its hesitation does not stop the car, its clear brake does. The latch ends above GO_END_V, after GO_LATCH_S, on the
accelerator, on a reset, when the planner's lead is gone for GO_LEAD_LOST_S, and when a clear brake of the model holds the gate open.
The stop is handed back when the latch ends and the model still shows the stop (what keeps an open gate open: shouldStop, or a stop plan without a go):
on a clear brake, when the lead is gone, and after GO_LATCH_S at or below GO_END_V. The gate then opens in that frame by the trigger stop, at any speed
and without the wait of OPEN_S (the closed gate alone would not see a stop between 0.3 m/s and STOP_OPEN_V, or one with a light request). From then on the
normal rules hold the stop, also when the request gets lighter near the halt, and there is no new latch before LongControl stops the car with a sent
request of at most GO_SENT_A again. There is no hand-back above GO_END_V (the start succeeded), on the accelerator or on a reset: the normal opening
rules apply. A gate that another trigger holds open in that frame just stays open. The triggers deep, curve and curve drop do not know the latch.

The plan drop mode (live tune key "plan_drop", on by default; user decision of 12-31): "switch to the network's command when its target speed
dropped by more than 5 mph". Two layers. The base is a complete gate of this class with curve drop off and no curve offset: it runs on every frame, and what it
asks for always applies. The new layer adds openings of the trigger 'plan drop' and can only add: the gate is open whenever the base is, and the request is
never above the base's. So braking for a stop, a deep slowdown or a lead is never later or weaker than without the new trigger.
  opens    the plan's lowest speed is below the car's speed by more than PLAN_DROP_ABS (5 mph), held for OPEN_S. Only above PLAN_DROP_ABS / OPEN_FRAC (6.4 m/s):
           below, deep has the smaller margin, and stop-and-go stays as it is
  keeps    while the drop exceeds PLAN_DROP_KEEP of it (any open gate, same speed floor), plus HOLD_S. Below the floor an opening of this trigger keeps by
           deep's keep margin
  minimum  such an opening stays for PLAN_DROP_MIN_ON_S. After the gate has left the model's command, the trigger (this one only) does not count for
           PLAN_DROP_MIN_OFF_S
  fade     the request starts at what the car gets now (the lowest of the planner's own request, ONSET_START_MAX and the request that the car controller
           sent last, watch_sent()) and falls to the model's in about PLAN_DROP_FADE_S, at one rate that is fixed at the start (within PLAN_DROP_RATE_MIN / MAX)
  release  at the end the request rises from its last value to the planner's own in the same way (at most PLAN_DROP_RELEASE_MAX_S), then the gate closes
When the base opens (stop, deep, plan stop) during an opening of the new trigger or its release, its name and its onset rule apply from that frame on. Such an
opening closes at once at its end, without a release, as today.
`short`: the stop target's early braking arms only above 6 m/s, and this mode can slow the car below that before the plan shows the stop. So the gate keeps
how much slower the car is because of this mode, at the same place on the road (m/s; as StockAccGlide.short: energy per mass, only braking counts, and what
the car speeds up is taken off). It counts where the request is below the base's and stays when the base takes over. It also outlives the gate: a stop that
shows just after the close finds the same slower car. It is cleared when the gate has been closed for PLAN_DROP_SHORT_S, below PLAN_DROP_SHORT_V and at a
reset. The planner adds it to the glide's, at most SHORT_MAX together, for the arming test alone.
The predicted lateral acceleration has no part: curve and curve drop are off, and the planner
hands over the model's own request without the curve offset.

The small curve slowdown of the plan drop mode (live tune key "plan_drop_curve" and the user setting HyundaiStockAccCurveSlowdown, on by default, no effect
without plan_drop; user decision of 12-31 after the first drive): PlanDropCurve, comma's curve offset (CurveSpeed) at a lower limit, in proportion to
the predicted lateral acceleration (an on/off offset switches
many times in a bend that is right at the limit) and only above the speed floor. Its size comes from the whole look-ahead. Its end comes from the part of
the path that is at least PLAN_DROP_CURVE_FROM_S ahead (user decision of 12-31: brake into the turn, then accelerate while finishing it): about 3 s before the
end of the bend the offset goes out, and the release follows after the hold. That part is judged at the speed that the car had when the slowdown began: the
slower car alone must not look like the end of the bend (in a long loop the car would be released, speed up and be slowed again). That speed is kept over
gaps of up to HOLD_S: the prediction flickers around the limit, and the gate stays open over such a gap too. It is a part of the new
layer alone, the base does not know it. An offset below CURVE_ON, held for OPEN_S, opens the layer with the trigger 'curve offset'. The curve keeps it (any
open gate, above the speed floor) while the bend continues or the offset is below CURVE_KEEP, plus HOLD_S. The offset is out within the hold, so a release
never begins with it. The least times, the fade and the release are those of the plan drop. In every open state the layer aims at the model's request plus
the offset
(also while the base is open: the offset was a part of the model's request before this mode), and it is still never above the base's request.
An opening by the curve has its own slow fade, release and lockout, which would hold back or delay a plan drop that comes during or after it. So a second
complete gate (_plain: the plan drop mode without this slowdown) runs on the same inputs in every frame. The gate is open when the layer or _plain is, and the
request is the lowest of those that are open: on the same inputs braking is never later or weaker than without plan_drop_curve. (On the road the inputs differ:
a car that the curve has slowed already may not see a drop of 5 mph any more.) The layer does not know _plain, and its states (on, _release, _lock, ...) stay
its own. Where only _plain is open, trigger is _plain's, and the log line of that opening has the field "plain".

Known behaviour: GO_A (+0.1 m/s^2, the gate lets go of a stop) is above the tuned law's own restart request (RESTART_A 0.05). While the gate is
open at standstill the request is therefore 0.05 to 0.1, so a gentle creep that the model asks for is possible.

Constants were chosen on 12-18/12-19 drives (study of 2026-12-19, see the commit message) and, for the curve drop, on 12-21 (twisty roads).
Pure Python, no openpilot imports but the logger and two constants, so the tests and the replay scripts can use it alone.
"""
import math

from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY
from openpilot.common.swaglog import cloudlog

DT = 0.05                  # the planner's step (DT_MDL)
PLAN_FROM_IDX = 10         # first plan point that counts: ModelConstants.T_IDXS[10] = 0.98 s (the model's own accel covers the first second)
OPEN_ABS = 2.0             # m/s, the plan's lowest speed below the car's speed by more than max(OPEN_ABS, OPEN_FRAC * v) opens the gate
OPEN_FRAC = 0.35
KEEP_ABS = 1.5             # m/s, the smaller margins that keep the gate open (release hysteresis)
KEEP_FRAC = 0.20
OPEN_S = 0.25              # a trigger must hold this long to open the gate (a single glitchy model frame must not open it); stop is at once
HOLD_S = 1.5               # the gate closes this long after the last frame that met a keep condition
STOP_HOLD_S = 0.3          # ... when that frame was kept by the model's shouldStop or a stop plan alone (at v < STOP_KEEP_V)
GO_A = 0.1                 # m/s^2, the model's own request above this shows a go: a stop plan does not keep the gate open then
GO_A_EGO_MIN = -0.15       # m/s^2, ... but below STOP_KEEP_V that request is a go only when the car's own acceleration is at least this
STOP_OPEN_V = 0.6          # m/s, a stop plan opens the gate from this speed on (below ~2 m/s the deep trigger cannot open it)
STOP_OPEN_A = -0.05        # m/s^2, ... and only while the model's own request brakes (a creeping restart's request is positive)
STOP_KEEP_V = 0.5          # m/s, the gate stays open while the plan's lowest speed is below this (the plan is a stop; shouldStop comes later)
ONSET_JERK = 1.5           # m/s^3, when the gate opens the model's request falls from its starting level to the model's own request at this rate
ONSET_JERK_DEEP = 3.0      # m/s^3 more per m/s^2 of request below -ONSET_DEEP_FROM: the deeper the request, the faster the fall (no cliff)
ONSET_DEEP_FROM = 0.3      # m/s^2
ONSET_START_MAX = 1.5      # m/s^2, the starting level is the planner's own request (the cruise law's), at most this
CURVE_ON = -0.05           # m/s^2 of curve offset that opens the gate
CURVE_KEEP = -0.02
CURVE_DROP_ABS = 1.0       # m/s, curve drop: the planned drop below the car's speed must exceed this ...
CURVE_DROP_FRAC = 0.08     # ... and this fraction of the car's speed ...
CURVE_DROP_LAT = 2.2       # m/s^2, ... while the model's path ahead predicts at least this lateral acceleration
CURVE_DROP_KEEP = 0.75     # the curve drop keeps while the drop exceeds this share of its opening margin ...
CURVE_DROP_LAT_KEEP = 0.3  # m/s^2, ... and the predicted lateral acceleration is at most this much below its opening level
GO_SENT_A = 0.05           # m/s^2, copy_go: a sent request above this is a start (law.py RESTART_A; a test checks that they agree)
GO_MAX_D = 20.0            # m, ... only with a lead nearer than this (law.py GO_MAX_D)
GO_END_V = 2.0             # m/s, the go latch ends above this speed ...
GO_LATCH_S = 6.0           # s, ... or after this time ...
GO_LEAD_LOST_S = 0.5       # s, ... or when there is no lead for this long
GO_VETO_A = -0.3           # m/s^2, during the latch the stop triggers count only while the model's own request is at or below this
LOOKAHEAD_S = 6.0          # s, CurveSpeed's LOOKAHEAD_TIME (curve_speed.py; a test checks that they agree)
PLAN_DROP_ABS = 2.2352     # m/s (5 mph), plan_drop: the planned drop below the car's speed that opens the gate; only above PLAN_DROP_ABS / OPEN_FRAC (6.4 m/s)
PLAN_DROP_KEEP = 0.6       # ... and this share of it keeps the gate open
PLAN_DROP_MIN_ON_S = 3.0   # s, an opening by the plan drop lasts at least this long
PLAN_DROP_MIN_OFF_S = 3.0  # s, ... and after the gate left the model's command the plan drop does not count for this long
PLAN_DROP_FADE_S = 1.0     # s, the time of the hand-over between the two requests, both ways ...
PLAN_DROP_RATE_MIN = 0.3   # m/s^3, ... at one rate within these limits
PLAN_DROP_RATE_MAX = 1.0   # m/s^3
PLAN_DROP_RELEASE_MAX_S = 3.0  # s, the hand-over back ends after this time at the latest
PLAN_DROP_SHORT_S = 5.0    # s, `short` (how much slower the car is because of this mode) is forgotten when the gate has been closed for this long ...
PLAN_DROP_SHORT_V = 1.0    # m/s, ... and below this speed
PLAN_DROP_CURVE_LAT = 1.8  # m/s^2, plan_drop_curve: the curve offset begins at this predicted lateral acceleration (pred_lat_accel()) ...
PLAN_DROP_CURVE_LAT_FULL = 2.2  # ... and has its full size from this on
PLAN_DROP_CURVE_FROM_S = 3.0  # s, the bend continues while the model's path from this time on (pred_lat_accel() with this start) ...
PLAN_DROP_CURVE_LAT_KEEP = 1.6  # m/s^2, ... has at least this, at the speed that the car had when the slowdown began
PLAN_DROP_CURVE_REF_MAX = 2.0  # ... which counts at most this much: with less than 0.8 m/s^2 at the car's own speed (a road bank) no bend continues
PLAN_DROP_CURVE_A = 0.5    # m/s^2, the full size of the offset (CurveSpeed's MAX_ACCEL_OFFSET) ...
PLAN_DROP_CURVE_J = 0.5    # m/s^3, ... and its rate, both ways (MAX_OFFSET_JERK): one second in, one second out
SOFT_TRIGGERS = ('plan drop', 'curve offset')  # the triggers of the plan drop mode's own layer


def pred_lat_accel(model, roll: float, from_s: float = 0.0) -> float:
  """the largest predicted lateral acceleration |v * yaw_rate - g * roll| over the model's points before LOOKAHEAD_S: the value that
  CurveSpeed.update compares with its MAX_LAT_ACCEL, from the same inputs (modelV2 and the planner's roll). 0 when there is none.
  from_s: only the points from this time on"""
  best = 0.0
  for t, v, yaw_rate in zip(model.position.t, model.velocity.x, model.orientationRate.z, strict=False):
    lat = abs(v * yaw_rate - ACCELERATION_DUE_TO_GRAVITY * roll)
    if from_s <= t < LOOKAHEAD_S and lat > best:  # (nan is never larger)
      best = lat
  return float(best)


class PlanDropCurve:
  """the small curve slowdown of the plan drop mode: an offset (0 to -PLAN_DROP_CURVE_A) on the model's request. update() once per frame"""
  def __init__(self, dt: float = DT):
    self.dt = dt
    self.hold_n = round(HOLD_S / dt)
    self.reset()

  def reset(self) -> None:
    self.offset = 0.0
    self.target = 0.0
    self.active = False      # a slowdown has begun in this bend ...
    self.v_ref = math.nan    # ... at this speed (not active: the speed of this frame)
    self.continues = False
    self._gap = 0            # frames since the bend continued

  def update(self, above: bool, v: float, pred_lat: float, pred_ahead: float) -> float:
    """above: the car is faster than the speed floor of the plan drop; v: its speed; pred_lat: pred_lat_accel(); pred_ahead: the same from
    PLAN_DROP_CURVE_FROM_S on (nan: no curve)"""
    if not self.active:
      self.v_ref = v
    self.continues = above and pred_ahead * min((max(self.v_ref, v) / v) ** 2, PLAN_DROP_CURVE_REF_MAX) >= PLAN_DROP_CURVE_LAT_KEEP
    self.target = 0.0
    if self.continues and pred_lat > PLAN_DROP_CURVE_LAT:
      self.target = -PLAN_DROP_CURVE_A * min((pred_lat - PLAN_DROP_CURVE_LAT) / (PLAN_DROP_CURVE_LAT_FULL - PLAN_DROP_CURVE_LAT), 1.0)
    self._gap = 0 if self.continues else self._gap + 1
    self.active = self.target < 0.0 or (self.active and self._gap <= self.hold_n)
    step = PLAN_DROP_CURVE_J * self.dt
    self.offset = min(max(self.target, self.offset - step), self.offset + step)
    return self.offset


class StockAccModelGate:
  def __init__(self, dt: float = DT, curve_drop: bool = True, copy_go: bool = False, plan_drop: bool = False, plan_drop_curve: bool = False):
    self.open_n = max(1, round(OPEN_S / dt))
    self.curve_drop = curve_drop
    self.copy_go = copy_go
    self.dt = dt
    self.hold_n = round(HOLD_S / dt)
    self.stop_hold_n = round(STOP_HOLD_S / dt)
    self.plan_drop = plan_drop
    self.plan_drop_curve = plan_drop and plan_drop_curve  # (no effect without plan_drop)
    self._curve = PlanDropCurve(dt) if self.plan_drop_curve else None
    self._quiet = False  # the base of the plan drop mode does not log its edges
    self._mute = False   # ... and _plain logs nothing at all
    self._base: StockAccModelGate | None = None
    self._plain: StockAccModelGate | None = None
    if plan_drop:  # the gate without the new trigger and without curves (see the module text)
      self._base = StockAccModelGate(dt, curve_drop=False, copy_go=copy_go)
      self._base._quiet = True
      self.min_on_n, self.min_off_n = round(PLAN_DROP_MIN_ON_S / dt), round(PLAN_DROP_MIN_OFF_S / dt)
      self.release_n = round(PLAN_DROP_RELEASE_MAX_S / dt)
    if self.plan_drop_curve:  # the gate without the curve slowdown (see the module text)
      self._plain = StockAccModelGate(dt, curve_drop=curve_drop, copy_go=copy_go, plan_drop=True)
      self._plain._quiet = self._plain._mute = self._plain._base._mute = True
    self.reset()

  @property
  def base_on(self) -> bool:
    """whether the gate would be open without the plan drop mode's own trigger (the trigger's name is then the base's too). Without that mode: on"""
    return self.on if self._base is None else self._base.on

  def reset(self) -> None:
    self._pred_ahead = math.nan  # plan_drop_curve: the prediction of this frame
    if getattr(self, 'on', False) or getattr(self, '_plain_alone', False):
      self.on = self._plain_alone = False
      self._edge(math.nan, math.nan, math.nan, math.nan)
    self.on = False          # (with plan_drop_curve: the layer alone. update() returns whether the gate is open)
    self._plain_alone = False  # plan_drop_curve: only _plain is open
    self.trigger = ''
    self._count = 0
    self._count_any = 0
    self._early = False
    self._restart = False
    self._since_keep = 0
    self._hold_now = 0
    self._on_frames = 0
    self._onset = None
    self._onset_done = False
    self._held = False       # copy_go: in this stopping state of LongControl the car was sent no start yet
    self._car_goes = False   # ... and now it is
    self._go_left = 0        # frames left of the go latch
    self._lead = False
    self._no_lead = 0
    # plan_drop only
    self._offset = 0.0       # m/s^2: the curve offset of this frame (0 without plan_drop_curve)
    if self._curve is not None:
      self._curve.reset()
    self._clear_short()
    self._v = 0.0            # the car's speed in the last update()
    self._lock = 0           # frames left in which the plan drop does not count
    self._a_sent = math.nan  # the request that the car controller sent last (nan = not known)
    self._open_plan_drop(False)
    if self._base is not None:
      self._base.reset()
    if self._plain is not None:
      self._plain.reset()

  def watch_sent(self, a_sent: float) -> None:
    """plan_drop, every frame before update(): the request that the car controller sent (nan = not known)"""
    self._a_sent = float(a_sent)
    if self._plain is not None:
      self._plain.watch_sent(a_sent)

  def watch_car(self, stopping: bool, a_sent: float, gas: bool, lead_present: bool, lead_d: float) -> None:
    """copy_go, every frame before update(). stopping: LongControl's state; a_sent: the request that the car controller sent (nan = not known); gas: the
    driver's accelerator; lead_*: the planner's lead"""
    if self._base is not None:
      self._base.watch_car(stopping, a_sent, gas, lead_present, lead_d)
      if self._plain is not None:
        self._plain.watch_car(stopping, a_sent, gas, lead_present, lead_d)
      return
    a_sent = round(float(a_sent), 3)  # (carOutput has 32-bit floats: a sent 0.05 reads as 0.0500000007)
    self._held = stopping and (self._held or a_sent <= GO_SENT_A)  # (a request that is still falling when a stop begins is no start)
    self._car_goes = self._held and a_sent > GO_SENT_A and not gas and lead_present and lead_d < GO_MAX_D
    self._lead = bool(lead_present)
    if gas:
      self._end_go("accelerator", math.nan)

  def _end_go(self, why: str, v: float) -> None:
    if self._go_left:
      self._log({"event": "stock-like cruise go latch", "on": False, "why": why, "v_ego": round(v, 2) if math.isfinite(v) else None,
                 "seconds_on": round((round(GO_LATCH_S / self.dt) - self._go_left) * self.dt, 2)})
    self._go_left = 0

  def _go(self, v: float, a_model: float, stop: bool) -> tuple[bool, bool]:
    """the go latch, once per update(). stop: the model shows a stop (shouldStop or a stop plan). Returns: the latch runs and the model does not brake
    clearly (the stop triggers do not count); the stop is handed back in this frame (a closed gate opens)"""
    back = False
    if self._go_left:
      self._go_left -= 1
      self._no_lead = 0 if self._lead else self._no_lead + 1
      if v > GO_END_V or not self._go_left or self._no_lead * self.dt >= GO_LEAD_LOST_S:
        self._go_left += 1  # (for the time in the log)
        back = stop and not v > GO_END_V  # the lead is gone or the time is over
        self._end_go("speed" if v > GO_END_V else "no lead" if self._no_lead else "time", v)
      else:
        back = stop and a_model <= GO_VETO_A
    elif self._car_goes and a_model > GO_VETO_A:
      self._go_left = round(GO_LATCH_S / self.dt)
      self._no_lead = 0
      self._since_keep = self._hold_now = 0  # the gate lets go in this frame, if only a stop keeps it open
      self._log({"event": "stock-like cruise go latch", "on": True, "v_ego": round(v, 2), "a_model": round(float(a_model), 2)})
    return self._go_left > 0 and a_model > GO_VETO_A, back

  @staticmethod
  def plan_min(plan_v) -> float:
    """lowest planned speed from PLAN_FROM_IDX on (nan when there is no usable plan)"""
    plan = list(plan_v)  # a capnp list reader does not take a slice
    if len(plan) <= PLAN_FROM_IDX:
      return math.nan
    low = min(plan[PLAN_FROM_IDX:])
    return float(low) if math.isfinite(low) else math.nan

  def update(self, v_ego: float, plan_v, should_stop: bool, curve_offset: float, a_model: float, a_ego: float, pred_lat: float = 0.0,
             pred_ahead: float = math.nan) -> bool:
    """pred_lat: pred_lat_accel(); pred_ahead (only plan_drop_curve): the same from PLAN_DROP_CURVE_FROM_S on"""
    self._pred_ahead = pred_ahead
    if self._base is not None:
      on = self._update_plan_drop(v_ego, plan_v, should_stop, curve_offset, a_model, a_ego, pred_lat)
      if self._plain is not None:
        on = self._update_plain(v_ego, plan_v, should_stop, curve_offset, a_model, a_ego, pred_lat)
      return on
    v = max(float(v_ego), 0.0)
    low = self.plan_min(plan_v)
    drop = v - low if math.isfinite(low) else 0.0  # no plan: no deep trigger
    deep_open = drop > max(OPEN_ABS, OPEN_FRAC * v)
    deep_keep = drop > max(KEEP_ABS, KEEP_FRAC * v)
    curve_open = curve_offset < CURVE_ON
    curve_keep = curve_offset < CURVE_KEEP
    stop = bool(should_stop)
    # the plan comes to a near stop and the model does not ask to go: the stop is not over (the model's restart plan stays low for seconds,
    # its request is the first sign of the go). In the final crawl (v < STOP_KEEP_V) the request often turns positive while the car still
    # brakes: that is not a go. It counts as one only when the car no longer brakes (a_ego >= GO_A_EGO_MIN)
    go = a_model > GO_A and not (v < STOP_KEEP_V and a_ego < GO_A_EGO_MIN)
    plan_stop = math.isfinite(low) and low < STOP_KEEP_V and not go
    back = False
    if self.copy_go:
      latch, back = self._go(v, a_model, stop or plan_stop)
      if latch:
        stop = plan_stop = False
      if back and not self.on:
        self._held = False  # the same start gives no new latch

    stop_open = plan_stop and v >= STOP_OPEN_V and a_model < STOP_OPEN_A
    # curve drop: a smaller drop than deep together with a curve that the model's path predicts (pred_lat, see pred_lat_accel)
    cd_margin = max(CURVE_DROP_ABS, CURVE_DROP_FRAC * v)
    cd_open = self.curve_drop and drop > cd_margin and pred_lat >= CURVE_DROP_LAT
    cd_keep = self.curve_drop and drop > CURVE_DROP_KEEP * cd_margin and pred_lat >= CURVE_DROP_LAT - CURVE_DROP_LAT_KEEP
    if not self.on:
      # _count: the triggers without curve drop (the gate as it was), _count_any: with it. Without curve drop they are equal
      self._count = self._count + 1 if (deep_open or curve_open or stop_open) else 0
      self._count_any = self._count_any + 1 if (deep_open or curve_open or stop_open or cd_open) else 0
      if stop or back or self._count_any >= self.open_n:
        self.on = True
        self.trigger = 'stop' if stop or back else 'deep' if deep_open else 'curve' if curve_open else 'plan stop' if stop_open else 'curve drop'
        # the curve drop opened it early: without it the gate would still be closed (see update while open)
        # (_count is kept: while early, the other triggers go on counting from here, as the closed gate without curve drop would)
        self._early = not (stop or back or self._count >= self.open_n)
        self._restart = False
        self._since_keep = 0
        self._hold_now = self.hold_n if (deep_open or curve_open or stop_open or cd_open) else self.stop_hold_n
        self._on_frames = 0
        self._onset = None
        self._onset_done = False
        self._edge(v, low, curve_offset, pred_lat)
    else:
      self._on_frames += 1
      if self._early:
        # braking must never be later or weaker than without curve drop: count the other triggers as the closed gate would, and at the frame
        # where they would open it, take their name and their onset (onset(): a stop trigger ends the ramp, deep or curve caps it)
        self._count = self._count + 1 if (deep_open or curve_open or stop_open) else 0
        if stop or self._count >= self.open_n:
          self.trigger = 'stop' if stop else 'deep' if deep_open else 'curve' if curve_open else 'plan stop'
          self._early = False
          self._restart = True
      if deep_keep or curve_keep or cd_keep:
        self._since_keep = 0
        self._hold_now = self.hold_n
      elif stop or plan_stop:
        self._since_keep = 0
        # a stop plan while the car still rolls (v >= STOP_KEEP_V) keeps the long hold: the plan's lowest speed wobbles around the margin
        self._hold_now = self.hold_n if (plan_stop and v >= STOP_KEEP_V) else self.stop_hold_n
      else:
        self._since_keep += 1
        if self._since_keep > self._hold_now:
          self.on = False
          self._count = 0
          self._count_any = 0
          self._early = False
          self._restart = False
          self._onset = None
          self._onset_done = False
          self._edge(v, low, curve_offset, pred_lat)
    if self._go_left and self.on and (stop or plan_stop):
      self._end_go("the model brakes", v)
    return self.on

  def onset(self, a_model: float, a_start: float) -> float:
    """the model's request with a gentle onset: call every frame after update(); equal to a_model while the gate is closed.
    The ramp is a transition only: from the gate-on edge until it first meets the model's request, then the model's request is followed directly.
    The stop triggers (shouldStop, stop plan) have no onset: at those speeds the distance to the line matters more than comfort.
    After a curve drop opened the gate early, the other triggers' own onset applies from the frame where they would have opened it (update)."""
    if self._base is not None:
      base_req = self._base.onset(a_model, a_start) if self._base.on else math.inf
      req = self._onset_plan_drop(a_model, a_start, base_req) if self.on else math.inf
      if self._plain is not None:
        plain_req = self._plain.onset(a_model, a_start)  # (every frame, also while it is closed)
        if self._plain.on:
          req = min(plain_req, req)  # (in this order a nan of the layer does not count)
      self._count_short(a_start, base_req, req)
      return req if self.on or self._plain_alone else a_model
    if not self.on or self._onset_done:
      return a_model
    if self.trigger in ('stop', 'plan stop'):
      self._onset_done = True
      return a_model
    if self._onset is None:
      self._onset = max(a_model, min(a_start, ONSET_START_MAX))
    else:
      self._onset = max(a_model, self._onset - self._onset_rate(a_model) * self.dt)
    if self._restart:  # a deep plan or a curve would open the gate now: the ramp is never above the start of their own fresh ramp
      self._onset = min(self._onset, max(a_model, min(a_start, ONSET_START_MAX)))
    self._restart = False
    if self._onset <= a_model:
      self._onset_done = True
    return self._onset

  @staticmethod
  def _onset_rate(a_model: float) -> float:
    return ONSET_JERK + ONSET_JERK_DEEP * max(0.0, -a_model - ONSET_DEEP_FROM)

  # ---- the plan drop mode (see the module text): this object is the new layer, self._base the gate without it
  def _open_plan_drop(self, by_drop: bool, keeps: bool = False) -> None:
    """the state of the new layer at an opening (and at a reset). by_drop: opened by the layer's own triggers, not by the base"""
    self._by_drop = by_drop
    self._since_drop = 0 if keeps else self.hold_n + 1  # frames since the layer's keep condition was met
    self._drop_count = 0
    self._req = math.inf     # the last request of onset() (inf = none yet)
    self._fading = True      # it has not met the model's request yet
    self._rate = 0.0         # m/s^3 of the hand-over
    self._release = 0        # frames of the hand-over back (0 = not in it) ...
    self._released = False   # ... which has met the planner's own request

  def _clear_short(self) -> None:
    self._work = 0.0         # m^2/s^2: acceleration times distance that this mode has taken and the car has not got back
    self.short = 0.0         # m/s: how much slower the car is at this place because of this mode (always 0 without it)
    self._closed_n = 0       # frames since the gate closed

  def _count_short(self, a_start: float, base_req: float, req: float) -> None:
    """once per frame: the planner's request without this mode is min(a_start, base_req), with it min(a_start, req)"""
    self._closed_n = 0 if self.on or self._plain_alone else self._closed_n + 1
    if self._v < PLAN_DROP_SHORT_V or self._closed_n * self.dt > PLAN_DROP_SHORT_S:
      self._clear_short()
      return
    a = min(a_start, req)
    take = max(min(a_start, base_req, 0.0) - a, 0.0)
    gain = max(min(a, self._a_sent) if math.isfinite(self._a_sent) else a, 0.0)  # (the car's own cruise law often sends less than the planner asks for)
    self._work = max(self._work + (take - gain) * self._v * self.dt, 0.0)
    self.short = math.sqrt(self._v * self._v + 2.0 * self._work) - self._v

  def _update_plan_drop(self, v_ego: float, plan_v, should_stop: bool, curve_offset: float, a_model: float, a_ego: float, pred_lat: float) -> bool:
    v = max(float(v_ego), 0.0)
    low = self.plan_min(plan_v)
    drop = v - low if math.isfinite(low) else 0.0
    self._v = v
    base_was = self._base.on
    base_on = self._base.update(v_ego, plan_v, should_stop, 0.0, a_model, a_ego)
    above = v > PLAN_DROP_ABS / OPEN_FRAC
    bend = False
    if self._curve is not None:
      self._offset = curve_offset = self._curve.update(above, v, pred_lat, self._pred_ahead)  # (the planner's own curve offset has no part in this mode)
      bend = self._curve.continues or self._offset < CURVE_KEEP
    keeps = above and (drop > PLAN_DROP_KEEP * PLAN_DROP_ABS or bend)
    self._lock = max(self._lock - 1, 0)
    if not self.on:
      by_plan = drop > PLAN_DROP_ABS
      self._drop_count = self._drop_count + 1 if above and (by_plan or self._offset < CURVE_ON) and not self._lock else 0
      if base_on or self._drop_count >= self.open_n:
        self.on = True
        self.trigger = self._base.trigger if base_on else 'plan drop' if by_plan else 'curve offset'
        self._on_frames = 0
        self._open_plan_drop(not base_on, keeps)
        self._edge(v, low, curve_offset, pred_lat)
      return self.on

    self._on_frames += 1
    if keeps or (self.trigger in SOFT_TRIGGERS and drop > max(KEEP_ABS, KEEP_FRAC * v)):
      self._since_drop = 0
    else:
      self._since_drop += 1
    if base_on:
      if not base_was:  # the base opens now: its name and its onset (onset() caps the request at the base's)
        if self._release:  # the ramp turns down again from where it is
          self._release = 0
          self._fading = True
        if self.trigger != self._base.trigger:
          self.trigger = self._base.trigger
          self._edge(v, low, curve_offset, pred_lat)
    elif self._release:
      self._release += 1
      if self._released or self._release > self.release_n:
        self._close_plan_drop(v, low, curve_offset, pred_lat)
    elif self._since_drop > self.hold_n and not (self._by_drop and self._on_frames < self.min_on_n):
      self._lock = self.min_off_n
      if self.trigger in SOFT_TRIGGERS:
        self._release = 1
        self._released = False
        self._log({"event": "stock-like cruise model gate release", "v_ego": round(v, 2),
                   "a_from": round(self._req, 2) if math.isfinite(self._req) else None,
                   "pred_ahead": round(self._pred_ahead, 2) if math.isfinite(self._pred_ahead) else None, "v_ref": self._log_v_ref(v),
                   "seconds_on": round(self._on_frames * self.dt, 1)})
      else:
        self._close_plan_drop(v, low, curve_offset, pred_lat)
    return self.on

  def _close_plan_drop(self, v: float, low: float, curve_offset: float, pred_lat: float) -> None:
    self.on = False
    self._drop_count = 0
    self._edge(v, low, curve_offset, pred_lat)

  def _update_plain(self, v_ego: float, plan_v, should_stop: bool, curve_offset: float, a_model: float, a_ego: float, pred_lat: float) -> bool:
    """plan_drop_curve, after the layer's update: the gate without the curve slowdown, on the same inputs. Returns: one of the two is open"""
    was = self._plain_alone
    self._plain_alone = self._plain.update(v_ego, plan_v, should_stop, curve_offset, a_model, a_ego, pred_lat) and not self.on
    if self._plain_alone:  # (the closed layer does not read these two)
      self.trigger, self._on_frames = self._plain.trigger, self._plain._on_frames
    if self._plain_alone != was and not self.on:  # (the layer logs its own openings)
      self._edge(max(float(v_ego), 0.0), self.plan_min(plan_v), self._offset, pred_lat)
    return self.on or self._plain_alone

  def _onset_plan_drop(self, a_model: float, a_start: float, base_req: float) -> float:
    """the request of the open layer"""
    if self._release:  # the hand-over back: the ramp, not the model's request
      if self._release == 1:
        self._req = min(self._req, a_start)
        self._rate = self._fade_rate(a_start - self._req)
      self._req = min(self._req + self._rate * self.dt, a_start)
      self._released = self._req >= a_start
      return self._req
    a_model += self._offset  # what the layer aims at (the base has had the model's own request)
    if not math.isfinite(self._req):  # the first frame
      req = base_req
      if self.trigger in SOFT_TRIGGERS:
        req = max(a_model, min(a_start, ONSET_START_MAX, self._a_sent if math.isfinite(self._a_sent) else math.inf))
        # (an offset that has just begun: the rate for its target, so that the whole hand-over takes about PLAN_DROP_FADE_S)
        self._rate = self._fade_rate(req - a_model + (max(self._offset - self._curve.target, 0.0) if self._curve is not None else 0.0))
    elif self._fading:
      req = max(a_model, self._req - (self._rate if self.trigger in SOFT_TRIGGERS else self._onset_rate(a_model)) * self.dt)
    else:
      req = a_model
    self._req = min(req, base_req)
    self._fading = self._fading and self._req > a_model
    return self._req

  @staticmethod
  def _fade_rate(gap: float) -> float:
    return min(max(gap / PLAN_DROP_FADE_S, PLAN_DROP_RATE_MIN), PLAN_DROP_RATE_MAX)

  def _log_v_ref(self, v: float) -> float | None:
    """the speed at which the curve slowdown judges the bend, when it is not the car's speed"""
    return round(self._curve.v_ref, 2) if self._curve is not None and self._curve.active and abs(self._curve.v_ref - v) >= 0.005 else None

  def _log(self, event: dict) -> None:
    if not self._mute:
      cloudlog.info(event)

  def _edge(self, v: float, low: float, curve_offset: float, pred_lat: float) -> None:
    if self._quiet:
      return
    # nan (a reset closed the gate: the planner left the engaged state) is logged as None
    def num(x, n):
      return round(float(x), n) if math.isfinite(x) else None
    on = self.on or self._plain_alone
    cloudlog.info({"event": "stock-like cruise model gate", "on": on, "trigger": self.trigger if on else "",
                   "v_ego": num(v, 2), "plan_min": num(low, 2), "curve_offset": num(curve_offset, 3), "pred_lat": num(pred_lat, 2),
                   "pred_ahead": num(self._pred_ahead, 2), "v_ref": self._log_v_ref(v),
                   "seconds_on": round(self._on_frames * DT, 1) if not on else 0.0} | ({"plain": True} if on and not self.on else {}))
