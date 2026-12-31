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

The copy decides the go (live tune key "copy_go", off by default; a test version, user decision of 12-30). The car controller may start the car behind a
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


def pred_lat_accel(model, roll: float) -> float:
  """the largest predicted lateral acceleration |v * yaw_rate - g * roll| over the model's points before LOOKAHEAD_S: the value that
  CurveSpeed.update compares with its MAX_LAT_ACCEL, from the same inputs (modelV2 and the planner's roll). 0 when there is none"""
  best = 0.0
  for t, v, yaw_rate in zip(model.position.t, model.velocity.x, model.orientationRate.z, strict=False):
    lat = abs(v * yaw_rate - ACCELERATION_DUE_TO_GRAVITY * roll)
    if t < LOOKAHEAD_S and lat > best:  # (nan is never larger)
      best = lat
  return float(best)


class StockAccModelGate:
  def __init__(self, dt: float = DT, curve_drop: bool = True, copy_go: bool = False):
    self.open_n = max(1, round(OPEN_S / dt))
    self.curve_drop = curve_drop
    self.copy_go = copy_go
    self.dt = dt
    self.hold_n = round(HOLD_S / dt)
    self.stop_hold_n = round(STOP_HOLD_S / dt)
    self.reset()

  def reset(self) -> None:
    if getattr(self, 'on', False):
      self.on = False
      self._edge(math.nan, math.nan, math.nan, math.nan)
    self.on = False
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

  def watch_car(self, stopping: bool, a_sent: float, gas: bool, lead_present: bool, lead_d: float) -> None:
    """copy_go, every frame before update(). stopping: LongControl's state; a_sent: the request that the car controller sent (nan = not known); gas: the
    driver's accelerator; lead_*: the planner's lead"""
    a_sent = round(float(a_sent), 3)  # (carOutput has 32-bit floats: a sent 0.05 reads as 0.0500000007)
    self._held = stopping and (self._held or a_sent <= GO_SENT_A)  # (a request that is still falling when a stop begins is no start)
    self._car_goes = self._held and a_sent > GO_SENT_A and not gas and lead_present and lead_d < GO_MAX_D
    self._lead = bool(lead_present)
    if gas:
      self._end_go("accelerator", math.nan)

  def _end_go(self, why: str, v: float) -> None:
    if self._go_left:
      cloudlog.info({"event": "stock-like cruise go latch", "on": False, "why": why, "v_ego": round(v, 2) if math.isfinite(v) else None,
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
      cloudlog.info({"event": "stock-like cruise go latch", "on": True, "v_ego": round(v, 2), "a_model": round(float(a_model), 2)})
    return self._go_left > 0 and a_model > GO_VETO_A, back

  @staticmethod
  def plan_min(plan_v) -> float:
    """lowest planned speed from PLAN_FROM_IDX on (nan when there is no usable plan)"""
    plan = list(plan_v)  # a capnp list reader does not take a slice
    if len(plan) <= PLAN_FROM_IDX:
      return math.nan
    low = min(plan[PLAN_FROM_IDX:])
    return float(low) if math.isfinite(low) else math.nan

  def update(self, v_ego: float, plan_v, should_stop: bool, curve_offset: float, a_model: float, a_ego: float, pred_lat: float = 0.0) -> bool:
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
    if not self.on or self._onset_done:
      return a_model
    if self.trigger in ('stop', 'plan stop'):
      self._onset_done = True
      return a_model
    if self._onset is None:
      self._onset = max(a_model, min(a_start, ONSET_START_MAX))
    else:
      rate = ONSET_JERK + ONSET_JERK_DEEP * max(0.0, -a_model - ONSET_DEEP_FROM)
      self._onset = max(a_model, self._onset - rate * self.dt)
    if self._restart:  # a deep plan or a curve would open the gate now: the ramp is never above the start of their own fresh ramp
      self._onset = min(self._onset, max(a_model, min(a_start, ONSET_START_MAX)))
    self._restart = False
    if self._onset <= a_model:
      self._onset_done = True
    return self._onset

  def _edge(self, v: float, low: float, curve_offset: float, pred_lat: float) -> None:
    # nan (a reset closed the gate: the planner left the engaged state) is logged as None
    def num(x, n):
      return round(float(x), n) if math.isfinite(x) else None
    cloudlog.info({"event": "stock-like cruise model gate", "on": self.on, "trigger": self.trigger if self.on else "",
                   "v_ego": num(v, 2), "plan_min": num(low, 2), "curve_offset": num(curve_offset, 3), "pred_lat": num(pred_lat, 2),
                   "seconds_on": round(self._on_frames * DT, 1) if not self.on else 0.0})
