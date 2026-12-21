"""
Controller 4 (HyundaiStockLikeAcc = 3): the gate that decides when the driving model's request counts.

The tuned cruise law of controller 4 drives to the set speed. The driving model's request may only slow the car when the model plans a
slowdown for something: a stop (a stop sign, a red light, a queue), a curve, or slow traffic ahead. When the model merely prefers a speed
below the set speed, the gate stays closed and the car drives to the set speed.

The gate reads the model's 10 s speed plan (modelV2.velocity.x on ModelConstants.T_IDXS). A "preference" plan settles on a plateau and
drops modestly below the speed of the car. A stop, queue or slow-traffic plan drops deep (toward zero). Triggers:
  stop   the model's own action.shouldStop (it is raised only when the car is nearly stopped: it holds the stop, it does not give lead time)
  deep   the lowest planned speed from ~1 s to 10 s is below the car's speed by more than max(OPEN_ABS, OPEN_FRAC * v), held for OPEN_S
  curve  the curve offset (CurveSpeed) is below CURVE_ON, held for OPEN_S
  curve drop  both signs of a curve at lower thresholds, held for OPEN_S: the plan's drop (as for deep) exceeds max(CURVE_DROP_ABS,
             curve_drop_frac * v) AND the model's path predicts a lateral acceleration (pred_lat_accel(): CurveSpeed's per-point value, the
             largest within its look-ahead) of at least curve_drop_lat. Keeps while drop > max(0.75 * CURVE_DROP_ABS, 0.75 * curve_drop_frac * v)
             and pred_lat >= curve_drop_lat - CURVE_DROP_LAT_KEEP. It does not use the curve offset, so it also works when Smart Cruise
             Control Vision replaces CurveSpeed. Live tune (planner start): "curve_drop" (switch, on), "curve_drop_frac" (0.08),
             "curve_drop_lat" (2.2 m/s^2), params.curve_drop_from_tune. Off, the gate is the gate without it, frame for frame.
             TEST mode "curve_lat_only" (off): the drop is not needed, pred_lat alone opens (>= curve_drop_lat) and keeps (>= curve_drop_lat -
             CURVE_DROP_LAT_KEEP); the trigger is named 'curve lat' and is the curve drop in every other way (onset, the guard below)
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

Known behaviour: GO_A (+0.1 m/s^2, the gate lets go of a stop) is above the tuned law's own restart request (RESTART_A 0.05). While the gate is
open at standstill the request is therefore 0.05 to 0.1, so a gentle creep that the model asks for is possible.

Constants were chosen on 12-18/12-19 drives (study of 2026-12-19, see the commit message): no live tune, no capnp field. The curve drop
(12-21 twisty-road study) is the exception: its switch and two thresholds are in the live tune.
Pure Python, no openpilot imports but the logger and two constants, so the tests and the replay scripts can use it alone.
"""
import math

from opendbc.sunnypilot.car.hyundai.stock_acc.params import CURVE_DROP_FRAC, CURVE_DROP_LAT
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
CURVE_DROP_ABS = 1.0       # m/s, the least drop of the curve drop trigger (its fraction and lateral acceleration: the live tune, params.py)
CURVE_DROP_KEEP = 0.75     # the curve drop keeps while the drop exceeds this share of its opening margin ...
CURVE_DROP_LAT_KEEP = 0.3  # m/s^2, ... and the predicted lateral acceleration is at most this much below its opening level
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
  def __init__(self, dt: float = DT, curve_drop: bool = True, curve_drop_frac: float = CURVE_DROP_FRAC, curve_drop_lat: float = CURVE_DROP_LAT,
               curve_lat_only: bool = False):
    self.open_n = max(1, round(OPEN_S / dt))
    self.curve_drop = curve_drop
    self.curve_drop_frac = curve_drop_frac
    self.curve_drop_lat = curve_drop_lat
    self.curve_lat_only = curve_lat_only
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

    stop_open = plan_stop and v >= STOP_OPEN_V and a_model < STOP_OPEN_A
    # curve drop: a smaller drop than deep together with a curve that the model's path predicts (pred_lat, see pred_lat_accel)
    cd_margin = max(CURVE_DROP_ABS, self.curve_drop_frac * v)
    # (test mode curve_lat_only: the drop is not needed)
    cd_open = self.curve_drop and (self.curve_lat_only or drop > cd_margin) and pred_lat >= self.curve_drop_lat
    cd_keep = self.curve_drop and (self.curve_lat_only or drop > CURVE_DROP_KEEP * cd_margin) and pred_lat >= self.curve_drop_lat - CURVE_DROP_LAT_KEEP
    if not self.on:
      # _count: the triggers without curve drop (the gate as it was), _count_any: with it. Without curve drop they are equal
      self._count = self._count + 1 if (deep_open or curve_open or stop_open) else 0
      self._count_any = self._count_any + 1 if (deep_open or curve_open or stop_open or cd_open) else 0
      if stop or self._count_any >= self.open_n:
        self.on = True
        self.trigger = 'stop' if stop else 'deep' if deep_open else 'curve' if curve_open else 'plan stop' if stop_open else \
                       'curve lat' if self.curve_lat_only else 'curve drop'
        # the curve drop opened it early: without it the gate would still be closed (see update while open)
        # (_count is kept: while early, the other triggers go on counting from here, as the closed gate without curve drop would)
        self._early = not (stop or self._count >= self.open_n)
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
