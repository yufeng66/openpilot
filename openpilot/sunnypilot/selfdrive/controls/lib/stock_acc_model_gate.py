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

When the gate opens on a deep plan or a curve, the model's request does not cut an ongoing acceleration at once: onset() starts it at the
planner's own request (the cruise law's, at most ONSET_START_MAX) and lets it fall to the model's request at ONSET_JERK, faster the deeper
the request (plus ONSET_JERK_DEEP per m/s^2 below -ONSET_DEEP_FROM, so there is no cliff). It is a transition only: once the ramp has met the
model's request, the model's request is followed directly. The stop triggers have no onset. The planner cannot see the request that
the car controller's tuned law sends (it differs from the car's own acceleration by up to 1 m/s^2), so the ramp starts high and the car
controller's lower-of-two rule hides it until it falls below the tuned law's own request. Closing is unchanged.

Known behaviour: GO_A (+0.1 m/s^2, the gate lets go of a stop) is above the tuned law's own restart request (RESTART_A 0.05). While the gate is
open at standstill the request is therefore 0.05 to 0.1, so a gentle creep that the model asks for is possible.

Constants were chosen on 12-18/12-19 drives (study of 2026-12-19, see the commit message): no live tune, no capnp field.
Pure Python, no openpilot imports but the logger, so the tests and the replay scripts can use it alone.
"""
import math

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


class StockAccModelGate:
  def __init__(self, dt: float = DT):
    self.open_n = max(1, round(OPEN_S / dt))
    self.dt = dt
    self.hold_n = round(HOLD_S / dt)
    self.stop_hold_n = round(STOP_HOLD_S / dt)
    self.reset()

  def reset(self) -> None:
    if getattr(self, 'on', False):
      self.on = False
      self._edge(math.nan, math.nan, math.nan)
    self.on = False
    self.trigger = ''
    self._count = 0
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

  def update(self, v_ego: float, plan_v, should_stop: bool, curve_offset: float, a_model: float, a_ego: float) -> bool:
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
    if not self.on:
      self._count = self._count + 1 if (deep_open or curve_open or stop_open) else 0
      if stop or self._count >= self.open_n:
        self.on = True
        self.trigger = 'stop' if stop else 'deep' if deep_open else 'curve' if curve_open else 'plan stop'
        self._since_keep = 0
        self._hold_now = self.hold_n if (deep_open or curve_open or stop_open) else self.stop_hold_n
        self._on_frames = 0
        self._onset = None
        self._onset_done = False
        self._edge(v, low, curve_offset)
    else:
      self._on_frames += 1
      if deep_keep or curve_keep:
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
          self._onset = None
          self._onset_done = False
          self._edge(v, low, curve_offset)
    return self.on

  def onset(self, a_model: float, a_start: float) -> float:
    """the model's request with a gentle onset: call every frame after update(); equal to a_model while the gate is closed.
    The ramp is a transition only: from the gate-on edge until it first meets the model's request, then the model's request is followed directly.
    The stop triggers (shouldStop, stop plan) have no onset: at those speeds the distance to the line matters more than comfort."""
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
    if self._onset <= a_model:
      self._onset_done = True
    return self._onset

  def _edge(self, v: float, low: float, curve_offset: float) -> None:
    # nan (a reset closed the gate: the planner left the engaged state) is logged as None
    def num(x, n):
      return round(float(x), n) if math.isfinite(x) else None
    cloudlog.info({"event": "stock-like cruise model gate", "on": self.on, "trigger": self.trigger if self.on else "",
                   "v_ego": num(v, 2), "plan_min": num(low, 2), "curve_offset": num(curve_offset, 3),
                   "seconds_on": round(self._on_frames * DT, 1) if not self.on else 0.0})
