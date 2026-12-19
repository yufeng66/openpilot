"""
Controller 4 (HyundaiStockLikeAcc = 3): the gate that decides when the driving model's request counts.

The Tuned cruise (controller 3) drives to the set speed. The driving model's request may only slow the car when the model plans a
slowdown for something: a stop (a stop sign, a red light, a queue), a curve, or slow traffic ahead. When the model merely prefers a speed
below the set speed, the gate stays closed and the car drives to the set speed.

The gate reads the model's 10 s speed plan (modelV2.velocity.x on ModelConstants.T_IDXS). A "preference" plan settles on a plateau and
drops modestly below the speed of the car. A stop, queue or slow-traffic plan drops deep (toward zero). Triggers:
  stop   the model's own action.shouldStop (it is raised only when the car is nearly stopped: it holds the stop, it does not give lead time)
  deep   the lowest planned speed from ~1 s to 10 s is below the car's speed by more than max(OPEN_ABS, OPEN_FRAC * v), held for OPEN_S
  curve  the curve offset (CurveSpeed) is below CURVE_ON, held for OPEN_S
The gate opens on a trigger and closes after the plan has been inside the smaller release margins for HOLD_S (hysteresis plus hold). When
only the model's shouldStop keeps it open (the car stands), it closes STOP_HOLD_S after the model lets go: the car must not wait for the
model's slow restart when the Tuned cruise wants to go (a lead drives off).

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
STOP_HOLD_S = 0.3          # ... when that frame was kept by the model's shouldStop alone
CURVE_ON = -0.05           # m/s^2 of curve offset that opens the gate
CURVE_KEEP = -0.02


class StockAccModelGate:
  def __init__(self, dt: float = DT):
    self.open_n = max(1, round(OPEN_S / dt))
    self.hold_n = round(HOLD_S / dt)
    self.stop_hold_n = round(STOP_HOLD_S / dt)
    self.reset()

  def reset(self) -> None:
    self.on = False
    self.trigger = ''
    self._count = 0
    self._since_keep = 0
    self._hold_now = 0
    self._on_frames = 0

  @staticmethod
  def plan_min(plan_v) -> float:
    """lowest planned speed from PLAN_FROM_IDX on (nan when there is no usable plan)"""
    plan = list(plan_v)  # a capnp list reader does not take a slice
    if len(plan) <= PLAN_FROM_IDX:
      return math.nan
    low = min(plan[PLAN_FROM_IDX:])
    return float(low) if math.isfinite(low) else math.nan

  def update(self, v_ego: float, plan_v, should_stop: bool, curve_offset: float) -> bool:
    v = max(float(v_ego), 0.0)
    low = self.plan_min(plan_v)
    drop = v - low if math.isfinite(low) else 0.0  # no plan: no deep trigger
    deep_open = drop > max(OPEN_ABS, OPEN_FRAC * v)
    deep_keep = drop > max(KEEP_ABS, KEEP_FRAC * v)
    curve_open = curve_offset < CURVE_ON
    curve_keep = curve_offset < CURVE_KEEP
    stop = bool(should_stop)

    if not self.on:
      self._count = self._count + 1 if (deep_open or curve_open) else 0
      if stop or self._count >= self.open_n:
        self.on = True
        self.trigger = 'stop' if stop else 'deep' if deep_open else 'curve'
        self._since_keep = 0
        self._hold_now = self.hold_n if (deep_open or curve_open) else self.stop_hold_n
        self._on_frames = 0
        self._edge(v, low, curve_offset)
    else:
      self._on_frames += 1
      if deep_keep or curve_keep:
        self._since_keep = 0
        self._hold_now = self.hold_n
      elif stop:
        self._since_keep = 0
        self._hold_now = self.stop_hold_n
      else:
        self._since_keep += 1
        if self._since_keep > self._hold_now:
          self.on = False
          self._count = 0
          self._edge(v, low, curve_offset)
    return self.on

  def _edge(self, v: float, low: float, curve_offset: float) -> None:
    cloudlog.info({"event": "stock-like cruise model gate", "on": self.on, "trigger": self.trigger if self.on else "",
                   "v_ego": round(v, 2), "plan_min": round(low, 2) if math.isfinite(low) else None,
                   "curve_offset": round(float(curve_offset), 3), "seconds_on": round(self._on_frames * DT, 1) if not self.on else 0.0})
