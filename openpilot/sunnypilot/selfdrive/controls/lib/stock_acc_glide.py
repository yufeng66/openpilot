"""
Controller 4 (HyundaiStockLikeAcc = 3): the glide before a planned slowdown, the planner's side.

Why: before a stop the driver lifts off the accelerator early (about 100 to 110 m before a STOP sign), lets the car slow by the engine's drag
(about 0.3 m/s^2, no brake light) and brakes later (55 to 70 m). Controller 4 kept nearly its speed until its early braking began at about 63 m
(study of 2026-12-22, untracked/c3x_logs_2026-12-22/analysis_glide_lag). The model gate (stock_acc_model_gate.py, trigger 'deep') sees the
planned slowdown about 1 s before the model's own request brakes. The glide uses that time.

What it does: a light request of -level (default 0.30 m/s^2, live tune "glide_a") from the moment the gate shows a deep plan. The planner takes
the lowest of its own request, the hold after urgent braking and this one as its last step, so the glide can only lower what is sent. All other
rules (the gate, the stop target, urgent braking, the curve speed rule) do not see its request; they see only a slower car. The one exception: the
stop target's arming test gets `short` (below).

  start  the gate is open with the trigger 'deep', the plan's lowest speed is below the car's speed by more than the gate's own opening margin,
         no lead nearer than LEAD_D, the speed is in V_MIN .. V_MAX, and the glide has not used up TAKE_MAX in this opening of the gate
  on     the request falls from the planner's own request at FALL_JERK to -level and stays there
  end    the plan is outside the gate's keep margin, or the gate is closed, for PLAN_OFF_S; a lead for LEAD_ON_S; the speed is below V_END; or
         the glide has taken TAKE_MAX. The request then rises at RISE_JERK until it meets the planner's own request: no jump
  clear  the driver's accelerator (or override) and every reset of the planner remove it at once

Limits, and why both are needed: the early braking of the stop target (stock_acc_stop_target.py, rule H) arms only above 6 m/s. A glide that slows
the car below that speed before the plan shows the stop would take the early braking away. So a glide starts only above V_MIN, and it takes at most
TAKE_MAX of speed in one opening of the gate. This limits the drop of the car's speed: braking that the planner asks for by itself does not count,
and a positive request that the glide cuts does not count either (only the part of the glide below 0 does). In 1773 constructed approaches of the
study V_MIN alone left 7 cases that were faster at the stop place and 2 lost stops; with both limits there were none.

`short`: the two limits are not enough when the model itself already asks for a light braking (-0.1 to -0.3): both slow the car, and it can be below
6 m/s before the plan shows the stop, where it would have been above without the glide (review of 12-22: 41 of 270 approaches lost their stop). So
the glide keeps `short`, how much slower the car is because of glides, at the same place on the road (m/s). It is kept as an energy per mass
(acceleration times distance), because the same braking after the glide widens the gap in speed as the car gets slower: 1.5 m/s taken at 8 m/s are
2.1 m/s at 5. It grows by what the glide takes and falls by what the car is then asked to speed up. The stop target adds `short` to the car's
speed in the arming test of its rule H, and nowhere else. It outlives the gate and the cap: a plan that leaves and comes back finds the same slower
car. The driver's accelerator, a reset and a standstill clear it.

Switches (live tune HyundaiStockAccTune, read at the planner's start, params.glide_from_tune): "glide" (on by default) and "glide_a". Pure Python:
the gate's margins, the logger and math only, so the tests and the replay scripts can use it alone.
"""
import math

from opendbc.sunnypilot.car.hyundai.stock_acc.params import GLIDE_A
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_model_gate import KEEP_ABS, KEEP_FRAC, OPEN_ABS, OPEN_FRAC, StockAccModelGate

DT = 0.05          # the planner's step (DT_MDL)
V_MIN = 8.0        # m/s, a glide starts only above this speed (2 m/s above the arming speed of the early braking) ...
V_MAX = 18.0       # m/s, ... and not above this one (the early braking's own upper limit)
TAKE_MAX = 1.5     # m/s, the most speed that the glide may take in one opening of the gate
FALL_JERK = 1.0    # m/s^3, the fall of the request
RISE_JERK = 0.8    # m/s^3, its rise after the end
PLAN_OFF_S = 0.5   # s, the glide ends after the plan has shown no deep slowdown for this long
LEAD_D = 80.0      # m, a radar lead nearer than this blocks a start at once (the stop target uses the same distance) ...
LEAD_ON_S = 0.2    # s, ... and ends a glide after this long
V_END = 1.0        # m/s, the glide ends below this speed
SHORT_MAX = 2.0    # m/s, the most that `short` may be: without a limit the early braking could arm in a slow turn (4 to 5 m/s) where the car
                   # without the glide would not be faster any more (review of 2026-12-22: 2.0 costs no stop in the constructed approaches)


class StockAccGlide:
  """Call update() once per planner frame while the planner is engaged, reset() when it is not."""

  def __init__(self, level: float = GLIDE_A, dt: float = DT):
    self.level = level
    self.dt = dt
    self.plan_off_n = round(PLAN_OFF_S / dt)
    self.lead_on_n = round(LEAD_ON_S / dt)
    self.active = False
    self.reset()

  def reset(self) -> None:
    self._clear('reset')
    self.taken = 0.0         # m/s: the speed that the glide took in this opening of the gate
    self._clear_short()

  def _clear_short(self) -> None:
    self._work = 0.0         # m^2/s^2: acceleration times distance that glides have taken and the car has not got back
    self.short = 0.0         # m/s: how much slower the car is at this place because of glides (for the stop target's arming test)

  def _clear(self, reason: str) -> None:
    """removes the request at once"""
    if self.active:
      self._end(reason, math.nan)
    self.request = math.inf  # the request (rate limited); inf = none. It is finite while the glide is on and while it rises after the end
    self._plan_off = 0       # frames in a row in which the plan shows no deep slowdown (or the gate is closed)
    self._lead_count = 0     # frames in a row with a lead

  def update(self, v_ego: float, gate_on: bool, trigger: str, plan_v, lead_present: bool, lead_d: float, a_base: float, driver_accel: bool) -> float:
    """v_ego: carState.vEgo; gate_on, trigger: the model gate of this frame; plan_v: modelV2.velocity.x; lead_present, lead_d:
    radarState.leadOne.present and dRel; a_base: the request that the planner sends without the glide; driver_accel: accelerator pressed or
    override. Returns the glide's request (inf: none); the caller takes the lower of it and a_base."""
    if driver_accel or not math.isfinite(v_ego) or not math.isfinite(a_base):
      self._clear('driver' if driver_accel else 'bad input')
      if driver_accel:
        self._clear_short()
      return self.request

    # the plan's drop below the car's speed, as in the gate (no usable plan: no drop)
    v = max(float(v_ego), 0.0)
    low = StockAccModelGate.plan_min(plan_v)
    drop = v - low if math.isfinite(low) else 0.0
    lead = bool(lead_present) and not lead_d >= LEAD_D  # a lead with no distance (NaN) counts as near
    self._lead_count = self._lead_count + 1 if lead else 0

    if self.active:
      planned = gate_on and drop > max(KEEP_ABS, KEEP_FRAC * v)
      self._plan_off = 0 if planned else self._plan_off + 1
      reason = 'plan' if self._plan_off >= self.plan_off_n else 'lead' if self._lead_count >= self.lead_on_n else 'slow' if v < V_END else \
               'cap' if self.taken >= TAKE_MAX else ''
      if reason:
        self._end(reason, v)
    else:
      if not gate_on:
        self.taken = 0.0
      if gate_on and trigger == 'deep' and drop > max(OPEN_ABS, OPEN_FRAC * v) and not lead and V_MIN < v <= V_MAX and self.taken < TAKE_MAX:
        self.active = True
        self._plan_off = 0
        # from the planner's own request (or from the rise of an earlier glide): no step. When that is deeper than the level the glide is hidden
        self.request = min(self.request, max(a_base, -self.level))
        self._log(True, '', v)

    if self.active:
      self.request = max(-self.level, self.request - FALL_JERK * self.dt)
    elif self.request < math.inf:
      self.request += RISE_JERK * self.dt
      if self.request >= a_base:
        self.request = math.inf
    take = max(min(a_base, 0.0) - self.request, 0.0) * self.dt
    self.taken += take
    # (the car speeds up again by the request that is sent, not by a_base: while the glide is the lower one the car does not speed up)
    self._work = max(self._work + (take - max(min(a_base, self.request), 0.0) * self.dt) * v, 0.0)
    self.short = min(math.sqrt(v * v + 2.0 * self._work) - v, SHORT_MAX)
    if v < V_END:
      self._clear_short()
    return self.request

  def _end(self, reason: str, v: float) -> None:
    self.active = False
    self._log(False, reason, v)

  def _log(self, on: bool, reason: str, v: float) -> None:
    cloudlog.info({"event": "stock-like cruise glide", "on": on, "reason": reason, "v_ego": round(v, 2) if math.isfinite(v) else None,
                   "taken": round(self.taken, 2) if not on else 0.0})
