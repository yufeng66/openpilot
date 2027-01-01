"""
Stock+Model (HyundaiStockLikeAcc = 3): the curve speed rule, a last resort that brakes for a curve by this car's steering limit.

The driving model plans sharp curves at 2.0-3.3 m/s^2 of lateral acceleration; this car's steering gives about 2.0-2.3 (12-21 twisty-road
drives). The rule reads the model's path (the same inputs as the gate's pred_lat_accel) and asks for the braking that brings the car to the
speed at which each point of the path would need at most the limit LIM_i of lateral acceleration. It ONLY LOWERS the planner's request: the
planner sends min(its own request, the rule's request) while the rule is active. Live tune (planner start): the switch
"curve_speed" (off by default since 2027-01-01, because the gate's plan drop mode handles curves; {"curve_speed": true} switches the rule on).

The limit of point i (12-21: this car's steering is weaker at low speed, and the points less than 0.5 s ahead are noisy). In words: a curve ahead
is planned for the lower of LAT and SHARE of the steering; the road up to T_NEAR ahead may take TOL more, which fades out by T_FAR.
  F(v) = the learned lateral acceleration factor at the speed v, the table the steering controller uses (set_steer_table), clipped to F_MIN..F_MAX
  w_i = 1 up to t_i = T_NEAR, linear to 0 at T_FAR;  plan = min(LAT, SHARE * F(v_i));  LIM_i = min(plan * (1 + TOL * w_i), CEIL * F(v_i))
v_i is the allowed speed itself (below), so it is solved in FIX_STEPS steps, downward from the speed that LAT * (1 + TOL * w_i) allows.
Fallback: without a usable table LIM_i = LAT for every point (one fixed limit, no allowance). This is the case on a car without the speed-dependent
steering learner and with neural network lateral control, whose controller does not use the table.

Each frame, from the path points i with 0 < t_i < LOOKAHEAD_S:
  k_i = |yaw_rate_i| / max(planned speed_i, 3); allowed speed v_i^2 = max(LIM_i + sign(yaw_rate_i) * g * roll, 0.3) / max(k_i, 1e-5)
  (the bank as in pred_lat_accel: lat = v * yaw_rate - g * roll); d_i = path distance to point i (trapezoid of the planned speed, at least
  max(5 m, v_ego * T_MIN): near points act as a speed controller with a time constant of about T_MIN); a_i = (v_i^2 - v_ego^2) / (2 d_i);
  a_need = the lowest a_i. A positive a_need is the acceleration the path still allows; without a usable point it is A_FREE.
States: inactive -> active (a_need < START_A for START_S, only at START_V or faster) -> inactive. While active the request rq moves toward
max(a_need, -cap) by at most jerk * dt per frame in both directions: in a long curve it holds the request at what the path allows (about 0 at
the allowed speed), so the car is not handed back to the cruise law inside the curve. A rising rq stops at the planner's own request a_other
(a_other below rq never pulls rq down). The rule ends when rq >= a_other AND a_need > END_A have held for END_S: the release is rq rising at
the jerk limit, and a path that flickers to "no need" for less than END_S leaves the rule waiting at a_other, ready to lower the request at once.
rq starts at min(a_other, max(a_ego, 0)), but never below its own target max(a_need, -cap). Reset (inactive at once): the planner's reset and
the driver's accelerator.
Input that is not finite, or no path, gives a_need = A_FREE (an active rule rises at the jerk limit and ends; it never steps).
Pure Python, no openpilot imports but the logger and the gate's constants.
"""
import math
from bisect import bisect_right
from itertools import pairwise

from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY
from openpilot.common.swaglog import cloudlog
from openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_model_gate import DT, LOOKAHEAD_S

LAT = 1.8            # m/s^2, the lateral acceleration allowed in a curve
CAP = 2.0            # m/s^2, the strongest braking the rule asks
JERK = 1.0           # m/s^3, the most its request changes (a faster one would only run ahead of the car: the car controller lets a braking
                     # request fall at 1.0 m/s^3 down to 1.5 m/s^2 of braking and at 1.4 to 1.9 beyond)
SHARE = 0.80         # the part of the car's steering (the learned lateral acceleration factor at the speed) that a curve ahead may need
TOL = 0.10           # the part more that the road right ahead may need
V_PLAN_MIN = 3.0     # m/s, the planned speed below which the curvature is taken at this speed
NUM_MIN = 0.3        # m/s^2, the least lateral acceleration allowed after the bank
K_MIN = 1e-5         # 1/m
D_MIN = 5.0          # m, the least distance to a point ...
T_MIN = 0.5          # s ... and at least v_ego * T_MIN
A_FREE = 3.0         # m/s^2, a_need without a usable point: above every request the planner can make (ACCEL_MAX 2.0)
START_A = -0.3       # m/s^2, a_need below this ...
START_S = 0.25       # s ... this long starts the rule
START_V = 11.2       # m/s (25 mph): the rule never starts below this (turns at intersections); once started it goes on below it
END_A = -0.05        # m/s^2, the rule ends when a_need is above this and rq has risen to the planner's own request ...
END_S = 1.0          # s ... for this long without a break (a path that flickers to "no need" for less leaves the rule active)
T_NEAR = 0.5         # s, points up to here get the whole allowance TOL ...
T_FAR = 1.0          # s ... and points from here on none of it
F_MIN, F_MAX = 1.5, 4.0  # m/s^2, the range the learned lateral acceleration factor is clipped to
CEIL = 0.98          # no point may need more than this share of the steering, with the allowance
FIX_STEPS = 5        # steps of the solution for the allowed speed


class StockAccCurveSpeed:
  def __init__(self, dt: float = DT, steer: bool = True, lat: float = LAT, cap: float = CAP, jerk: float = JERK, share: float = SHARE, tol: float = TOL):
    # steer: the caller hands over the steering table (set_steer_table); the numbers are arguments for the tests
    self.lat, self.cap, self.jerk, self.dt = lat, cap, jerk, dt
    self.share, self.tol, self.steer = share, tol, steer
    self.table: tuple[list[float], list[float]] | None = None  # the steering table in use: speeds (m/s), factors (m/s^2)
    self._table_logged: bool | None = None
    self.start_n = max(1, round(START_S / dt))
    self.end_n = max(1, round(END_S / dt))
    self.state = 'inactive'
    self.reset()

  @property
  def active(self) -> bool:
    return self.state != 'inactive'

  def reset(self) -> None:
    if self.state != 'inactive':
      self.state = 'inactive'
      self._edge(math.nan, math.nan)
    self.state = 'inactive'
    self.rq = 0.0
    self.a_need = A_FREE
    self.worst = (math.nan, math.nan, math.nan)  # allowed speed, curvature, distance of the most demanding point
    self.worst_lim = (math.nan, math.nan)  # its limit and its weight (0 without the steering table: no allowance)
    self._on_count = 0
    self._end_count = 0
    self._frames = 0
    self._rq_min = 0.0

  def set_steer_table(self, speeds, factors) -> None:
    """the learned lateral acceleration factor by speed, as the steering controller uses it. A table that is not usable (empty, different lengths, a
    value that is not finite, speeds that do not rise) gives the fallback until the next usable one. Never raises"""
    table = None
    try:
      vs, fs = [float(x) for x in speeds], [float(x) for x in factors]
      if vs and len(vs) == len(fs) and all(math.isfinite(x) for x in vs + fs) and all(a < b for a, b in pairwise(vs)):
        table = (vs, fs)
    except Exception:  # not numbers, not a list, ...
      table = None
    self.table = table
    used = self.table is not None
    if used != self._table_logged:
      self._table_logged = used
      cloudlog.info({"event": "stock-like cruise curve speed table", "steer": used})

  def _factor(self, v: float) -> float:
    vs, fs = self.table
    i = bisect_right(vs, v)
    f = fs[0] if i == 0 else fs[-1] if i == len(vs) else fs[i - 1] + (fs[i] - fs[i - 1]) * (v - vs[i - 1]) / (vs[i] - vs[i - 1])
    return min(max(F_MIN, f), F_MAX)  # (this order gives F_MIN for nan)

  def _allowed(self, bank: float, k: float, w: float) -> tuple[float, float]:
    """(allowed speed squared, limit) of a point: the bank term, the curvature, the weight of the allowance"""
    more = 1.0 + self.tol * w
    lim = self.lat * more
    va2 = max(lim + bank, NUM_MIN) / k
    for _ in range(FIX_STEPS):
      f = self._factor(math.sqrt(va2))
      lim = min(min(self.lat, self.share * f) * more, CEIL * f)
      va2 = max(lim + bank, NUM_MIN) / k
    return va2, lim

  def need(self, model, roll: float, v_ego: float) -> float:
    """a_need of this frame (A_FREE when there is no usable point); keeps the most demanding point in self.worst and self.worst_lim"""
    g = ACCELERATION_DUE_TO_GRAVITY
    best, worst, worst_lim = A_FREE, (math.nan, math.nan, math.nan), (math.nan, math.nan)
    if not (math.isfinite(v_ego) and math.isfinite(roll)):
      self.worst, self.worst_lim = worst, worst_lim
      return A_FREE
    v_now = max(v_ego, 0.0)
    v2 = v_now * v_now  # (not ** 2: that raises OverflowError on an absurd speed, and the planner must never raise)
    d_min = max(D_MIN, max(v_ego, 0.0) * T_MIN)
    d, t0, v0 = 0.0, None, None
    for t, v, yaw_rate in zip(model.position.t, model.velocity.x, model.orientationRate.z, strict=False):
      if not (math.isfinite(t) and math.isfinite(v) and math.isfinite(yaw_rate)):
        break  # (the distance to later points is unknown)
      if t0 is not None:
        d += 0.5 * (v + v0) * (t - t0)
      t0, v0 = t, v
      if t >= LOOKAHEAD_S:
        break
      if t <= 0.0:
        continue
      k = max(abs(yaw_rate) / max(v, V_PLAN_MIN), K_MIN)
      sign = 1.0 if yaw_rate > 0 else -1.0 if yaw_rate < 0 else 0.0
      if self.table is None:
        w, lim = 0.0, self.lat
        va2 = max(lim + sign * g * roll, NUM_MIN) / k
      else:
        w = 1.0 if t <= T_NEAR else max(0.0, (T_FAR - t) / (T_FAR - T_NEAR))
        va2, lim = self._allowed(sign * g * roll, k, w)
      a = (va2 - v2) / (2.0 * max(d, d_min))
      if a < best:
        best, worst, worst_lim = a, (math.sqrt(va2), k, max(d, d_min)), (lim, w)
    self.worst, self.worst_lim = worst, worst_lim
    return best

  def update(self, model, roll: float, v_ego: float, a_ego: float, a_other: float, pred_lat: float = math.nan) -> float:
    """the planner's request with the rule: min(a_other, rq) while active, a_other itself otherwise"""
    a_need = self.need(model, roll, v_ego)
    self.a_need = a_need
    if not math.isfinite(a_other):
      return a_other
    starting = a_need < START_A and math.isfinite(v_ego) and (self.active or v_ego >= START_V)
    self._on_count = self._on_count + 1 if starting else 0
    step = self.jerk * self.dt
    if self.state == 'inactive':
      if self._on_count < self.start_n:
        return a_other
      self.state = 'active'
      # the start: where the car is (so the request does not step), but never below the rule's own target. When another rule brakes harder
      # at the start, the rule's request is its own from the first frame: it does not take over that level and hold it at its own jerk
      self.rq = max(min(a_other, max(a_ego if math.isfinite(a_ego) else 0.0, 0.0)), a_need, -self.cap)
      self._end_count = 0
      self._frames = 0
      self._rq_min = self.rq
      self._edge(v_ego, pred_lat)
    self._frames += 1
    rq_new = min(max(a_need, -self.cap, self.rq - step), self.rq + step)  # toward max(a_need, -cap), at most step
    self.rq = min(rq_new, max(a_other, self.rq))  # a rising rq stops at the planner's own request; a_other never pulls it down
    self._end_count = self._end_count + 1 if (self.rq >= a_other and a_need > END_A) else 0
    if self._end_count >= self.end_n:
      self.state = 'inactive'
      self._edge(v_ego, pred_lat)
      return a_other
    self._rq_min = min(self._rq_min, self.rq)
    return min(a_other, self.rq)

  def _edge(self, v: float, pred_lat: float) -> None:
    # nan (a reset ended it: the planner left the engaged state or the driver pressed the accelerator) is logged as None
    def num(x, n):
      return round(float(x), n) if math.isfinite(x) else None
    on = self.active
    va, k, d = self.worst
    lim, w = self.worst_lim
    msg = {"event": "stock-like cruise curve speed", "on": on, "v_ego": num(v, 2), "a_need": num(self.a_need, 2), "v_allow": num(va, 2),
           "curvature": num(k, 4), "distance": num(d, 1), "pred_lat": num(pred_lat, 2),
           "lim": num(lim, 2), "w": num(w, 2), "steer": self.table is not None}
    if not on:
      msg.update({"seconds_on": round(self._frames * self.dt, 1), "rq_min": num(self._rq_min, 2)})
    cloudlog.info(msg)
