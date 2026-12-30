"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
import math
import numpy as np

from openpilot.cereal import custom
from opendbc.car.structs import car
from opendbc.car import structs
from opendbc.sunnypilot.car.hyundai.stock_acc import stock_like_acc_enabled
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.sunnypilot.selfdrive.car.intelligent_cruise_button_management.helpers import get_minimum_set_speed
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.speed_limit_assist import ACTIVE_STATES as SLA_ACTIVE_STATES
from openpilot.sunnypilot.selfdrive.controls.lib.speed_limit.helpers import compare_cluster_target

ButtonType = car.CarState.ButtonEvent.Type
SpeedLimitAssistState = custom.LongitudinalPlanSP.SpeedLimit.AssistState

CRUISE_BUTTON_TIMER = {ButtonType.decelCruise: 0, ButtonType.accelCruise: 0,
                       ButtonType.setCruise: 0, ButtonType.resumeCruise: 0,
                       ButtonType.cancel: 0, ButtonType.mainCruise: 0}

V_CRUISE_MIN = 8
V_CRUISE_MAX = 145
V_CRUISE_UNSET = 255

# fork (pal23sp): long press time of the speed buttons in card frames (100 Hz). The car's own cruise waits about 1 s; openpilot 0.5 s.
# DEFAULT_LONG_PRESS_FRAMES must equal CRUISE_LONG_PRESS of selfdrive/car/cruise.py (a test checks it).
DEFAULT_LONG_PRESS_FRAMES = 50
STOCK_LONG_PRESS_FRAMES = 100

# fork (pal23sp): set speed at an engagement with the cruise buttons like the car's own cruise (HyundaiFlagsSP.STOCK_CRUISE_BUTTONS).
# "+", "-" and main set the speedometer speed, at least 20 mph (metric cluster: 30 km/h); only pause/resume resumes the stored speed.
STOCK_BUTTONS_MIN_MPH = 20
STOCK_BUTTONS_MIN_KPH = 30
ENGAGE_INTENT_FRAMES = 30  # card frames (0.3 s): an engage button seen this recently chooses the set speed of the engagement
INTENT_RESUME = "resume"
INTENT_SET = "set"


def update_manual_button_timers(CS: car.CarState, button_timers: dict[car.CarState.ButtonEvent.Type, int]) -> None:
  # increment timer for buttons still pressed
  for k in button_timers:
    if button_timers[k] > 0:
      button_timers[k] += 1

  for b in CS.buttonEvents:
    if b.type.raw in button_timers:
      # Start/end timer and store current state on change of button pressed
      button_timers[b.type.raw] = 1 if b.pressed else 0


class VCruiseHelperSP:
  def __init__(self, CP: structs.CarParams, CP_SP: structs.CarParamsSP) -> None:
    self.CP = CP
    self.CP_SP = CP_SP
    self.v_cruise_kph = V_CRUISE_UNSET
    self.v_cruise_cluster_kph = V_CRUISE_UNSET
    self.params = Params()
    self.v_cruise_min = 0
    self.enabled_prev = False

    self.custom_acc_enabled = self.params.get_bool("CustomAccIncrementsEnabled")
    self.short_increment = self.params.get("CustomAccShortPressIncrement", return_default=True)
    self.long_increment = self.params.get("CustomAccLongPressIncrement", return_default=True)
    self.long_press_frames = self._read_long_press_frames()

    self.enable_button_timers = CRUISE_BUTTON_TIMER

    # stock-like cruise buttons (fixed for the drive by the car's flags)
    self.stock_cruise_buttons = CP.brand == "hyundai" and bool(CP_SP.flags & HyundaiFlagsSP.STOCK_CRUISE_BUTTONS)
    self.stock_buttons_cluster_speed = stock_like_acc_enabled(CP, CP_SP)  # its law compares the set speed with the speedometer
    self.button_frame = 0
    self.engage_intent: str | None = None
    self.engage_intent_frame = 0
    self.is_metric_last = False
    self.cluster_speed: float | None = None  # the cluster's own speed of this step, in the cluster's unit (update_cluster_speed)
    self.cluster_is_metric = False
    self.engage_v_cruise: float | None = None  # km/h: the car's set speed rule at the step of engage_intent (None: not available)

    # Speed Limit Assist
    self.sla_state = SpeedLimitAssistState.disabled
    self.prev_sla_state = SpeedLimitAssistState.disabled
    self.has_speed_limit = False
    self.speed_limit_final_last = 0.
    self.speed_limit_final_last_kph = 0.
    self.prev_speed_limit_final_last_kph = 0.
    self.req_plus = False
    self.req_minus = False

  def read_custom_set_speed_params(self) -> None:
    self.custom_acc_enabled = self.params.get_bool("CustomAccIncrementsEnabled")
    self.short_increment = self.params.get("CustomAccShortPressIncrement", return_default=True)
    self.long_increment = self.params.get("CustomAccLongPressIncrement", return_default=True)
    self.long_press_frames = self._read_long_press_frames()

  def _read_long_press_frames(self) -> int:
    return STOCK_LONG_PRESS_FRAMES if self.params.get_bool("StockCruiseButtonTiming") else DEFAULT_LONG_PRESS_FRAMES

  def update_engage_intent(self, CS: car.CarState, is_metric: bool) -> None:
    """Every card step: remember the last engage button and its frame. The card initializes the set speed from the previous
    carState on the step the engagement arrives; when carControl comes a step late, that carState no longer holds the button."""
    self.button_frame += 1
    self.is_metric_last = is_metric
    if not self.stock_cruise_buttons:
      return
    for b in CS.buttonEvents:
      if b.type == ButtonType.cancel and not b.pressed:
        self.engage_intent, self.engage_intent_frame = INTENT_RESUME, self.button_frame
        self.engage_v_cruise = self._cluster_v_cruise()
      elif (b.type in (ButtonType.accelCruise, ButtonType.decelCruise) and not b.pressed) or (b.type == ButtonType.mainCruise and b.pressed):
        self.engage_intent, self.engage_intent_frame = INTENT_SET, self.button_frame
        self.engage_v_cruise = self._cluster_v_cruise()

  def update_cluster_speed(self, car_state) -> None:
    """card, every step before update_v_cruise: the cluster's own speed from the car interface's CarState (the Hyundai blended car
    under openpilot long: stock_acc_chassis[2] = CLU11 CF_Clu_Vanz + CF_Clu_VanzDecimal, decoded in the update() that makes the
    button events, unit = CarState.is_metric). None on other cars, or when the value is missing or not finite."""
    self.cluster_speed = None
    if not (self.stock_cruise_buttons and self.stock_buttons_cluster_speed):
      return
    try:
      v = float(car_state.stock_acc_chassis[2])
    except (AttributeError, TypeError, IndexError, ValueError):
      return
    if math.isfinite(v) and v >= 0.:
      self.cluster_speed = v
      self.cluster_is_metric = bool(getattr(car_state, "is_metric", False))

  def _cluster_v_cruise(self) -> float | None:
    """The car's own set speed rule (log study of 12-21, 85 of 85 engagements): the cluster speed of the button's edge, rounded
    half up, at least 20 mph (metric cluster: 30 km/h, untested). In km/h; None without a cluster speed."""
    if self.cluster_speed is None:
      return None
    v_set = math.floor(self.cluster_speed + 0.5)
    if self.cluster_is_metric:
      v_cruise = max(v_set, STOCK_BUTTONS_MIN_KPH)
    else:
      v_cruise = max(v_set, STOCK_BUTTONS_MIN_MPH) * CV.MPH_TO_KPH
    return float(np.clip(round(v_cruise, 1), V_CRUISE_MIN, V_CRUISE_MAX))

  def stock_buttons_v_cruise(self, CS: car.CarState, v_cruise_initialized: bool, v_cruise_kph_last: float) -> float | None:
    """The set speed of an engagement by a recent engage button (None: no such button, use the usual logic). Resume (pause/resume):
    the stored speed, or the current speed when none is stored. Set (main, "+", "-"): the current speed (the cluster speed of the
    button's edge when the card has it, see _cluster_v_cruise)."""
    if not self.stock_cruise_buttons or self.engage_intent is None or self.button_frame - self.engage_intent_frame > ENGAGE_INTENT_FRAMES:
      return None
    intent, self.engage_intent = self.engage_intent, None
    v_cruise_edge, self.engage_v_cruise = self.engage_v_cruise, None
    if intent == INTENT_RESUME and v_cruise_initialized:
      return v_cruise_kph_last
    if v_cruise_edge is not None:
      return v_cruise_edge

    v_ego = CS.vEgoCluster if self.stock_buttons_cluster_speed else CS.vEgo
    if self.is_metric_last:
      v_cruise = max(round(v_ego * CV.MS_TO_KPH), STOCK_BUTTONS_MIN_KPH)
    else:
      v_cruise = max(round(v_ego * CV.MS_TO_MPH), STOCK_BUTTONS_MIN_MPH) * CV.MPH_TO_KPH
    return float(np.clip(round(v_cruise, 1), V_CRUISE_MIN, V_CRUISE_MAX))

  def update_v_cruise_delta(self, long_press: bool, v_cruise_delta: float) -> tuple[bool, float]:
    if not self.custom_acc_enabled:
      v_cruise_delta = v_cruise_delta * (5 if long_press else 1)
      return long_press, v_cruise_delta

    # Apply user-specified multipliers to the base increment
    short_increment = np.clip(self.short_increment, 1, 10)
    long_increment = np.clip(self.long_increment, 1, 10)

    actual_increment = long_increment if long_press else short_increment
    round_to_nearest = actual_increment in (5, 10)
    v_cruise_delta = v_cruise_delta * actual_increment

    return round_to_nearest, v_cruise_delta

  def get_minimum_set_speed(self, is_metric: bool) -> None:
    if self.CP_SP.pcmCruiseSpeed:
      self.v_cruise_min = V_CRUISE_MIN
      return

    self.v_cruise_min = get_minimum_set_speed(is_metric)

  def update_enabled_state(self, CS: car.CarState, enabled: bool) -> bool:
    # special enabled state for non pcmCruiseSpeed, unchanged for non pcmCruise
    if not self.CP_SP.pcmCruiseSpeed:
      update_manual_button_timers(CS, self.enable_button_timers)
      button_pressed = any(self.enable_button_timers[k] > 0 for k in self.enable_button_timers)

      if enabled and not self.enabled_prev:
        self.enabled_prev = not button_pressed
        enabled = False
      elif not enabled:
        self.enabled_prev = enabled

      return enabled and self.enabled_prev

    return enabled

  def update_speed_limit_assist(self, is_metric, LP_SP: custom.LongitudinalPlanSP) -> None:
    resolver = LP_SP.speedLimit.resolver
    self.has_speed_limit = resolver.speedLimitValid or resolver.speedLimitLastValid
    self.speed_limit_final_last = LP_SP.speedLimit.resolver.speedLimitFinalLast
    self.speed_limit_final_last_kph = self.speed_limit_final_last * CV.MS_TO_KPH
    self.sla_state = LP_SP.speedLimit.assist.state
    self.req_plus, self.req_minus = compare_cluster_target(self.v_cruise_cluster_kph * CV.KPH_TO_MS,
                                                           self.speed_limit_final_last, is_metric)

  @property
  def update_speed_limit_final_last_changed(self) -> bool:
    return self.has_speed_limit and bool(self.speed_limit_final_last_kph != self.prev_speed_limit_final_last_kph)

  def update_speed_limit_assist_pre_active_confirmed(self, button_type: car.CarState.ButtonEvent.Type) -> bool:
    if self.sla_state == SpeedLimitAssistState.preActive or self.prev_sla_state == SpeedLimitAssistState.preActive:
      if button_type == ButtonType.decelCruise and self.req_minus:
        return True
      if button_type == ButtonType.accelCruise and self.req_plus:
        return True

    return False

  def update_speed_limit_assist_v_cruise_non_pcm(self) -> None:
    if self.sla_state in SLA_ACTIVE_STATES and (self.prev_sla_state not in SLA_ACTIVE_STATES or
                                                self.update_speed_limit_final_last_changed):
      self.v_cruise_kph = np.clip(round(self.speed_limit_final_last_kph, 1), self.v_cruise_min, V_CRUISE_MAX)

    self.prev_sla_state = self.sla_state
    self.prev_speed_limit_final_last_kph = self.speed_limit_final_last_kph
