"""
Fork Features: the settings this fork adds on top of stock sunnypilot, in one panel.
"""
from collections.abc import Callable

import raylib_nb as rl
from openpilot.common.params import Params
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.vehicle import VehicleLayout
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.vehicle.brands.hyundai import hyundai_platform_flags
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.sunnypilot.selfdrive.controls.lib.speed_dep_helpers import FRICTION_REDUCTION_MAX_STEPS, friction_reduction_amount
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.sunnypilot.lib.styles import style
from openpilot.system.ui.sunnypilot.widgets.list_view import toggle_item_sp, option_item_sp, multiple_button_item_sp
from openpilot.system.ui.widgets import Widget
from openpilot.system.ui.widgets.scroller_tici import Scroller

HEADER_HEIGHT = 100
HEADER_FONT_SIZE = 42
HINT_HEIGHT = 80
HINT_FONT_SIZE = 36
STOCK_LIKE_ACC_MODES = (0, 1, 3)  # HyundaiStockLikeAcc value of each button of the cruise controller selector


# The rules of the cruise controller selector, shared with the comma four panel (mici/layouts/fork_features.py)
def stock_like_acc_button(params: Params) -> int:
  """The button of the stored mode, with the same reading as the car: 1 and 3 are modes, anything else is openpilot's own cruise."""
  mode = int(params.get("HyundaiStockLikeAcc", return_default=True) or 0)
  return STOCK_LIKE_ACC_MODES.index(mode) if mode in STOCK_LIKE_ACC_MODES else 0


def stock_like_acc_available() -> bool:
  """The selector is shown only on a Hyundai CAN/CAN-FD blended car with alpha longitudinal available."""
  if VehicleLayout.get_brand() != "hyundai":
    return False
  alpha_long_available, can_canfd_blended = hyundai_platform_flags()
  return alpha_long_available and can_canfd_blended


def stock_like_acc_blocker() -> str | None:
  """The first condition that locks the selector: "onroad", "longitudinal" (not enabled), "radar" (not full radar). None: it can be changed."""
  if not ui_state.is_offroad():
    return "onroad"
  if not ui_state.has_longitudinal_control:
    return "longitudinal"
  if int(ui_state.params.get("RadarTracks", return_default=True) or 0) != 2:
    return "radar"
  return None


def chill_mode_blocker() -> str | None:
  """The first condition that locks Chill Mode: "onroad", "longitudinal" (not enabled), "controller" (the selector reads Stock Copy or
  Stock+Model, whether or not that controller can run: the planner's rule, chill_mode_param). None: it can be changed."""
  if not ui_state.is_offroad():
    return "onroad"
  if not ui_state.has_longitudinal_control:
    return "longitudinal"
  if stock_like_acc_button(ui_state.params) != 0:
    return "controller"
  return None


def stock_model_switch_blocker() -> str | None:
  """The first condition that locks the two switches of Stock+Model: "onroad", "controller" (the selector does not read Stock+Model), or else what locks
  the selector itself ("longitudinal", "radar": Stock+Model cannot run). None: they can be changed."""
  blocker = stock_like_acc_blocker()
  if blocker != "onroad" and STOCK_LIKE_ACC_MODES[stock_like_acc_button(ui_state.params)] != 3:
    return "controller"
  return blocker


class SectionHeader(Widget):
  def __init__(self, title: Callable[[], str]):
    super().__init__()
    self._title = title
    self._font = gui_app.font(FontWeight.BOLD)
    self._rect = rl.Rectangle(0, 0, 0, HEADER_HEIGHT)

  def set_parent_rect(self, parent_rect: rl.Rectangle) -> None:
    super().set_parent_rect(parent_rect)
    self._rect.width = parent_rect.width

  def _render(self, _):
    text = self._title()
    text_size = measure_text_cached(self._font, text, HEADER_FONT_SIZE)
    pos = rl.Vector2(self._rect.x + style.ITEM_PADDING, self._rect.y + self._rect.height - text_size.y - style.ITEM_PADDING / 2)
    rl.draw_text_ex(self._font, text, pos, HEADER_FONT_SIZE, 0, style.ITEM_TEXT_VALUE_COLOR)


class SectionHint(Widget):
  def __init__(self, text: Callable[[], str], visible: bool | Callable[[], bool] = True):
    super().__init__()
    self._text = text
    self._font = gui_app.font(FontWeight.NORMAL)
    self._rect = rl.Rectangle(0, 0, 0, HINT_HEIGHT)
    self.set_visible(visible)

  def set_parent_rect(self, parent_rect: rl.Rectangle) -> None:
    super().set_parent_rect(parent_rect)
    self._rect.width = parent_rect.width

  def _render(self, _):
    text = self._text()
    text_size = measure_text_cached(self._font, text, HINT_FONT_SIZE)
    pos = rl.Vector2(self._rect.x + style.ITEM_PADDING, self._rect.y + (self._rect.height - text_size.y) / 2)
    rl.draw_text_ex(self._font, text, pos, HINT_FONT_SIZE, 0, style.ITEM_TEXT_VALUE_COLOR)


class ForkFeaturesLayout(Widget):
  def __init__(self):
    super().__init__()
    self._params = Params()
    items = self._initialize_items()
    self._scroller = Scroller(items, line_separator=True, spacing=0)

  def _initialize_items(self):
    # Cruise: HyundaiStockLikeAcc 0 = sunnypilot, 1 = Stock Copy, 3 = Stock+Model (STOCK_LIKE_ACC_MODES). Any other value shows as sunnypilot
    # (what the car does)
    self._stock_like_acc_setting = multiple_button_item_sp(
      lambda: tr("Cruise Controller (Test)"),
      "",
      buttons=[lambda: tr("sunnypilot"), lambda: tr("Stock Copy"), lambda: tr("Stock+Model")],
      button_width=320,
      callback=self._set_stock_like_acc,
      selected_index=self._stock_like_acc_mode(),
    )

    # Cruise: two switches of Stock+Model (read at the drive start)
    self._copy_go_toggle = toggle_item_sp(
      param="HyundaiStockAccCopyGo",
      title=lambda: tr("Start With the Car Ahead"),
      description="",
    )
    self._curve_slowdown_toggle = toggle_item_sp(
      param="HyundaiStockAccCurveSlowdown",
      title=lambda: tr("Slow Down for Curves"),
      description="",
    )

    # Cruise: the planner without the driving model's own speed plan (all cars with openpilot long; read by plannerd at the drive start)
    self._chill_mode_toggle = toggle_item_sp(
      param="ChillMode",
      title=lambda: tr("Chill Mode"),
      description="",
    )

    # Cruise: how long the speed stalk is held before the 5 mph step (all cars; read by card)
    self._stock_button_timing_toggle = toggle_item_sp(
      param="StockCruiseButtonTiming",
      title=lambda: tr("Stock-like speed button timing"),
      description=lambda: tr("Holding the speed stalk waits 1 s before each 5 mph step, like the car's own cruise " +
                             "(openpilot default: 0.5 s)."),
    )

    # Cruise: main, pause/resume and the set speed at engagement like the car's own cruise (blended Hyundai under openpilot long; read by
    # card, the panda and selfdrived at the drive start)
    self._stock_cruise_buttons_toggle = toggle_item_sp(
      param="StockCruiseButtons",
      title=lambda: tr("Cruise buttons like the car"),
      description=lambda: tr("Under sunnypilot Longitudinal Control the main button engages at once and the pause/resume button pauses " +
                             "and resumes at the stored speed, like the car's own cruise. Engaging sets the speedometer speed, at least " +
                             "20 mph. Off: engage with + or - only. Hyundai CAN/CAN-FD blended cars. Applies at the next drive."),
    )

    # Steering
    self._speed_dep_toggle = toggle_item_sp(
      param="SpeedDependentTorqueToggle",
      title=lambda: tr("Speed-Dependent Self-Tune (Beta)"),
      description=lambda: tr("Learns separate torque parameters at different speeds. " +
                             "Improves steering at both low and high speeds for supported cars."),
    )
    self._moment_learner_toggle = toggle_item_sp(
      param="SpeedDependentTorqueMomentToggle",
      title=lambda: tr("Moment-Matrix Learner (Experimental)"),
      description=lambda: tr("Replaces the speed-dependent learner's stored sample buckets with a running " +
                             "moment matrix. Learns each speed range faster, and lets the highest speed " +
                             "range be informed by neighbouring speeds instead of waiting to fill on its own."),
    )
    self._friction_reduction = option_item_sp(
      title=lambda: tr("Friction Reduction"),
      param="FrictionReduction",
      description=lambda: tr("Reduces the learned friction used by the controller, which can make steering feel " +
                             "smoother. Each step subtracts 0.005 from the speed-dependent learned friction, " +
                             "never going below zero. Adjustable while driving; takes effect within a few seconds."),
      min_value=0,
      max_value=FRICTION_REDUCTION_MAX_STEPS,
      value_change_step=1,
      label_callback=(lambda x: tr("Off") if x == 0 else f"-{friction_reduction_amount(x):.3f}"),
    )

    # Radar
    self._radar_tracks_setting = multiple_button_item_sp(
      lambda: tr("Radar Tracks"),
      "",
      buttons=[lambda: tr("Off"), lambda: tr("Lead Only"), lambda: tr("Full Radar")],
      button_width=250,
      callback=self._set_radar_tracks,
      selected_index=self._params.get("RadarTracks", return_default=True),
    )
    self._draw_radar_tracks_toggle = toggle_item_sp(
      lambda: tr("Draw Radar Tracks"),
      lambda: tr("Show radar tracks on the driving screen. Disabling this does not disable radar processing."),
      self._params.get_bool("DrawRadarTracks"),
      callback=lambda state: self._params.put_bool("DrawRadarTracks", state, block=True),
    )

    # Display: read by ui_state, applies at once
    self._round_gauges_toggle = toggle_item_sp(
      param="RoundGauges",
      title=lambda: tr("Round Gauges"),
      description=lambda: tr("Show the speed as a round gauge on the driving screen, with the set speed and the speed limit sign " +
                             "inside. It replaces the speed number, the MAX box and the speed limit sign at the top. Cars that " +
                             "report the engine speed get a second round gauge for it, with the steering angle inside. On some cars it " +
                             "appears from the next drive when you switch this on while driving."),
    )

    # Test: two frames of the switched-off driving unit that the front camera misses (blended Hyundai under openpilot long; read by card at the
    # drive start)
    self._send_fca_idle_toggle = toggle_item_sp(
      param="HyundaiSendFcaIdle",
      title=lambda: tr("Break alarm test: collision message"),
      description=lambda: tr("Test for the 'Consider taking a break' alarm that does not end (Kia Telluride). With openpilot longitudinal " +
                             "control, openpilot sends the idle front collision message (0x38d) of the car's switched-off driving unit, so " +
                             "that the front camera can leave its fault state. Automatic emergency braking stays OFF, as always with " +
                             "openpilot longitudinal control, even if the dash no longer shows a warning for it. On a Palisade this can " +
                             "bring the break alarm back more often. On by default in this test branch. A change applies at the next drive."),
    )
    self._send_camera_motion_toggle = toggle_item_sp(
      param="HyundaiSendCameraMotion",
      title=lambda: tr("Break alarm test: motion message to the camera"),
      description=lambda: tr("Test for the 'Consider taking a break' alarm that does not end (Kia Telluride). With openpilot longitudinal " +
                             "control, openpilot sends the car's motion message (0x51) also to the front camera, as the car's own driving " +
                             "unit does. On by default in this test branch. A change applies at the next drive."),
    )

    return [
      SectionHeader(lambda: tr("Cruise")),
      self._stock_like_acc_setting,
      self._copy_go_toggle,
      self._curve_slowdown_toggle,
      self._chill_mode_toggle,
      self._stock_button_timing_toggle,
      self._stock_cruise_buttons_toggle,
      SectionHeader(lambda: tr("Steering")),
      SectionHint(lambda: tr("Turn on Enforce Torque Lateral Control and Self-Tune in Steering to use these settings."),
                  visible=lambda: not self._torque_learner_available()),
      self._speed_dep_toggle,
      self._moment_learner_toggle,
      self._friction_reduction,
      SectionHeader(lambda: tr("Radar")),
      self._radar_tracks_setting,
      self._draw_radar_tracks_toggle,
      SectionHeader(lambda: tr("Display")),
      self._round_gauges_toggle,
      SectionHeader(lambda: tr("Test")),
      self._send_fca_idle_toggle,
      self._send_camera_motion_toggle,
    ]

  def _torque_learner_available(self) -> bool:
    # The same gates that ui_state uses to clear these settings. Without them the settings are shown greyed out.
    return ui_state.params.get_bool("EnforceTorqueControl") and ui_state.params.get_bool("LiveTorqueParamsToggle")

  def _stock_like_acc_mode(self) -> int:
    return stock_like_acc_button(self._params)

  def _set_stock_like_acc(self, button_index: int):
    self._params.put("HyundaiStockLikeAcc", STOCK_LIKE_ACC_MODES[button_index], block=True)

  def _update_stock_like_acc(self):
    mode = self._stock_like_acc_mode()
    mode_desc = (tr("sunnypilot: the normal sunnypilot cruise, unchanged."),
                 tr("Stock Copy: an exact copy of the car's own adaptive cruise. It uses the front radar and the car's camera, not the " +
                    "driving model. Like the car's own cruise, it does not brake safely for standing cars at highway speed: it brakes " +
                    "very late, or not at all."),
                 tr("Stock+Model: the car's adaptive cruise with this fork's tuning (gentler acceleration, earlier and softer braking, " +
                    "other following distances). It drives to your set speed and also follows cars that the cameras see. It slows down " +
                    "when the driving model plans to slow down (stops, red lights, curves, slow traffic ahead). A lower speed that the " +
                    "model merely prefers is ignored. At highway speed it may not stop in time for a standing car. Stay ready " +
                    "to brake."))[mode]
    stock_like_desc = mode_desc + " " + tr("Test feature. Stock Copy and Stock+Model need sunnypilot Longitudinal Control (Alpha) and " +
                                           "Radar Tracks set to full radar. Without the radar's track messages the car stays on the " +
                                           "sunnypilot cruise. A change applies at the next drive.")
    blocker = stock_like_acc_blocker()
    if blocker == "onroad":
      stock_like_desc = tr("This feature is unavailable while the car is onroad.")
    elif blocker == "longitudinal":
      stock_like_desc = tr("This feature is unavailable because sunnypilot Longitudinal Control (Alpha) is not enabled.")
    elif blocker == "radar":
      stock_like_desc = tr("This feature is unavailable because Radar Tracks is not set to full radar.")
    self._stock_like_acc_setting.action_item.set_enabled(blocker is None)
    self._stock_like_acc_setting.action_item.set_selected_button(mode)  # follows the param (sunnylink can change it)
    self._stock_like_acc_setting.set_description(stock_like_desc)
    self._stock_like_acc_setting.show_description(True)
    self._stock_like_acc_setting.set_visible(stock_like_acc_available())

  def _update_stock_model_switches(self):
    copy_go_desc = tr("Stock+Model only. When the car ahead moves off, your car starts by itself, as the car's own cruise does. The driving " +
                      "model cannot refuse this start: be ready to brake when the car ahead leaves at a light that turns red, when it turns " +
                      "off, or when someone could cross. Off: the driving model decides the start, which can take many seconds in slow " +
                      "traffic. Takes effect at the next drive.")
    # "m/s^2": the fonts of the device screens are loaded without the character for a raised 2
    curve_desc = tr("Stock+Model only. A small, gradual slowdown (at most 0.5 m/s^2) before and into a curve that the car would take with more " +
                    "than 1.8 m/s^2 of sideways acceleration. It lets go while the car finishes the curve. It does not make a tight curve " +
                    "safe: slow down yourself. Off: the car slows for a curve only when the driving model plans to drop the speed by more " +
                    "than 5 mph. Takes effect at the next drive.")
    hint = ""
    blocker = stock_model_switch_blocker()
    if blocker == "onroad":
      hint = tr("This feature is unavailable while the car is onroad.") + " "
    elif blocker == "controller":
      hint = tr("Needs the cruise controller Stock+Model.") + " "
    elif blocker == "longitudinal":
      hint = tr("This feature is unavailable because sunnypilot Longitudinal Control (Alpha) is not enabled.") + " "
    elif blocker == "radar":
      hint = tr("This feature is unavailable because Radar Tracks is not set to full radar.") + " "
    for toggle, param, desc in ((self._copy_go_toggle, "HyundaiStockAccCopyGo", copy_go_desc),
                                (self._curve_slowdown_toggle, "HyundaiStockAccCurveSlowdown", curve_desc)):
      toggle.action_item.set_enabled(blocker is None)
      toggle.action_item.set_state(self._params.get_bool(param))  # follows the param (sunnylink can change it)
      toggle.set_description(hint + desc)
      toggle.show_description(True)
      toggle.set_visible(stock_like_acc_available())

  def _update_chill_mode(self):
    chill_desc = tr("sunnypilot only follows the car ahead and holds the set speed, as before openpilot 1.0. It does not stop for red lights " +
                    "or stop signs. At a standstill it starts by itself when the car ahead leaves or is no longer detected, also at a red " +
                    "light. It does not slow down for curves (Smart Cruise Control still does, if it is on), or for traffic that it " +
                    "does not detect as the car ahead. Stay ready to brake. Works with the cruise controller \"sunnypilot\". Off: the " +
                    "standard behavior. A change applies at the next drive.")
    blocker = chill_mode_blocker()
    if blocker == "onroad":
      chill_desc = tr("This feature is unavailable while the car is onroad.") + " " + chill_desc
    elif blocker == "longitudinal":
      chill_desc = tr("This feature is unavailable because sunnypilot Longitudinal Control (Alpha) is not enabled.") + " " + chill_desc
    elif blocker == "controller":
      chill_desc = tr("This feature is unavailable because the cruise controller is not \"sunnypilot\".") + " " + chill_desc
    self._chill_mode_toggle.action_item.set_enabled(blocker is None)
    self._chill_mode_toggle.action_item.set_state(self._params.get_bool("ChillMode"))  # follows the param (sunnylink can change it)
    self._chill_mode_toggle.set_description(chill_desc)
    self._chill_mode_toggle.show_description(True)

  def _update_state(self):
    super()._update_state()
    self._update_stock_like_acc()
    self._update_stock_model_switches()
    self._update_chill_mode()
    self._stock_cruise_buttons_toggle.action_item.set_enabled(ui_state.is_offroad())  # read at the drive start
    self._send_fca_idle_toggle.action_item.set_enabled(ui_state.is_offroad())  # read at the drive start
    self._send_camera_motion_toggle.action_item.set_enabled(ui_state.is_offroad())  # read at the drive start
    learner_available = self._torque_learner_available()
    speed_dep_on = self._params.get_bool("SpeedDependentTorqueToggle")
    # displayed state follows the params (ui_state clears them when a prerequisite turns off)
    self._speed_dep_toggle.action_item.set_state(speed_dep_on)
    self._moment_learner_toggle.action_item.set_state(self._params.get_bool("SpeedDependentTorqueMomentToggle"))
    friction = int(self._params.get("FrictionReduction", return_default=True))
    if self._friction_reduction.action_item.current_value != friction:
      self._friction_reduction.action_item.current_value = friction
    self._speed_dep_toggle.action_item.set_enabled(learner_available and ui_state.is_offroad())
    self._moment_learner_toggle.action_item.set_enabled(learner_available and speed_dep_on and ui_state.is_offroad())
    # Friction Reduction stays enabled onroad by design: it is meant to be felt out while driving
    self._friction_reduction.action_item.set_enabled(learner_available and speed_dep_on)

  def _set_radar_tracks(self, button_index: int):
    self._params.put("RadarTracks", button_index, block=True)

  def _render(self, rect):
    self._scroller.render(rect)

  def show_event(self):
    super().show_event()
    self._scroller.show_event()
    # mirror changes made elsewhere (sunnylink, ui_state clearing a parent setting)
    self._stock_like_acc_setting.action_item.set_selected_button(self._stock_like_acc_mode())
    self._stock_button_timing_toggle.action_item.set_state(self._params.get_bool("StockCruiseButtonTiming"))
    self._stock_cruise_buttons_toggle.action_item.set_state(self._params.get_bool("StockCruiseButtons"))
    self._speed_dep_toggle.action_item.set_state(self._params.get_bool("SpeedDependentTorqueToggle"))
    self._moment_learner_toggle.action_item.set_state(self._params.get_bool("SpeedDependentTorqueMomentToggle"))
    self._draw_radar_tracks_toggle.action_item.set_state(self._params.get_bool("DrawRadarTracks"))
    self._round_gauges_toggle.action_item.set_state(self._params.get_bool("RoundGauges"))
    self._send_fca_idle_toggle.action_item.set_state(self._params.get_bool("HyundaiSendFcaIdle"))
    self._send_camera_motion_toggle.action_item.set_state(self._params.get_bool("HyundaiSendCameraMotion"))
    self._radar_tracks_setting.action_item.set_selected_button(self._params.get("RadarTracks", return_default=True))
