"""
Fork Features: the settings this fork adds on top of stock sunnypilot, in one panel (comma 4 screen).
"""
from openpilot.selfdrive.ui.mici.widgets.button import BigMultiToggle, BigParamControl, BigMultiParamToggle, GreyBigButton
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.fork_features import (STOCK_LIKE_ACC_MODES, chill_mode_blocker, stock_like_acc_available,
                                                                              stock_like_acc_blocker, stock_like_acc_button,
                                                                              stock_model_switch_blocker)
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.widgets.scroller import NavScroller

STOCK_LIKE_ACC_OPTIONS = ["sunnypilot", "stock copy", "stock+model"]  # in the order of STOCK_LIKE_ACC_MODES

# The card beside the cruise controller selector: why it is locked, or else the warning of the selected mode
STOCK_LIKE_ACC_BLOCKED = {
  "onroad": "cruise controller: unavailable while the car is onroad.",
  "longitudinal": "cruise controller: turn on alpha longitudinal in developer first.",
  "radar": "cruise controller: set radar tracks to full radar first.",
}
STOCK_LIKE_ACC_WARNING = (
  "",
  "at highway speed it may not brake for a standing car. stay ready to brake.",
  "at highway speed it may not stop in time for a standing car. stay ready to brake.",
)

# The card beside each of the two switches of Stock+Model: why it is locked, or else the warning while it is on
STOCK_MODEL_SWITCH_BLOCKED = {
  "onroad": "unavailable while the car is onroad.",
  "controller": "needs the cruise controller stock+model.",
  "longitudinal": "turn on alpha longitudinal in developer first.",
  "radar": "set radar tracks to full radar first.",
}
COPY_GO_WARNING = "your car starts by itself when the car ahead leaves, also at a red light. be ready to brake."
CURVE_SLOWDOWN_WARNING = "it does not make a tight curve safe. slow down yourself."

# The card beside Chill Mode: why it is locked, or else the warning while it is on
CHILL_MODE_BLOCKED = {
  "onroad": "chill mode: unavailable while the car is onroad.",
  "longitudinal": "chill mode: turn on alpha longitudinal in developer first.",
  "controller": "chill mode: works only with the cruise controller \"sunnypilot\".",
}
CHILL_MODE_WARNING = "no stop for red lights or stop signs. starts alone if the lead leaves or is lost. stay ready to brake."  # (the card holds 4 lines)


class ForkFeaturesLayoutMici(NavScroller):
  def __init__(self):
    super().__init__()

    # HyundaiStockLikeAcc. Not a BigMultiParamToggle: that one stores the index of the option, and the modes are 0, 1 and 3
    self._stock_like_acc = BigMultiToggle("cruise controller", STOCK_LIKE_ACC_OPTIONS, select_callback=self._set_stock_like_acc,
                                          description="sunnypilot: the normal sunnypilot cruise, unchanged.\n" +
                                                      "stock copy: a copy of the car's own cruise. It uses the front radar and the car's camera, " +
                                                      "not the driving model.\n" +
                                                      "At highway speed, stock copy brakes very late or not at all for a standing car.\n" +
                                                      "stock+model: the car's cruise with this fork's tuning. It also slows down when the driving " +
                                                      "model plans a stop or plans to drop the speed by more than 5 mph (red lights, stop signs, " +
                                                      "slow traffic ahead).\n" +
                                                      "For curves see \"slow down for curves\".\n" +
                                                      "At highway speed, stock+model may not stop in time for a standing car. Stay ready to brake.\n" +
                                                      "Both stock modes need alpha longitudinal and radar tracks set to full radar.\n" +
                                                      "A change applies at the next drive.")
    self._stock_like_acc_note = GreyBigButton("", "")

    self._copy_go = BigParamControl("start with the car ahead", "HyundaiStockAccCopyGo",
                                    description="Stock+model only. When the car ahead moves off, your car starts by itself, as the car's own " +
                                                "cruise does.\n" +
                                                "The driving model cannot refuse this start: be ready to brake when the car ahead leaves at a " +
                                                "light that turns red, when it turns off, or when someone could cross.\n" +
                                                "Off: the driving model decides the start, which can take many seconds in slow traffic.\n" +
                                                "Takes effect at the next drive.")
    self._curve_slowdown = BigParamControl("slow down for curves", "HyundaiStockAccCurveSlowdown",
                                           description="Stock+model only. A small, gradual slowdown (at most 0.5 m/s^2) before and into a curve " +
                                                       "that the car would take with more than 1.8 m/s^2 of sideways acceleration.\n" +
                                                       "It lets go while the car finishes the curve.\n" +
                                                       "It does not make a tight curve safe: slow down yourself.\n" +
                                                       "Off: the car slows for a curve only when the driving model plans to drop the speed by " +
                                                       "more than 5 mph.\n" +
                                                       "Takes effect at the next drive.")
    self._copy_go_note, self._curve_slowdown_note = GreyBigButton("", ""), GreyBigButton("", "")
    for switch in (self._copy_go, self._curve_slowdown):
      switch.set_enabled(lambda: stock_model_switch_blocker() is None)  # read at the drive start

    self._chill_mode = BigParamControl("chill mode", "ChillMode",
                                       description="sunnypilot only follows the car ahead and holds the set speed, as before openpilot 1.0.\n" +
                                                   "It does not stop for red lights or stop signs.\n" +
                                                   "At a standstill it starts by itself when the car ahead leaves or is no longer detected, also " +
                                                   "at a red light.\n" +
                                                   "It does not slow down for curves (smart cruise control still does, if it is on), or for " +
                                                   "traffic that it does not detect as the car ahead. Stay ready to brake.\n" +
                                                   "It works with the cruise controller \"sunnypilot\". Off: the standard behavior.\n" +
                                                   "A change applies at the next drive.")
    self._chill_mode.set_enabled(lambda: chill_mode_blocker() is None)  # read at the drive start
    self._chill_mode_note = GreyBigButton("", "")

    self._radar_tracks = BigMultiParamToggle("radar tracks", "RadarTracks", ["off", "lead only", "full radar"])
    self._draw_radar_tracks = BigParamControl("draw radar tracks", "DrawRadarTracks")

    self._stock_button_timing = BigParamControl("stock-like speed button timing", "StockCruiseButtonTiming")
    self._stock_cruise_buttons = BigParamControl("cruise buttons like the car", "StockCruiseButtons")
    self._stock_cruise_buttons.set_enabled(lambda: ui_state.is_offroad())  # read at the drive start

    # Front camera: two frames of the switched-off driving unit that the front camera misses, read at the drive start
    self._send_fca_idle = BigParamControl("break alarm: collision message", "HyundaiSendFcaIdle",
                                          description="For the \"consider taking a break\" alarm that does not end (Kia Telluride).\n" +
                                                      "With openpilot longitudinal control, openpilot sends the idle front collision message of " +
                                                      "the car's switched-off driving unit. The front camera can then leave its fault state.\n" +
                                                      "Automatic emergency braking stays off, even if the dash no longer shows a warning for it.\n" +
                                                      "On a Palisade this can bring the break alarm back more often.\n" +
                                                      "A change applies at the next drive.")
    self._send_fca_idle.set_enabled(lambda: ui_state.is_offroad())
    self._send_camera_motion = BigParamControl("break alarm: motion message", "HyundaiSendCameraMotion",
                                               description="For the \"consider taking a break\" alarm that does not end (Kia Telluride).\n" +
                                                           "With openpilot longitudinal control, openpilot sends the car's motion message also to " +
                                                           "the front camera, as the car's own driving unit does.\n" +
                                                           "A change applies at the next drive.")
    self._send_camera_motion.set_enabled(lambda: ui_state.is_offroad())

    self._scroller.add_widgets([
      self._stock_like_acc,
      self._stock_like_acc_note,
      self._copy_go,
      self._copy_go_note,
      self._curve_slowdown,
      self._curve_slowdown_note,
      self._chill_mode,
      self._chill_mode_note,
      self._stock_button_timing,
      self._stock_cruise_buttons,
      self._radar_tracks,
      self._draw_radar_tracks,
      self._send_fca_idle,
      self._send_camera_motion,
    ])

    ui_state.add_engaged_transition_callback(self._update_toggles)

  def _set_stock_like_acc(self, option: str):
    ui_state.params.put("HyundaiStockLikeAcc", STOCK_LIKE_ACC_MODES[STOCK_LIKE_ACC_OPTIONS.index(option)], block=True)

  def _update_state(self):
    super()._update_state()
    # each frame, before the selector handles a touch: it must not change onroad, and it follows the param (sunnylink can change it)
    available = stock_like_acc_available()
    blocker = stock_like_acc_blocker()
    button = stock_like_acc_button(ui_state.params)
    if self._stock_like_acc.value != STOCK_LIKE_ACC_OPTIONS[button]:
      self._stock_like_acc.set_value(STOCK_LIKE_ACC_OPTIONS[button])
    self._stock_like_acc.set_visible(available)
    self._stock_like_acc.set_enabled(blocker is None)

    note = STOCK_LIKE_ACC_WARNING[button] if blocker is None else STOCK_LIKE_ACC_BLOCKED[blocker]
    if self._stock_like_acc_note.value != note:
      self._stock_like_acc_note.set_value(note)
    self._stock_like_acc_note.set_visible(available and bool(note))

    switch_blocker = stock_model_switch_blocker()
    for switch, switch_note, warning in ((self._copy_go, self._copy_go_note, COPY_GO_WARNING),
                                         (self._curve_slowdown, self._curve_slowdown_note, CURVE_SLOWDOWN_WARNING)):
      if switch_blocker is None:
        note = warning if ui_state.params.get_bool(switch.param) else ""
      else:
        note = f"{switch.text}: {STOCK_MODEL_SWITCH_BLOCKED[switch_blocker]}"
      if switch_note.value != note:
        switch_note.set_value(note)
      switch.set_visible(available)
      switch_note.set_visible(available and bool(note))

    chill_blocker = chill_mode_blocker()
    if chill_blocker is None:
      chill_note = CHILL_MODE_WARNING if ui_state.params.get_bool("ChillMode") else ""
    else:
      chill_note = CHILL_MODE_BLOCKED[chill_blocker]
    if self._chill_mode_note.value != chill_note:
      self._chill_mode_note.set_value(chill_note)
    self._chill_mode_note.set_visible(bool(chill_note))

  def show_event(self):
    super().show_event()
    self._update_toggles()

  def _update_toggles(self):
    ui_state.update_params()
    # Refresh toggles from params to mirror external changes
    self._copy_go.refresh()
    self._curve_slowdown.refresh()
    self._chill_mode.refresh()
    self._stock_button_timing.refresh()
    self._stock_cruise_buttons.refresh()
    self._radar_tracks._load_value()
    self._draw_radar_tracks.refresh()
    self._send_fca_idle.refresh()
    self._send_camera_motion.refresh()
