"""
Fork Features: the settings this fork adds on top of stock sunnypilot, in one panel (comma 4 screen).
"""
from openpilot.selfdrive.ui.mici.widgets.button import BigParamControl, BigMultiParamToggle
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.widgets.scroller import NavScroller


class ForkFeaturesLayoutMici(NavScroller):
  def __init__(self):
    super().__init__()

    # moved from the driving panel
    self._radar_tracks = BigMultiParamToggle("radar tracks", "RadarTracks", ["off", "lead only", "full radar"])
    self._draw_radar_tracks = BigParamControl("draw radar tracks", "DrawRadarTracks")

    self._stock_button_timing = BigParamControl("stock-like speed button timing", "StockCruiseButtonTiming")
    self._stock_cruise_buttons = BigParamControl("cruise buttons like the car", "StockCruiseButtons")

    self._scroller.add_widgets([
      self._stock_button_timing,
      self._stock_cruise_buttons,
      self._radar_tracks,
      self._draw_radar_tracks,
    ])

    ui_state.add_engaged_transition_callback(self._update_toggles)

  def show_event(self):
    super().show_event()
    self._update_toggles()

  def _update_toggles(self):
    ui_state.update_params()
    # Refresh toggles from params to mirror external changes
    self._stock_button_timing.refresh()
    self._stock_cruise_buttons.refresh()
    self._radar_tracks._load_value()
    self._draw_radar_tracks.refresh()
