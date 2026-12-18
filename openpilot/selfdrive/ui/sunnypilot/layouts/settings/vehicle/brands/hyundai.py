"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.vehicle.brands.base import BrandSettings
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.sunnypilot.widgets.list_view import multiple_button_item_sp, toggle_item_sp
from opendbc.car.hyundai.values import CAR, UNSUPPORTED_LONGITUDINAL_CAR, HyundaiFlags


class HyundaiSettings(BrandSettings):
  def __init__(self):
    super().__init__()
    self.alpha_long_available = False

    tuning_texts = [tr("Off"), tr("Dynamic"), tr("Predictive")]
    self.longitudinal_tuning_item = multiple_button_item_sp(tr("Custom Longitudinal Tuning"), "", tuning_texts,
                                                            button_width=300, callback=self._on_tuning_selected,
                                                            param="HyundaiLongitudinalTuning", inline=False)
    self.can_canfd_blended = False
    self.stock_like_acc_toggle = toggle_item_sp(tr("Stock-like Cruise (Test)"), "", param="HyundaiStockLikeAcc",
                                                callback=self._on_stock_like_acc_changed)
    self.items = [self.longitudinal_tuning_item, self.stock_like_acc_toggle]

  @staticmethod
  def _on_tuning_selected(index):
    ui_state.params.put("HyundaiLongitudinalTuning", index)

  def _on_stock_like_acc_changed(self, _):
    self.update_settings()

  def update_settings(self):
    self.alpha_long_available = False
    self.can_canfd_blended = False
    bundle = ui_state.params.get("CarPlatformBundle")
    if bundle:
      platform = bundle.get("platform")
      self.alpha_long_available = CAR[platform] not in set().union(*UNSUPPORTED_LONGITUDINAL_CAR.values())
      self.can_canfd_blended = bool(CAR[platform].config.flags & HyundaiFlags.CAN_CANFD_BLENDED)
    elif ui_state.CP is not None:
      self.alpha_long_available = ui_state.CP.alphaLongitudinalAvailable
      self.can_canfd_blended = bool(ui_state.CP.flags & HyundaiFlags.CAN_CANFD_BLENDED)

    tuning_param = int(ui_state.params.get("HyundaiLongitudinalTuning") or "0")
    long_enabled = ui_state.has_longitudinal_control

    long_tuning_descs = [
      tr("Your vehicle will use the Default longitudinal tuning."),
      tr("Your vehicle will use the Dynamic longitudinal tuning."),
      tr("Your vehicle will use the Predictive longitudinal tuning."),
    ]
    long_tuning_desc = long_tuning_descs[tuning_param] if tuning_param < len(long_tuning_descs) else long_tuning_descs[0]

    longitudinal_tuning_disabled = not ui_state.is_offroad() or not long_enabled
    if longitudinal_tuning_disabled:
      if not ui_state.is_offroad():
        long_tuning_desc = tr("This feature is unavailable while the car is onroad.")
      elif not long_enabled:
        long_tuning_desc = tr("This feature is unavailable because sunnypilot Longitudinal Control (Alpha) is not enabled.")

    self.longitudinal_tuning_item.action_item.set_enabled(not longitudinal_tuning_disabled)
    self.longitudinal_tuning_item.set_description(long_tuning_desc)
    self.longitudinal_tuning_item.show_description(True)
    self.longitudinal_tuning_item.action_item.set_selected_button(tuning_param)
    self.longitudinal_tuning_item.set_visible(self.alpha_long_available)

    stock_like_desc = tr("Test feature. sunnypilot drives the cruise like the car's own adaptive cruise: it uses only the front radar " +
                         "and the car's camera, not the sunnypilot driving model. It does not brake for standing cars at highway speed. " +
                         "Needs sunnypilot Longitudinal Control (Alpha) and Radar Tracks set to full radar; without the radar's " +
                         "track messages the car stays on the normal cruise. Applies at the next drive.")
    full_radar = int(ui_state.params.get("RadarTracks", return_default=True) or 0) == 2
    stock_like_disabled = not ui_state.is_offroad() or not long_enabled or not full_radar
    if not ui_state.is_offroad():
      stock_like_desc = tr("This feature is unavailable while the car is onroad.")
    elif not long_enabled:
      stock_like_desc = tr("This feature is unavailable because sunnypilot Longitudinal Control (Alpha) is not enabled.")
    elif not full_radar:
      stock_like_desc = tr("This feature is unavailable because Radar Tracks is not set to full radar.")
    self.stock_like_acc_toggle.action_item.set_enabled(not stock_like_disabled)
    self.stock_like_acc_toggle.set_description(stock_like_desc)
    self.stock_like_acc_toggle.show_description(True)
    self.stock_like_acc_toggle.set_visible(self.alpha_long_available and self.can_canfd_blended)
