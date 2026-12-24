"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""
from openpilot.selfdrive.ui.sunnypilot.layouts.settings.vehicle.brands.base import BrandSettings
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.multilang import tr, tr_noop
from openpilot.system.ui.sunnypilot.widgets.list_view import toggle_item_sp

OFFROAD_ONLY_DESCRIPTION = tr_noop("Enable \"Always Offroad\" in Device panel, or turn vehicle off to toggle.")

DESCRIPTIONS = {
  'camera_objects': tr_noop(
    'Use the list of objects that the stock Honda camera sends to the radar unit to measure the distance and speed of the lead car. ' +
    'The car\'s own cruise control still controls gas and brake, but this lead decides when to press Resume after a stop ' +
    'and when to show the forward collision warning. ' +
    'Accord 2018-22 with stock cruise only. Applies at the next start of the car.'
  ),
  'look_ahead_table': tr_noop(
    'Steer earlier into curves between 11 and 46 mph (18 to 74 km/h): the driving model looks up to 0.2 seconds further ahead. ' +
    'Accord with the angle steering (6x) EPS firmware only. Applies at the next start of the car.'
  ),
  'round_gauges': tr_noop(
    'Show the speed and the engine speed as round gauges on the driving screen, with the set speed, the speed limit sign ' +
    'and the steering angle inside. They replace the speed number, the MAX box and the speed limit sign at the top.'
  ),
}


class HondaSettings(BrandSettings):
  def __init__(self):
    super().__init__()
    self.camera_objects = toggle_item_sp(
      lambda: tr("Use Camera Objects for the Lead Car (Experimental)"),
      description=lambda: tr(DESCRIPTIONS["camera_objects"]),
      param="HondaCameraObjects",
    )
    self.look_ahead_table = toggle_item_sp(
      lambda: tr("Low-Speed Steering Look-Ahead (Experimental)"),
      description=lambda: tr(DESCRIPTIONS["look_ahead_table"]),
      param="HondaLookAheadTable",
    )
    self.round_gauges = toggle_item_sp(
      lambda: tr("Round Gauges"),
      description=lambda: tr(DESCRIPTIONS["round_gauges"]),
      param="RoundGauges",
    )
    self.items = [self.camera_objects, self.look_ahead_table, self.round_gauges]

  def update_settings(self):
    offroad = ui_state.is_offroad()
    for item, key in ((self.camera_objects, "camera_objects"), (self.look_ahead_table, "look_ahead_table")):
      desc = tr(DESCRIPTIONS[key])
      if not offroad:
        desc = f"<b>{tr(OFFROAD_ONLY_DESCRIPTION)}</b><br><br>{desc}"
      item.set_description(desc)
      item.action_item.set_enabled(offroad)
