"""
fork (pal23sp): the cruise buttons act like the car's own cruise under openpilot longitudinal control (the blended Palisade:
flag HyundaiFlagsSP.STOCK_CRUISE_BUTTONS, param StockCruiseButtons, read at the drive start). The panda safety follows the same
rules (opendbc/safety/modes/hyundai_common.h, HYUNDAI_PARAM_SP_STOCK_CRUISE_BUTTONS).

- Main press that turns cruise on: engage at once (buttonEnable on the press).
- Pause/resume (ButtonType.cancel) pressed while openpilot is not engaged: no buttonCancel; engage on its release
  (buttonEnable), if cruise main is on then. The set speed is chosen by the card (cruise_ext.py: the stored speed).
- Pause/resume pressed while engaged: pause on the press (buttonCancel), as before; its release then does nothing (openpilot is
  no longer engaged). A release seen while still engaged (the press was missed) cancels, as before.
The usual no-entry events still refuse an engagement. Without the flag nothing here runs.
"""
from openpilot.cereal import log, custom
from opendbc.car import structs
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP

EventName = log.OnroadEvent.EventName
EventNameSP = custom.OnroadEventSP.EventName
ButtonType = structs.CarState.ButtonEvent.Type

# the stalk sends one value at a time: a press of one of these shows that pause/resume is no longer held
OTHER_STALK_BUTTONS = (ButtonType.accelCruise, ButtonType.decelCruise, ButtonType.gapAdjustCruise)


def stock_cruise_buttons_enabled(CP, CP_SP) -> bool:
  return CP.brand == "hyundai" and bool(CP_SP.flags & HyundaiFlagsSP.STOCK_CRUISE_BUTTONS)


class StockCruiseButtons:
  def __init__(self, CP, CP_SP):
    self.active = stock_cruise_buttons_enabled(CP, CP_SP)
    self.resume_on_release = False  # the pause/resume press began while openpilot was not engaged

  def update(self, CS, CS_prev, events, events_sp, enabled: bool, mads_main_lkas: bool) -> None:
    """Call right after the car events are added. enabled: openpilot's state of the previous step.
    mads_main_lkas: MADS is on and turns the steering on with cruise main (MadsMainCruiseAllowed)."""
    if not self.active:
      return

    if enabled:
      self.resume_on_release = False

    cancel_event = resume = main_press = other_press = False
    for be in CS.buttonEvents:
      if be.type == ButtonType.cancel:
        cancel_event = True
        if be.pressed:
          self.resume_on_release = not enabled
        else:
          resume = self.resume_on_release
          self.resume_on_release = False
      elif be.type == ButtonType.mainCruise and be.pressed:
        main_press = True
      elif be.type in OTHER_STALK_BUTTONS and be.pressed:
        other_press = True

    # the release was lost (selfdrived skipped a carState): the button is no longer held, forget the press
    if other_press and not cancel_event:
      self.resume_on_release = False

    # not engaged: pause/resume does not cancel (it engages on its release). Engaged: both edges keep buttonCancel as without the
    # flag, so that the release still disengages when selfdrived missed the carState with the press.
    if cancel_event and not enabled:
      events.remove(EventName.buttonCancel)
    if resume and CS.cruiseState.available:
      events.add(EventName.buttonEnable)

    if main_press and CS.cruiseState.available and not CS_prev.cruiseState.available:
      events.add(EventName.buttonEnable)
      # MADS adds lkasEnable on main only when no enable event is present; keep its steering-on-main as before
      if mads_main_lkas:
        events_sp.add(EventNameSP.lkasEnable)
