"""
Tests for the stock-like speed button timing (StockCruiseButtonTiming): with the toggle on the speed stalk waits 1 s (100 card frames)
before the 5 mph step, with it off 0.5 s (50 frames), as upstream. A release in frame r <= N after the press frame is a short press (+-1).
"""
from opendbc.car.structs import car
from openpilot.cereal import custom
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car.cruise import VCruiseHelper, CRUISE_LONG_PRESS, IMPERIAL_INCREMENT, V_CRUISE_INITIAL
from openpilot.sunnypilot.selfdrive.car.cruise_ext import DEFAULT_LONG_PRESS_FRAMES, STOCK_LONG_PRESS_FRAMES

ButtonEvent = car.CarState.ButtonEvent
ButtonType = car.CarState.ButtonEvent.Type


class TestStockButtonTiming(OpenpilotTestCase):
  def make(self, toggle: bool) -> VCruiseHelper:
    Params().put_bool("StockCruiseButtonTiming", toggle, block=True)
    h = VCruiseHelper(car.CarParams(pcmCruise=False), custom.CarParamsSP(pcmCruiseSpeed=True))
    for _ in range(2):
      h.update_v_cruise(car.CarState(cruiseState={"available": False}), enabled=False, is_metric=False)
    h.initialize_v_cruise(car.CarState(vEgo=V_CRUISE_INITIAL * CV.KPH_TO_MS), V_CRUISE_INITIAL)
    return h

  @staticmethod
  def hold(h, btn, release_frame, total_frames):
    """Press in frame 0, release in frame release_frame (None: never). Returns {frame: change of the set speed in kph}."""
    changes, last = {}, h.v_cruise_kph
    for f in range(total_frames):
      CS = car.CarState(cruiseState={"available": True})
      pressed = True if f == 0 else False
      CS.buttonEvents = [ButtonEvent(type=btn, pressed=pressed)] if f in (0, release_frame) else []
      h.update_v_cruise(CS, enabled=True, is_metric=False)
      if h.v_cruise_kph != last:
        changes[f] = round(h.v_cruise_kph - last, 1)
      last = h.v_cruise_kph
    return changes

  def test_constants(self):
    assert DEFAULT_LONG_PRESS_FRAMES == CRUISE_LONG_PRESS == 50 and STOCK_LONG_PRESS_FRAMES == 100

  def test_toggle_on_jump_at_one_second(self):
    for btn, sign in ((ButtonType.accelCruise, 1), (ButtonType.decelCruise, -1)):
      changes = self.hold(self.make(True), btn, None, 230)
      assert list(changes) == [100, 200]  # first step and repeat 1.0 s apart, nothing at 0.5 s
      assert all(c * sign >= 7 for c in changes.values())  # the 5 mph step (8 kph)

  def test_toggle_on_short_press_is_plus_minus_one(self):
    for btn, sign in ((ButtonType.accelCruise, 1), (ButtonType.decelCruise, -1)):
      for r in (60, 90, 100):  # 0.6 s, 0.9 s, 1.0 s
        assert self.hold(self.make(True), btn, r, r + 3) == {r: round(sign * IMPERIAL_INCREMENT, 1)}, r

  def test_toggle_on_release_after_jump_adds_nothing(self):
    assert list(self.hold(self.make(True), ButtonType.accelCruise, 130, 160)) == [100]

  def test_toggle_off_is_upstream(self):
    changes = self.hold(self.make(False), ButtonType.accelCruise, None, 130)
    assert list(changes) == [50, 100]
    assert self.hold(self.make(False), ButtonType.accelCruise, 40, 45) == {40: round(IMPERIAL_INCREMENT, 1)}

  def test_toggle_change_is_read_without_restart(self):
    h = self.make(True)
    Params().put_bool("StockCruiseButtonTiming", False, block=True)
    h.read_custom_set_speed_params()
    assert list(self.hold(h, ButtonType.accelCruise, None, 60)) == [50]
