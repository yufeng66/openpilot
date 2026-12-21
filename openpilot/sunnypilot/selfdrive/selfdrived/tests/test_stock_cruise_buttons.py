"""
Cruise buttons like the car's own cruise under openpilot longitudinal (HyundaiFlagsSP.STOCK_CRUISE_BUTTONS), selfdrived's side.
The real car events (CarEvents) and the real state machine of selfdrived run on each step; the scenarios S1 to S8 match the
panda's (opendbc_repo/opendbc/safety/tests/test_hyundai_can_canfd_blended.py, TestHyundaiCanCanfdBlendedStockButtons).
"""
from opendbc.car.structs import car
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
from openpilot.cereal import custom, log
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car.car_events import CarEvents
from openpilot.selfdrive.selfdrived.events import Events
from openpilot.selfdrive.selfdrived.state import StateMachine
from openpilot.sunnypilot.selfdrive.selfdrived.events import EventsSP
from openpilot.sunnypilot.selfdrive.selfdrived.stock_cruise_buttons import StockCruiseButtons
from openpilot.sunnypilot.selfdrive.selfdrived.tests.test_distance_bar import make_selfdrived

EventName = log.OnroadEvent.EventName
EventNameSP = custom.OnroadEventSP.EventName
ButtonEvent = car.CarState.ButtonEvent
ButtonType = car.CarState.ButtonEvent.Type
State = log.SelfdriveState.OpenpilotState

PRESS, RELEASE = True, False
CANCEL, MAIN, ACCEL, DECEL = ButtonType.cancel, ButtonType.mainCruise, ButtonType.accelCruise, ButtonType.decelCruise


class Drive:
  """selfdrived's event path for the button rules: car events, then the module, then the state machine"""
  def __init__(self, flag: bool = True, mads_main_lkas: bool = False, available: bool = False):
    CP = car.CarParams(brand="hyundai", carFingerprint="HYUNDAI_PALISADE", pcmCruise=False, openpilotLongitudinalControl=True)
    CP_SP = custom.CarParamsSP(flags=HyundaiFlagsSP.STOCK_CRUISE_BUTTONS.value if flag else 0)
    self.car_events = CarEvents(CP)
    self.buttons = StockCruiseButtons(CP, CP_SP)
    self.state_machine = StateMachine()
    self.mads_main_lkas = mads_main_lkas
    self.enabled = False
    self.available = available
    self.CS_prev = car.CarState(cruiseState={"available": available}, gearShifter=car.CarState.GearShifter.drive)

  def step(self, *buttons, extra=(), available=None, toggles=True):
    if available is not None:
      self.available = available
    events_in = [ButtonEvent(type=t, pressed=p) for t, p in buttons]
    # main toggles cruise on its press, as the Hyundai car state does (mads.py get_main_cruise)
    if toggles and any(b.type == MAIN and b.pressed for b in events_in):
      self.available = not self.available
    CS = car.CarState(cruiseState={"available": self.available}, gearShifter=car.CarState.GearShifter.drive, vEgo=20.)
    CS.buttonEvents = events_in
    CS.buttonEnable = any(b.type in (ACCEL, DECEL) and not b.pressed for b in events_in)  # opendbc interfaces.py
    events = Events()
    events_sp = EventsSP()
    events.add_from_msg(self.car_events.update(CS, self.CS_prev, car.CarControl()).to_msg())
    for e in extra:
      events.add(e)
    self.buttons.update(CS, self.CS_prev, events, events_sp, self.enabled, self.mads_main_lkas)
    self.enabled, _ = self.state_machine.update(events)
    self.CS_prev = CS
    self.events, self.events_sp = events, events_sp
    return self.enabled

  def names(self):
    return sorted(self.events.names)


class TestStockCruiseButtons(OpenpilotTestCase):
  def engaged(self, **kw):
    d = Drive(**kw)
    assert d.step((MAIN, PRESS))
    d.step((MAIN, RELEASE))
    return d

  def test_s1_main_on_engages_main_off_disengages(self):
    d = Drive()
    assert d.step((MAIN, PRESS))  # on the press
    assert d.events.has(EventName.buttonEnable)
    assert d.step((MAIN, RELEASE))
    assert d.step()
    assert not d.step((MAIN, PRESS))  # main off: wrongCarMode disengages
    assert d.events.has(EventName.wrongCarMode) and not d.events.has(EventName.buttonEnable)
    assert not d.step((MAIN, RELEASE))

  def test_s2_pause_while_engaged_pauses_on_press_release_does_nothing(self):
    d = self.engaged()
    assert not d.step((CANCEL, PRESS))
    assert d.events.has(EventName.buttonCancel)
    assert not d.step((CANCEL, RELEASE))
    assert not d.events.has(EventName.buttonCancel) and not d.events.has(EventName.buttonEnable)
    assert not d.step()

  def test_s3_resume_while_paused_engages_on_release(self):
    d = self.engaged()
    d.step((CANCEL, PRESS))
    d.step((CANCEL, RELEASE))  # paused, main on
    assert not d.step((CANCEL, PRESS))
    assert not d.events.has(EventName.buttonCancel)  # removed: it would carry NO_ENTRY into the release
    assert d.step((CANCEL, RELEASE))
    assert d.events.has(EventName.buttonEnable) and not d.events.has(EventName.buttonCancel)

  def test_s4_not_engaged_with_main_on(self):
    # the panda may still allow (heartbeat window); openpilot is not engaged: the press is a resume. Main on with "-" refused before.
    d = Drive()
    d.step((MAIN, PRESS), extra=[EventName.pedalPressed])  # main on, the engagement refused
    assert not d.enabled
    d.step((MAIN, RELEASE))
    assert not d.step((CANCEL, PRESS))
    assert d.step((CANCEL, RELEASE))

  def test_s5_held_press(self):
    for engaged in (True, False):
      with self.subTest(engaged=engaged):
        d = self.engaged()
        if not engaged:
          d.step((CANCEL, PRESS))
          d.step((CANCEL, RELEASE))
        d.step((CANCEL, PRESS))
        for _ in range(200):  # 2 s held, no events
          assert not d.step()
        assert d.step((CANCEL, RELEASE)) == (not engaged)

  def test_s5_release_into_another_button(self):
    d = self.engaged()
    d.step((CANCEL, PRESS))
    d.step((CANCEL, RELEASE))
    d.step((CANCEL, PRESS))
    assert d.step((CANCEL, RELEASE), (ACCEL, PRESS))  # one stalk value: 4 -> 1
    assert d.step((ACCEL, RELEASE))

  def test_s5_lost_release(self):
    d = self.engaged()
    d.step((CANCEL, PRESS))
    d.step((CANCEL, RELEASE))
    d.step((CANCEL, PRESS))
    assert d.buttons.resume_on_release
    assert not d.step((DECEL, PRESS))  # the cancel release was never seen
    assert not d.buttons.resume_on_release
    assert not d.step((DECEL, PRESS), (DECEL, RELEASE), extra=[EventName.pedalPressed])  # "-" refused
    assert not d.step((CANCEL, RELEASE))  # a stray release: no resume
    assert not d.events.has(EventName.buttonEnable) and not d.events.has(EventName.buttonCancel)

  def test_s5_lost_press(self):
    d = self.engaged()
    d.step((CANCEL, PRESS))
    d.step((CANCEL, RELEASE))
    assert not d.step((CANCEL, RELEASE))  # release without a seen press
    assert not d.events.has(EventName.buttonEnable)

  def test_latch_cleared_at_enable(self):
    d = Drive(available=True)
    d.step((CANCEL, PRESS))
    assert d.buttons.resume_on_release
    assert d.step((ACCEL, RELEASE))  # an engagement while held (a stray "+" release)
    d.step()
    assert not d.buttons.resume_on_release
    assert not d.step((CANCEL, RELEASE))  # a release while engaged cancels (as without the flag); it does not engage
    assert d.events.has(EventName.buttonCancel) and not d.events.has(EventName.buttonEnable)

  def test_lost_press_while_engaged_release_disengages(self):
    # selfdrived missed the carState with the press (the panda paused on it): the release disengages on its step, as without the flag
    d = self.engaged()
    assert d.step()
    assert not d.step((CANCEL, RELEASE))
    assert d.events.has(EventName.buttonCancel) and not d.events.has(EventName.buttonEnable)
    assert not d.step()

  def test_s6_brake_after_resume(self):
    d = self.engaged()
    d.step((CANCEL, PRESS))
    d.step((CANCEL, RELEASE))
    d.step((CANCEL, PRESS))
    assert d.step((CANCEL, RELEASE))
    assert not d.step(extra=[EventName.pedalPressed])

  def test_refused_entries(self):
    # main press with a no-entry event: refused, main stays on
    d = Drive()
    assert not d.step((MAIN, PRESS), extra=[EventName.pedalPressed])
    assert d.available and d.events.has(EventName.buttonEnable)
    # pause/resume release with a no-entry event: refused
    d = self.engaged()
    d.step((CANCEL, PRESS))
    d.step((CANCEL, RELEASE))
    d.step((CANCEL, PRESS))
    assert not d.step((CANCEL, RELEASE), extra=[EventName.pedalPressed])
    # pause/resume with main off: nothing, no enable event (no alert), as the car
    d = Drive()
    assert not d.step((CANCEL, PRESS))
    assert not d.step((CANCEL, RELEASE))
    assert not d.events.has(EventName.buttonEnable) and not d.events.has(EventName.buttonCancel)
    # "-" with main off: refused by wrongCarMode with its alert, as today
    assert not d.step((DECEL, PRESS))
    assert not d.step((DECEL, RELEASE))
    assert d.events.has(EventName.buttonEnable) and d.events.has(EventName.wrongCarMode)

  def test_plus_and_minus_unchanged(self):
    d = self.engaged()
    d.step((CANCEL, PRESS))
    d.step((CANCEL, RELEASE))
    for btn in (ACCEL, DECEL):
      d2 = Drive(available=True)
      assert not d2.step((btn, PRESS))
      assert d2.step((btn, RELEASE))

  def test_s7_flag_off_events_untouched(self):
    seqs = [[(MAIN, PRESS)], [(MAIN, RELEASE)], [(CANCEL, PRESS)], [(CANCEL, RELEASE)], [], [(DECEL, PRESS)], [(DECEL, RELEASE)],
            [(CANCEL, PRESS)], [(CANCEL, RELEASE)], [(CANCEL, PRESS)], [(CANCEL, RELEASE)], [(ACCEL, PRESS)], [(ACCEL, RELEASE)],
            [(MAIN, PRESS)], [(CANCEL, PRESS)], [(CANCEL, RELEASE)], [(MAIN, PRESS)], [(MAIN, RELEASE)]]
    off = Drive(flag=False)
    without = Drive(flag=False)
    without.buttons.update = lambda *a, **k: None  # the module not called at all
    for s in seqs:
      assert off.step(*s) == without.step(*s), s
      assert off.names() == without.names(), s
    # today: main only turns cruise on, pause/resume never engages, "-" engages
    d = Drive(flag=False)
    assert not d.step((MAIN, PRESS)) and d.available
    assert not d.step((CANCEL, PRESS)) and d.events.has(EventName.buttonCancel)
    assert not d.step((CANCEL, RELEASE)) and d.events.has(EventName.buttonCancel)
    assert d.step((DECEL, RELEASE))
    assert not d.step((CANCEL, PRESS)) and d.events.has(EventName.buttonCancel)

  def test_s8_main_without_rising_cruise(self):
    # the cruise main state does not rise with the press (main not toggleable): nothing
    d = Drive()
    assert not d.step((MAIN, PRESS), toggles=False)
    assert not d.events.has(EventName.buttonEnable)

  def test_mads_steering_on_main_kept(self):
    d = Drive(mads_main_lkas=True)
    d.step((MAIN, PRESS))
    assert d.events_sp.has(EventNameSP.lkasEnable)
    d = Drive(mads_main_lkas=False)
    d.step((MAIN, PRESS))
    assert not d.events_sp.has(EventNameSP.lkasEnable)

  def test_flag_needs_hyundai(self):
    CP_SP = custom.CarParamsSP(flags=HyundaiFlagsSP.STOCK_CRUISE_BUTTONS.value)
    assert not StockCruiseButtons(car.CarParams(brand="toyota"), CP_SP).active
    assert StockCruiseButtons(car.CarParams(brand="hyundai"), CP_SP).active


class TestStockCruiseButtonsSelfdriveD(OpenpilotTestCase):
  """the module is wired into SelfdriveD.update_events, and MADS still turns the steering on with main"""
  def make(self, flag: bool, mads: bool = False):
    self.params.put_bool("Mads", mads)
    self.params.put_bool("MadsMainCruiseAllowed", True)
    self.params.put_bool("MadsUnifiedEngagementMode", False)
    sd = make_selfdrived(stock_like=False)
    sd.car_events.CP.carFingerprint = "HYUNDAI_PALISADE"  # the car events read the interface of the platform
    if flag:
      CP_SP = custom.CarParamsSP.new_message()
      CP_SP.flags = HyundaiFlagsSP.STOCK_CRUISE_BUTTONS.value
      sd.stock_cruise_buttons = StockCruiseButtons(sd.CP, CP_SP.as_reader())
    return sd

  @staticmethod
  def cs(available, *buttons):
    CS = car.CarState.new_message()
    CS.canValid = True
    CS.cruiseState.available = available
    CS.gearShifter = car.CarState.GearShifter.drive
    ev = CS.init('buttonEvents', len(buttons))
    for e, (t, p) in zip(ev, buttons, strict=True):
      e.type = t
      e.pressed = p
    return CS.as_reader()

  def run_step(self, sd, CS):
    sd.update_events(CS)
    sd.enabled, sd.active = sd.state_machine.update(sd.events)
    sd.mads.update(CS)
    sd.CS_prev = CS

  def setUp(self):
    super().setUp()
    from openpilot.common.params import Params
    self.params = Params()

  def test_wiring(self):
    for flag in (True, False):
      with self.subTest(flag=flag):
        sd = self.make(flag)
        sd.CS_prev = self.cs(False)
        sd.update_events(self.cs(True, (MAIN, PRESS)))
        assert sd.events.has(EventName.buttonEnable) == flag
        sd.CS_prev = self.cs(True)
        sd.enabled = False
        sd.update_events(self.cs(True, (CANCEL, PRESS)))
        assert sd.events.has(EventName.buttonCancel) == (not flag)
        sd.CS_prev = self.cs(True)
        sd.update_events(self.cs(True, (CANCEL, RELEASE)))
        assert sd.events.has(EventName.buttonEnable) == flag
        assert sd.events.has(EventName.buttonCancel) == (not flag)

  def test_mads_lkas_on_main(self):
    for flag in (True, False):
      with self.subTest(flag=flag):
        sd = self.make(flag, mads=True)
        sd.CS_prev = self.cs(False)
        CS = self.cs(True, (MAIN, PRESS))
        sd.update_events(CS)
        sd.enabled, sd.active = sd.state_machine.update(sd.events)
        sd.mads.update(CS)
        assert sd.events_sp.has(EventNameSP.lkasEnable)  # MADS turns the steering on with main, with and without the flag
