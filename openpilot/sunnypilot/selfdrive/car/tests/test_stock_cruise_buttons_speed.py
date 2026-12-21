"""
Set speed at an engagement with the cruise buttons like the car's own cruise (HyundaiFlagsSP.STOCK_CRUISE_BUTTONS), the card's side:
R2 pause/resume resumes the stored speed (the current speed when none is stored), R4 main and "-" set the current speed with a 20 mph
minimum (the speedometer speed while the stock-like cruise runs), R5 the engage button chooses the speed even when carControl arrives
one or two steps after the button. Without the flag: today's values.
"""
from opendbc.car.structs import car
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
from openpilot.cereal import custom
from openpilot.common.constants import CV
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.car.cruise import VCruiseHelper, V_CRUISE_INITIAL, V_CRUISE_UNSET

ButtonEvent = car.CarState.ButtonEvent
ButtonType = car.CarState.ButtonEvent.Type
PRESS, RELEASE = True, False
CANCEL, MAIN, ACCEL, DECEL = ButtonType.cancel, ButtonType.mainCruise, ButtonType.accelCruise, ButtonType.decelCruise
MPH = CV.MPH_TO_MS


class Card:
  """the card's calls into VCruiseHelper (card.py state_update): update every step, initialize on the step carControl.enabled rises,
  with the previous carState"""
  def __init__(self, flag=True, stock_like=False, is_metric=False):
    flags = (HyundaiFlagsSP.STOCK_CRUISE_BUTTONS.value if flag else 0) | (HyundaiFlagsSP.STOCK_LIKE_ACC.value if stock_like else 0)
    self.h = VCruiseHelper(car.CarParams(brand="hyundai", pcmCruise=False), custom.CarParamsSP(pcmCruiseSpeed=True, flags=flags))
    self.is_metric = is_metric
    self.cc_enabled = False
    self.available = False
    self.CS_prev = car.CarState()

  def step(self, *buttons, v=20 * MPH, v_cluster=None, enabled=None, available=None):
    if available is not None:
      self.available = available
    CS = car.CarState(vEgo=v, vEgoCluster=v if v_cluster is None else v_cluster, cruiseState={"available": self.available})
    CS.buttonEvents = [ButtonEvent(type=t, pressed=p) for t, p in buttons]
    cc_prev = self.cc_enabled
    if enabled is not None:
      self.cc_enabled = enabled
    self.h.update_v_cruise(CS, self.cc_enabled, self.is_metric)
    if self.cc_enabled and not cc_prev:
      self.h.initialize_v_cruise(self.CS_prev, V_CRUISE_INITIAL)
    self.CS_prev = CS

  @property
  def mph(self):
    """the set speed as the car's cluster shows it (the packer rounds VSetDis)"""
    return round(self.h.v_cruise_kph * CV.KPH_TO_MPH)

  def engage(self, release, lag=1, **kw):
    """the release step of an engage button, then carControl.enabled after `lag` steps (1 = the normal next step)"""
    self.step(release, **kw)
    for i in range(lag):
      self.step(enabled=True if i == lag - 1 else None, **kw)

  def pause(self, **kw):
    self.step((CANCEL, PRESS), enabled=False, **kw)
    self.step((CANCEL, RELEASE), **kw)


class TestStockButtonsSetSpeed(OpenpilotTestCase):
  def test_r4_main_and_minus_set_current_speed_min_20_mph(self):
    for btn in ((MAIN, PRESS), (DECEL, RELEASE)):
      for v, want in ((2, 20), (16, 20), (20, 20), (37.4, 37), (55.6, 56), (71, 71)):
        with self.subTest(btn=btn, v=v):
          c = Card()
          c.step(available=True, v=v * MPH)
          c.engage(btn, v=v * MPH)
          assert c.mph == want, c.mph
          assert abs(c.h.v_cruise_kph * CV.KPH_TO_MPH - want) < 0.05  # a whole mph, as the speedometer

  def test_r4_cluster_speed_with_stock_like_cruise(self):
    for stock_like, want in ((True, 56), (False, 55)):
      c = Card(stock_like=stock_like)
      c.step(available=True)
      c.engage((DECEL, RELEASE), v=54.6 * MPH, v_cluster=56 * MPH)  # vEgo 1-2 mph below the speedometer at speed
      assert c.mph == want, (stock_like, c.mph)

  def test_r4_metric_min_30_kph(self):
    for v_kph, want in ((10, 30), (30, 30), (88.4, 88)):
      c = Card(is_metric=True)
      c.step(available=True)
      c.engage((DECEL, RELEASE), v=v_kph * CV.KPH_TO_MS)
      assert c.h.v_cruise_kph == want, (v_kph, c.h.v_cruise_kph)

  def test_r2_pause_resume_resumes_stored_speed(self):
    for lag in (1, 2, 3):
      c = Card()
      c.step(available=True)
      c.engage((DECEL, RELEASE), v=60 * MPH)
      assert c.mph == 60
      c.pause(v=60 * MPH)
      c.step((CANCEL, PRESS), v=3 * MPH)  # works down to standstill speeds
      c.engage((CANCEL, RELEASE), lag=lag, v=3 * MPH)
      assert c.mph == 60, (lag, c.mph)

  def test_r2_nothing_stored_takes_current_speed(self):
    c = Card()
    c.step((MAIN, PRESS), available=True)
    c.step((CANCEL, PRESS), v=45 * MPH)
    assert c.h.v_cruise_kph == V_CRUISE_UNSET
    c.engage((CANCEL, RELEASE), v=45 * MPH)
    assert c.mph == 45

  def test_r3_plus_resumes_stored_speed(self):
    c = Card()
    c.step(available=True)
    c.engage((DECEL, RELEASE), v=75 * MPH)
    c.pause()
    c.engage((ACCEL, RELEASE), v=30 * MPH)
    assert c.mph == 75

  def test_r5_late_carcontrol(self):
    # the 3/76 race (000001e7--14: stored 75 -> 25): carControl one or two steps late, the previous carState lacks the release
    for flag, want in ((True, 75), (False, 25)):
      for lag in (2, 3):
        with self.subTest(flag=flag, lag=lag):
          c = Card(flag=flag)
          c.step(available=True)
          c.engage((DECEL, RELEASE), v=75 * MPH)
          c.pause()
          c.engage((ACCEL, RELEASE), lag=lag, v=20 * MPH)
          assert c.mph == want, c.mph

  def test_r5_intent_expires_after_0_3_s(self):
    c = Card()
    c.step(available=True)
    c.engage((DECEL, RELEASE), v=75 * MPH)
    c.pause()
    c.engage((ACCEL, RELEASE), lag=32, v=30 * MPH)  # an engagement 0.32 s after the button: not from it, today's logic
    assert c.h.v_cruise_kph == round(30 * MPH * CV.MS_TO_KPH)

  def test_r5_intent_used_once(self):
    c = Card()
    c.step(available=True)
    c.engage((DECEL, RELEASE), v=50 * MPH)
    assert c.h.engage_intent is None

  def test_flag_off_today(self):
    # "-" and main: vEgo in km/h with the 40 km/h floor; pause/resume engages nothing here (selfdrived refuses) and sets no intent
    c = Card(flag=False)
    c.step(available=True)
    c.engage((DECEL, RELEASE), v=10 * MPH)
    assert c.h.v_cruise_kph == V_CRUISE_INITIAL
    c = Card(flag=False)
    c.step(available=True)
    c.engage((DECEL, RELEASE), v=55.6 * MPH, v_cluster=57 * MPH)
    assert c.h.v_cruise_kph == round(55.6 * MPH * CV.MS_TO_KPH)
    c.pause()
    assert c.h.engage_intent is None
    c.engage((ACCEL, RELEASE), v=20 * MPH)
    assert c.h.v_cruise_kph == round(55.6 * MPH * CV.MS_TO_KPH)

  def test_speed_steps_after_engagement_unchanged(self):
    c = Card()
    c.step(available=True)
    c.engage((DECEL, RELEASE), v=50 * MPH)
    c.step((ACCEL, PRESS))
    c.step((ACCEL, RELEASE))
    assert c.mph == 51
    c.step((DECEL, PRESS))
    c.step((DECEL, RELEASE))
    assert c.mph == 50
