"""
controlsd_ext gives controlsd the bar for hudControl.leadDistanceBars: 4 only when selfdrived has bar 4 on (selfdriveStateSP.distanceBars) and the
stock-like cruise runs on the car; in every other case the personality + 1 that upstream sends (1-3). The personality itself stays 0-2.
"""
import unittest
from types import SimpleNamespace
from unittest import mock

from opendbc.car import structs
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP
from openpilot.cereal import custom, log, messaging
from openpilot.selfdrive.controls.controlsd import Controls
from openpilot.sunnypilot.selfdrive.controls.controlsd_ext import ControlsExt

Personality = log.LongitudinalPersonality


class FakeParams:
  def __init__(self, stock_like):
    self.stock_like = stock_like

  def get(self, key, block=False, return_default=False):
    if key == "CarParamsSP":
      CP_SP = custom.CarParamsSP.new_message()
      if self.stock_like:
        CP_SP.flags |= HyundaiFlagsSP.STOCK_LIKE_ACC.value
      return CP_SP.to_bytes()
    return 0


def make_ext(stock_like=True, brand="hyundai", openpilot_long=True):
  CP = structs.CarParams()
  CP.brand = brand
  CP.openpilotLongitudinalControl = openpilot_long
  return ControlsExt(CP, FakeParams(stock_like))


def fake_sm(personality, distance_bars):
  ss = messaging.new_message('selfdriveState').selfdriveState
  ss.personality = personality
  ss_sp = messaging.new_message('selfdriveStateSP').selfdriveStateSP
  ss_sp.distanceBars = distance_bars
  return {'selfdriveState': ss, 'selfdriveStateSP': ss_sp}


class TestDistanceBars(unittest.TestCase):
  def test_bar_4_reaches_the_car_in_the_stock_like_cruise(self):
    self.assertEqual(make_ext().get_distance_bars(fake_sm(Personality.relaxed, 4)), 4)

  def test_bars_1_to_3_are_the_personality_plus_1(self):
    ext = make_ext()
    for personality in (Personality.aggressive, Personality.standard, Personality.relaxed):
      self.assertEqual(ext.get_distance_bars(fake_sm(personality, int(personality) + 1)), int(personality) + 1)

  def test_bar_3_when_the_message_says_nothing(self):
    # logs and replays from before the field existed: distanceBars is 0
    self.assertEqual(make_ext().get_distance_bars(fake_sm(Personality.relaxed, 0)), 3)

  def test_the_sunnypilot_cruise_never_sends_bar_4(self):
    self.assertEqual(make_ext(stock_like=False).get_distance_bars(fake_sm(Personality.relaxed, 4)), 3)

  def test_another_brand_never_sends_bar_4(self):
    self.assertEqual(make_ext(brand="toyota").get_distance_bars(fake_sm(Personality.relaxed, 4)), 3)

  def test_no_long_control_never_sends_bar_4(self):
    self.assertEqual(make_ext(openpilot_long=False).get_distance_bars(fake_sm(Personality.relaxed, 4)), 3)

  def test_the_personality_is_never_above_2(self):
    self.assertEqual(max(int(v) for v in Personality.schema.enumerants.values()), 2)

  def test_the_field_is_in_the_services_controlsd_listens_to(self):
    self.assertIn('selfdriveStateSP', make_ext().sm_services_ext)

  def test_bar_4_survives_the_wire(self):
    msg = messaging.new_message('selfdriveStateSP')
    msg.selfdriveStateSP.distanceBars = 4
    self.assertEqual(messaging.log_from_bytes(msg.to_bytes()).selfdriveStateSP.distanceBars, 4)
    self.assertEqual(messaging.new_message('selfdriveStateSP').selfdriveStateSP.distanceBars, 0)


class FakeSM(dict):
  def __init__(self, personality, distance_bars):
    super().__init__(fake_sm(personality, distance_bars))
    self['carState'] = messaging.new_message('carState').carState
    self['longitudinalPlan'] = messaging.new_message('longitudinalPlan').longitudinalPlan
    self['driverMonitoringState'] = messaging.new_message('driverMonitoringState').driverMonitoringState
    self['driverAssistance'] = messaging.new_message('driverAssistance').driverAssistance
    self['carOutput'] = messaging.new_message('carOutput').carOutput
    self.valid = {'driverAssistance': False}
    self.logMonoTime = {'longitudinalPlan': 0, 'modelV2': 0}


def controls_publish(stock_like, personality, distance_bars):
  """Controls.publish with just the state it reads: the hudControl.leadDistanceBars of the CarControl it sends"""
  ctl = object.__new__(Controls)
  ControlsExt.__init__(ctl, make_ext(stock_like).CP, FakeParams(stock_like))
  ctl.sm = FakeSM(personality, distance_bars)
  ctl.pm = mock.MagicMock()
  ctl.curvature = ctl.desired_curvature = 0.0
  ctl.calibrated_pose = None
  ctl.lat_active = False
  ctl.CP_SP = SimpleNamespace(pcmCruiseSpeed=True)
  ctl.LoC = SimpleNamespace(long_control_state=structs.CarControl.Actuators.LongControlState.off,
                            pid=SimpleNamespace(p=0.0, i=0.0, f=0.0))
  CC = structs.CarControl()
  ctl.publish(CC, log.ControlsState.LateralPIDState.new_message())
  return CC.hudControl.leadDistanceBars


class TestControlsdPublish(unittest.TestCase):
  def test_the_car_gets_bar_4_in_the_stock_like_cruise(self):
    self.assertEqual(controls_publish(True, Personality.relaxed, 4), 4)

  def test_the_car_gets_the_personality_plus_1_otherwise(self):
    for personality in (Personality.aggressive, Personality.standard, Personality.relaxed):
      self.assertEqual(controls_publish(True, personality, int(personality) + 1), int(personality) + 1)
      self.assertEqual(controls_publish(False, personality, int(personality) + 1), int(personality) + 1)
    self.assertEqual(controls_publish(False, Personality.relaxed, 4), 3)
