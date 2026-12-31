"""fork (pal23sp), test branch: the two camera fault test switches are on by default. From an empty params store through the car process' param list
to the flags that the car code reads."""
from opendbc.car.car_helpers import interfaces
from opendbc.car.hyundai.values import CAR
from opendbc.sunnypilot.car.hyundai.tests.test_stock_like_acc import palisade_fingerprint
from opendbc.sunnypilot.car.hyundai.values import CAMERA_FAULT_TEST_FLAGS, HyundaiFlagsSP
from opendbc.sunnypilot.car.interfaces import setup_interfaces
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.sunnypilot.selfdrive.car.interfaces import initialize_params

FLAGS = {"HyundaiSendFcaIdle": HyundaiFlagsSP.SEND_FCA_IDLE, "HyundaiSendCameraMotion": HyundaiFlagsSP.SEND_CAMERA_MOTION}


def camera_test_flags(params, alpha_long=True):
  candidate, fp = CAR.HYUNDAI_PALISADE_2023, palisade_fingerprint(False, True)
  CarInterface = interfaces[candidate]
  CP = CarInterface.get_params(candidate, fp, [], alpha_long, False, False)
  CP_SP = CarInterface.get_params_sp(CP, candidate, fp, [], alpha_long, False, False)
  assert CP.openpilotLongitudinalControl == alpha_long
  setup_interfaces(CarInterface, CP, CP_SP, initialize_params(params), None, None)
  return CP_SP.flags & CAMERA_FAULT_TEST_FLAGS


class TestCameraFaultTestParams(OpenpilotTestCase):
  def test_on_by_default_only_with_openpilot_longitudinal(self):
    params = Params()
    for param in FLAGS:
      self.assertIsNone(params.get(param))  # nothing stored
    self.assertEqual(camera_test_flags(params), CAMERA_FAULT_TEST_FLAGS)
    self.assertEqual(camera_test_flags(params, alpha_long=False), 0)

  def test_a_stored_off_stays_off(self):
    params = Params()
    for param, flag in FLAGS.items():
      params.put_bool(param, False, block=True)
      self.assertEqual(camera_test_flags(params), CAMERA_FAULT_TEST_FLAGS & ~flag)
      params.put_bool(param, True, block=True)
    for param in FLAGS:
      params.put_bool(param, False, block=True)
    self.assertEqual(camera_test_flags(params), 0)
