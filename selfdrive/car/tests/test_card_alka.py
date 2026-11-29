from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.honda.interface import CarInterface as HondaInterface
from opendbc.car.honda.values import CAR as HONDA, HondaFlags
from opendbc.car.toyota.interface import CarInterface as ToyotaInterface
from opendbc.car.toyota.values import CAR as TOYOTA
from openpilot.selfdrive.car.card import dp_alka_supported


def _accord(eps_fw):
  fingerprint = gen_empty_fingerprint()
  fingerprint[1][0x1A3] = 8
  fw = [structs.CarParams.CarFw(ecu="eps", address=0x18DA30F1, subAddress=0, fwVersion=eps_fw, brand="honda")]
  return HondaInterface.get_params(HONDA.HONDA_ACCORD, fingerprint, fw, False, False, 0, False)


def test_no_alka_on_the_accord_angle_loop_eps():
  # dp - ALKA: the panda's angle setpoint check for this EPS allows steering only inside a cruise engagement
  CP = _accord(b"39990-TVA,A16C\x00\x00")
  assert CP.flags & HondaFlags.EPS_ANGLE_LOOP_FW
  assert not dp_alka_supported(CP)


def test_alka_elsewhere():
  assert dp_alka_supported(_accord(b"39990-TVA-A160\x00\x00"))  # stock EPS
  assert dp_alka_supported(_accord(b"39990-TVA,A160\x00\x00"))  # 2x torque image
  # HondaFlags bits mean something else on other brands
  CP = ToyotaInterface.get_non_essential_params(TOYOTA.TOYOTA_RAV4)
  CP.flags |= HondaFlags.EPS_ANGLE_LOOP_FW.value
  assert dp_alka_supported(CP)
