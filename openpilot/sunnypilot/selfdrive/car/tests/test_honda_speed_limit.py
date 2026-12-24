import unittest

from opendbc.car import gen_empty_fingerprint
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.honda.hondacan import honda_checksum
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR
from openpilot.selfdrive.car.helpers import convert_to_capnp


class TestHondaSpeedLimitSign(unittest.TestCase):
  def test_reaches_car_state_sp(self):
    """The Accord's camera sign ends in the message field sunnypilot's speed limit code reads, as card converts it."""
    fingerprint = gen_empty_fingerprint()
    fingerprint[1][0x1A3] = 8
    CP = CarInterface.get_params(CAR.HONDA_ACCORD, fingerprint, [], False, False, False)
    CI = CarInterface(CP, CarInterface.get_params_sp(CP, CAR.HONDA_ACCORD, fingerprint, [], False, False, False))

    for t, (raw, mph) in enumerate(((0xCB, 55), (0x7D, 0))):  # 55 mph, then no sign
      dat = bytearray(8)
      dat[2] = raw
      dat[7] = honda_checksum(0x35E, None, dat)
      _, CS_SP = CI.update([(1_000_000_000 + t * 100_000_000, [(0x35E, bytes(dat), 1)])])
      self.assertAlmostEqual(convert_to_capnp(CS_SP).speedLimit, mph * CV.MPH_TO_MS, places=5)


if __name__ == "__main__":
  unittest.main()
