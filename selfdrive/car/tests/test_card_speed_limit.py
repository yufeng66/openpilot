"""card publishes the car's own speed limit sign in carStateExt (display only), through the real Car.state_publish."""
import pytest

from opendbc.car import gen_empty_fingerprint
from opendbc.car.common.conversions import Conversions as CV
from opendbc.car.honda.hondacan import honda_checksum
from opendbc.car.honda.interface import CarInterface as HondaInterface
from opendbc.car.honda.values import CAR as HONDA
from opendbc.car.toyota.interface import CarInterface as ToyotaInterface
from opendbc.car.toyota.values import CAR as TOYOTA
from openpilot.selfdrive.car import card


class _Params:
  """Params with every toggle off (dp's setting keys enter params_keys.h only in the device build)."""
  def get_bool(self, key, block=False):
    return False

  def get(self, key, block=False, return_default=False):
    return None

  def put(self, key, dat, block=False):
    pass

  put_bool = put


class _PubMaster:
  def __init__(self):
    self.sent = {}

  def send(self, name, msg):
    self.sent[name] = msg


def _accord():
  fingerprint = gen_empty_fingerprint()
  fingerprint[1][0x1A3] = 8
  return HondaInterface(HondaInterface.get_params(HONDA.HONDA_ACCORD, fingerprint, [], False, False, 0, False))


def _sign_frame(raw):
  dat = bytearray(8)
  dat[2] = raw
  dat[7] = honda_checksum(0x35E, None, dat)
  return 0x35E, bytes(dat), 1


@pytest.fixture(autouse=True)
def _no_params(monkeypatch):
  monkeypatch.setattr(card, "Params", _Params)


def _publish(ci, packets):
  car = card.Car(CI=ci)
  car.pm = _PubMaster()
  CS = ci.update(packets)
  car.state_publish(CS, None)
  ext = car.pm.sent['carStateExt']
  assert ext.valid == CS.canValid
  assert car.pm.sent['carState'].carState.canValid == CS.canValid
  return ext.carStateExt


def test_card_publishes_the_accord_sign():
  ext = _publish(_accord(), [(1_000_000_000, [_sign_frame(0xCB)])])
  assert ext.speedLimit == pytest.approx(55 * CV.MPH_TO_MS, rel=1e-6)  # Float32
  assert round(ext.speedLimit * CV.MS_TO_MPH) == 55
  assert not ext.lkasOn


def test_card_publishes_none():
  assert _publish(_accord(), [(1_000_000_000, [_sign_frame(0x7D)])]).speedLimit == 0.0
  assert _publish(_accord(), []).speedLimit == 0.0


def test_card_other_brand_publishes_zero():
  ci = ToyotaInterface(ToyotaInterface.get_non_essential_params(TOYOTA.TOYOTA_RAV4))
  assert _publish(ci, [(1_000_000_000, [_sign_frame(0xCB)])]).speedLimit == 0.0
