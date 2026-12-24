"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR
from opendbc.safety import ALTERNATIVE_EXPERIENCE
from openpilot.common.parameterized import parameterized
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.selfdrived.events import Events
from openpilot.sunnypilot.mads.helpers import set_alternative_experience
from openpilot.sunnypilot.mads.mads import ModularAssistiveDrivingSystem
from openpilot.sunnypilot.selfdrive.selfdrived.events import EventsSP

ButtonType = structs.CarState.ButtonEvent.Type

ANGLE_LOOP_FW = b"39990-TVA,A16C\x00\x00"
STOCK_FW = b"39990-TVA-A160\x00\x00"


def accord(fw):
  car_fw = [structs.CarParams.CarFw(ecu="eps", address=0x18DA30F1, fwVersion=fw, brand="honda")]
  CP = CarInterface.get_params(CAR.HONDA_ACCORD, gen_empty_fingerprint(), car_fw, False, False, False)
  return CP, CarInterface.get_params_sp(CP, CAR.HONDA_ACCORD, gen_empty_fingerprint(), car_fw, False, False, False)


def car_state(main, lkas=False):
  CS = structs.CarState(vEgo=20.0)
  CS.cruiseState.available = main
  if lkas:
    CS.buttonEvents = [structs.CarState.ButtonEvent(type=ButtonType.lkas, pressed=True)]
  return CS


class TestMadsHondaAngleLoop(OpenpilotTestCase):
  @parameterized.expand([(STOCK_FW, True, True), (STOCK_FW, False, False), (ANGLE_LOOP_FW, True, False), (ANGLE_LOOP_FW, False, False)],
                        names=["fw", "toggle", "expected"])
  def test_panda_and_state_machine_agree(self, mocker, fw, toggle, expected):
    CP, CP_SP = accord(fw)
    params = Params()
    params.put_bool("Mads", toggle, block=True)
    params.put_bool("MadsMainCruiseAllowed", True, block=True)

    set_alternative_experience(CP, CP_SP, params)
    assert bool(CP.alternativeExperience & ALTERNATIVE_EXPERIENCE.ENABLE_MADS) == expected
    if not expected:
      assert CP.alternativeExperience == 0

    # main button on, then the LKAS button, with cruise off
    sd = mocker.MagicMock()
    sd.CP, sd.CP_SP, sd.params = CP, CP_SP, params
    sd.events, sd.events_sp = Events(), EventsSP()
    sd.enabled, sd.initialized = False, True
    sd.CS_prev = car_state(False)
    sd.sm = {'pandaStates': []}
    mads = ModularAssistiveDrivingSystem(sd)
    assert mads.enabled_toggle == expected  # published as mads.available
    active = []
    for CS in (car_state(True), car_state(True), car_state(True, lkas=not expected), car_state(True)):
      mads.update(CS)
      active.append(mads.enabled or mads.active)
      sd.CS_prev = CS
      sd.events.clear()
      sd.events_sp.clear()
    assert all(active) if expected else not any(active)
