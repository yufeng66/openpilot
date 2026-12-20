"""
controlsd_ext copies the planner's urgency (LongitudinalPlanSP.urgency, controller 4's urgent braking) into CarControlSP.urgency, and sends 0 while
the planner is not alive or its message is older than 0.15 s (never a stale value).
Logs from before the field existed read 0 (capnp's default for a field the writer did not have).
"""
import unittest

from openpilot.cereal import messaging
from openpilot.sunnypilot.selfdrive.controls.controlsd_ext import ControlsExt


class FakeSM(dict):
  def __init__(self, urgency, alive, age=0):
    super().__init__()
    self['radarState'] = messaging.new_message('radarState').radarState
    self['selfdriveStateSP'] = messaging.new_message('selfdriveStateSP').selfdriveStateSP
    lp = messaging.new_message('longitudinalPlanSP').longitudinalPlanSP
    lp.urgency = urgency
    self['longitudinalPlanSP'] = lp
    self.frame = 1000
    self.recv_frame = {'radarState': 1, 'longitudinalPlanSP': 1000 - age}
    self.alive = {'longitudinalPlanSP': alive}


def state_control_ext(sm):
  ext = object.__new__(ControlsExt)
  ext._lead_frame = -1
  ext._leads = ({}, {})
  return ext.state_control_ext(sm)


class TestUrgencyCopy(unittest.TestCase):
  def test_copied_while_the_planner_is_alive(self):
    for u in (0.0, 0.25, 1.0):
      self.assertAlmostEqual(state_control_ext(FakeSM(u, True)).urgency, u, places=6)

  def test_zero_while_the_planner_is_not_alive(self):
    self.assertEqual(state_control_ext(FakeSM(0.9, False)).urgency, 0.0)

  def test_zero_when_the_message_is_old(self):
    self.assertAlmostEqual(state_control_ext(FakeSM(0.9, True, age=15)).urgency, 0.9, places=6)  # three planner periods: still used
    self.assertEqual(state_control_ext(FakeSM(0.9, True, age=16)).urgency, 0.0)
    self.assertEqual(state_control_ext(FakeSM(0.9, True, age=100)).urgency, 0.0)

  def test_the_message_default_is_zero(self):
    self.assertEqual(messaging.new_message('carControlSP').carControlSP.urgency, 0.0)
    self.assertEqual(messaging.new_message('longitudinalPlanSP').longitudinalPlanSP.urgency, 0.0)

  def test_it_survives_the_wire(self):
    msg = messaging.new_message('carControlSP')
    msg.carControlSP = state_control_ext(FakeSM(0.5, True))
    back = messaging.log_from_bytes(msg.to_bytes())
    self.assertAlmostEqual(back.carControlSP.urgency, 0.5, places=6)


if __name__ == "__main__":
  unittest.main()
