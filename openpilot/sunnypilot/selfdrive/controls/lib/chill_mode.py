"""
Chill Mode (fork param ChillMode, off by default): the planner follows the car ahead and holds the set speed, without the driving model's own
speed plan, as before upstream commit 0d57eadd74 "Remove obsolete Chill mode code (#39097)".

This module holds the acceleration limits that the cruise law had in that mode, with the removed code's numbers: a table by speed, a limit in
turns, and the model's throttle gate. They only lower the upper limit of the cruise law. They never weaken braking.
"""
import math

import numpy as np

from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX
from opendbc.sunnypilot.car.hyundai.stock_acc import MODE_OFF, PARAM_KEY, stock_like_acc_mode
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.swaglog import cloudlog

A_CRUISE_MAX_VALS = [1.6, 1.2, 0.8, 0.6]
A_CRUISE_MAX_BP = [0., 10.0, 25., 40.]
ALLOW_THROTTLE_THRESHOLD = 0.4
MIN_ALLOW_THROTTLE_SPEED = 2.5

# Lookup table for turns
A_TOTAL_MAX_V = [1.7, 3.2]
A_TOTAL_MAX_BP = [20., 40.]


def chill_mode_param() -> bool:
  """Chill Mode is on and the cruise controller selector reads "sunnypilot" (the panels lock the toggle by the same rule). A stored Stock Copy or
  Stock+Model keeps it off, also when that controller could not start and the car fell back to sunnypilot's own cruise"""
  try:
    params = Params()
    if not params.get_bool("ChillMode"):
      return False
    selector = params.get(PARAM_KEY, return_default=True)
    if selector is None:
      raise ValueError(f"{PARAM_KEY} has no value")
    if stock_like_acc_mode(selector) != MODE_OFF:
      cloudlog.warning("chill mode is set but ignored: the cruise controller selector is at %s", selector)
      return False
    return True
  except Exception:  # the car must drive: a param that cannot be read means off
    cloudlog.exception("chill mode: params unreadable, off")
    return False


def get_coast_accel(pitch: float) -> float:
  return float(np.sin(pitch) * -5.65 - 0.3)


def get_allow_throttle(sm) -> bool:
  """False while the model expects that a driver would not press the gas now. A model without this output: always True"""
  throttle_probs = sm['modelV2'].meta.disengagePredictions.gasPressProbs
  throttle_prob = throttle_probs[1] if len(throttle_probs) > 1 else 1.0
  return bool(throttle_prob > ALLOW_THROTTLE_THRESHOLD or sm['carState'].vEgo <= MIN_ALLOW_THROTTLE_SPEED)


def get_max_accel(sm, CP, allow_throttle: bool) -> float:
  """The upper limit of the cruise law. It is below 0 when the throttle gate is closed and the car would slow down by itself (coast)"""
  v_ego = sm['carState'].vEgo
  max_accel = np.interp(v_ego, A_CRUISE_MAX_BP, A_CRUISE_MAX_VALS)

  angle_steers = sm['carState'].steeringAngleDeg - sm['vehicleParameters'].angleOffsetDeg
  a_total_max = np.interp(v_ego, A_TOTAL_MAX_BP, A_TOTAL_MAX_V)
  a_y = v_ego ** 2 * angle_steers * CV.DEG_TO_RAD / (CP.steerRatio * CP.wheelbase)
  max_accel = min(max_accel, math.sqrt(max(a_total_max ** 2 - a_y ** 2, 0.)))

  if not allow_throttle:
    orientation = sm['carControl'].orientationNED
    accel_coast = max(get_coast_accel(orientation[1]), ACCEL_MIN) if len(orientation) == 3 else ACCEL_MAX
    coast_limit = np.interp(v_ego, [MIN_ALLOW_THROTTLE_SPEED, MIN_ALLOW_THROTTLE_SPEED * 2], [max_accel, accel_coast])
    max_accel = min(max_accel, coast_limit)

  return float(max_accel)
