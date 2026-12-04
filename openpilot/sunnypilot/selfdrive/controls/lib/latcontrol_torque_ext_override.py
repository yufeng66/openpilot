"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.
"""

import numpy as np

from openpilot.common.params import Params


class LatControlTorqueExtOverride:
  def __init__(self, CP):
    self.CP = CP
    self.params = Params()
    self.enforce_torque_control_toggle = self.params.get_bool("EnforceTorqueControl")  # only during init
    self.torque_override_enabled = self.params.get_bool("TorqueParamsOverrideEnabled")
    self.frame = -1

    # Speed-dep state (set by LatControlTorqueExt subclass)
    self._speed_dep_active = False
    self._speed_dep_speed_bp = []
    self._speed_dep_lat_accel_factor_bp = []
    self._speed_dep_friction_bp = []
    self._speed_dep_car_cfg = None
    self._last_vego = 0.0

  def update_limits(self):
    # No-op hook for standalone use (tests). In the production mixin
    # (LatControlTorqueExt) the MRO resolves update_limits() to the NNLC/jerk-aware
    # implementations, which set the torque-space bounds of the extension's own
    # PID when those toggles are armed.
    pass

  def update_override_torque_params(self, torque_params) -> bool:
    # Speed-dep latAccelFactor and friction: interpolate by current speed each frame.
    # Must run here (before get_friction and torque_from_lateral_accel use
    # torque_params) because extension.update() runs after those calls.
    if self._speed_dep_active and self._speed_dep_speed_bp:
      torque_params.latAccelFactor = float(np.interp(self._last_vego, self._speed_dep_speed_bp, self._speed_dep_lat_accel_factor_bp))
      # floored at zero: a negative friction would flip the friction feedforward
      torque_params.friction = max(float(np.interp(self._last_vego, self._speed_dep_speed_bp, self._speed_dep_friction_bp)), 0.0)
      # Re-derive the base PID limits here and report no change, instead of
      # returning True. lac_torque.update_limits() applies the lat-accel-space
      # bounds for the new params, which is what the caller's True branch would
      # have done. self.update_limits() then sets the torque-space bounds of the
      # extension's own PID when jerk/NNLC is armed (no-op otherwise).
      # History: until upstream sunnypilot #2125 the jerk/NNLC controllers used
      # the base PID and controlsd pinned it to torque-space bounds. The
      # caller's update_limits() ran after that pin and re-anchored integrator
      # anti-windup a factor latAccelFactor above steer_max (measured:
      # integrator winds to ~2x steer_max, commanded torque ~2.5x). Since #2125
      # those controllers keep their own PID with fixed torque-space limits.
      self.lac_torque.update_limits()
      self.update_limits()

    if not self.enforce_torque_control_toggle:
      return False

    self.frame += 1
    if self.frame % 300 == 0:
      self.torque_override_enabled = self.params.get_bool("TorqueParamsOverrideEnabled")

      if not self.torque_override_enabled:
        return False

      torque_params.latAccelFactor = float(self.params.get("TorqueParamsOverrideLatAccelFactor", return_default=True))
      torque_params.friction = float(self.params.get("TorqueParamsOverrideFriction", return_default=True))
      return True

    return False
