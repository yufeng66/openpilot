#!/usr/bin/env python3
import math

import numpy as np

import openpilot.cereal.messaging as messaging
from opendbc.car.interfaces import ACCEL_MIN, ACCEL_MAX
from openpilot.common.constants import CV
from openpilot.common.params import Params
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.selfdrive.controls.lib.accel_boost import AccelBoost
from openpilot.selfdrive.controls.lib.curve_speed import CurveSpeed
from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LongitudinalMpc, LongitudinalPlanSource
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS as T_IDXS_MPC
from openpilot.selfdrive.controls.lib.drive_helpers import CONTROL_N, get_accel_from_plan, should_stop
from openpilot.selfdrive.car.cruise import V_CRUISE_MAX, V_CRUISE_UNSET
from openpilot.common.swaglog import cloudlog

from openpilot.sunnypilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlannerSP
from openpilot.sunnypilot.selfdrive.controls.lib.nnlc.helpers import MOCK_MODEL_PATH
from openpilot.sunnypilot.selfdrive.controls.lib.speed_dep_helpers import build_speed_dep_bp
from openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_curve_speed import StockAccCurveSpeed
from openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_glide import StockAccGlide
from openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_model_gate import StockAccModelGate, pred_lat_accel
from openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_stop_target import StockAccStopTarget
from openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_urgency import StockAccUrgency, StockAccUrgentRelease, lower_request
from opendbc.sunnypilot.car.interfaces import get_speed_dep_config
from opendbc.sunnypilot.car.hyundai.stock_acc import TUNE_PARAM_KEY, stock_like_acc_enabled, stock_like_acc_model
from opendbc.sunnypilot.car.hyundai.stock_acc.params import CURVE_DROP_FRAC, CURVE_DROP_LAT, GLIDE_A, curve_drop_from_tune, curve_speed_from_tune, \
                                                         glide_from_tune, planner_switches_from_tune, urgent_from_tune, urgent_release_from_tune

J_CRUISE_VALS = [1.6, 1.2, 0.8, 0.6]
J_CRUISE_BP = [0., 10.0, 25., 40.]
A_CRUISE_MIN = -0.5
A_FORCE_DECEL_MIN = -1.2  # unresponsive driver, soft disable
CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]


def get_cruise_accel(v_cruise, v_ego, a_cruise_prev, a_target_prev, dt, a_min=A_CRUISE_MIN):
  target_accel = np.clip(v_cruise - v_ego, a_min, ACCEL_MAX)
  j_cruise = np.interp(v_ego, J_CRUISE_BP, J_CRUISE_VALS)
  target_accel = float(np.clip(target_accel, min(a_cruise_prev, a_target_prev) - j_cruise * dt, a_cruise_prev + j_cruise * dt))

  return target_accel


class LongitudinalPlanner(LongitudinalPlannerSP):
  def __init__(self, CP, CP_SP, init_v=0.0, init_a=0.0, dt=DT_MDL):
    self.CP = CP
    # stock-like cruise (Hyundai, fork-only): the car follows the mode in the car controller, not this plan; the plan
    # still runs for the collision warning and the forced deceleration, so its state follows the real car
    self.stock_like_acc = stock_like_acc_enabled(CP, CP_SP)
    # controller 4 (HyundaiStockLikeAcc = 3): the car controller takes the lower of its own (tuned law's) request and this plan's output.
    # The output is the cruise law toward the set speed, plus the driving model's own request (no accel boost) only while the model gate
    # is open, i.e. while the model plans a slowdown (stop, red light, curve, slow traffic). The mpc still runs
    self.stock_like_acc_model = stock_like_acc_model(CP, CP_SP)
    # the gate's 'curve drop' trigger: on unless the live tune says {"curve_drop": false}; its two thresholds from the same tune (read once, at start).
    # Test mode {"curve_lat_only": true}: the trigger needs only the predicted lateral acceleration (the gate opens for every curve above curve_drop_lat)
    self.model_gate = StockAccModelGate(dt, *self._curve_drop()) if self.stock_like_acc_model else None
    # controller 4's urgent braking (stock_acc_urgency.py): on unless the live tune HyundaiStockAccTune says {"urgent": false} (read once, at start)
    self.urgent_rule = StockAccUrgency() if self.stock_like_acc_model and self._urgent_on() else None
    # the hold and the slow rise after it (StockAccUrgentRelease): on with the rule unless the live tune says {"urgent_release": false}
    self.urgent_release = StockAccUrgentRelease(dt) if self.urgent_rule is not None and self._urgent_release_on() else None
    self.release_removed = 0.0  # m/s^2: what the hold and the glide (below) took off the last request (the planner's state goes on without them)
    # controller 4's stop-point target and gentle early braking (stock_acc_stop_target.py): on unless the live tune says {"stop_target": false} /
    # {"early_brake": false} (read once, at start); one module for both, none when both are off
    stop_target, early_brake = self._stop_switches() if self.stock_like_acc_model else (False, False)
    self.stop_rule = StockAccStopTarget(dt, stop_target=stop_target, early_brake=early_brake) if stop_target or early_brake else None
    # controller 4's curve speed rule (stock_acc_curve_speed.py, a last resort): off unless the live tune says {"curve_speed": true} (read once, at
    # start); none when off, so the planner is what it was
    curve_speed = self._curve_speed(CP_SP) if self.stock_like_acc_model else None
    self.curve_rule = StockAccCurveSpeed(*curve_speed[:3], dt, *curve_speed[3:]) if curve_speed is not None else None
    # controller 4's glide before a planned slowdown (stock_acc_glide.py): on unless the live tune says {"glide": false} (read once, at start)
    glide_on, glide_level = self._glide_tune() if self.stock_like_acc_model else (False, GLIDE_A)
    self.glide = StockAccGlide(glide_level, dt) if glide_on else None
    self.mpc = LongitudinalMpc(dt=dt)
    LongitudinalPlannerSP.__init__(self, self.CP, CP_SP, self.mpc)
    self.fcw = False
    self.dt = dt
    self.accel_boost = AccelBoost()
    self.curve_speed = CurveSpeed(dt)

    self.v_desired_filter = FirstOrderFilter(init_v, 2.0, self.dt)
    self.a_cruise = init_a
    self.output_a_target = init_a
    self.output_should_stop = False

    self.v_desired_trajectory = np.zeros(CONTROL_N)
    self.a_desired_trajectory = np.zeros(CONTROL_N)
    self.j_desired_trajectory = np.zeros(CONTROL_N)

  @staticmethod
  def _urgent_on() -> bool:
    try:
      return urgent_from_tune(Params().get(TUNE_PARAM_KEY))
    except Exception:  # the car must drive: a param that cannot be read is the default (on)
      cloudlog.exception("stock-like cruise: urgent braking switch unreadable, default on")
      return True

  @staticmethod
  def _urgent_release_on() -> bool:
    try:
      return urgent_release_from_tune(Params().get(TUNE_PARAM_KEY))
    except Exception:  # the car must drive: a param that cannot be read is the default (on)
      cloudlog.exception("stock-like cruise: urgent release switch unreadable, default on")
      return True

  @staticmethod
  def _glide_tune() -> tuple[bool, float]:
    try:
      return glide_from_tune(Params().get(TUNE_PARAM_KEY))
    except Exception:  # the car must drive: a param that cannot be read is the default (on)
      cloudlog.exception("stock-like cruise: glide tune unreadable, default on")
      return True, GLIDE_A

  @staticmethod
  def _stop_switches() -> tuple[bool, bool]:
    try:
      return planner_switches_from_tune(Params().get(TUNE_PARAM_KEY))
    except Exception:  # the car must drive: a param that cannot be read is the default (both on)
      cloudlog.exception("stock-like cruise: stop target switches unreadable, default on")
      return True, True

  @staticmethod
  def _curve_drop() -> tuple[bool, float, float, bool]:
    try:
      on, frac, lat, lat_only, problems = curve_drop_from_tune(Params().get(TUNE_PARAM_KEY))
    except Exception:  # the car must drive: a param that cannot be read is the default (on, default thresholds, no test mode)
      cloudlog.exception("stock-like cruise: model gate curve drop tune unreadable, default on")
      return True, CURVE_DROP_FRAC, CURVE_DROP_LAT, False
    if problems:
      cloudlog.error({"event": "stock-like cruise model gate tune", "problems": problems})
    return on, frac, lat, lat_only

  @staticmethod
  def _curve_speed(CP_SP) -> tuple[float, float, float, float, float, bool] | None:
    """(lat, cap, jerk, share, tol, steer) of the curve speed rule, None when it is off"""
    try:
      on, lat, cap, jerk, share, tol, steer, problems = curve_speed_from_tune(Params().get(TUNE_PARAM_KEY))
    except Exception:  # a param that cannot be read: off (the rule is a test feature that only adds braking)
      cloudlog.exception("stock-like cruise: curve speed tune unreadable, off")
      return None
    try:
      # with neural network lateral control the steering controller does not use the speed table: then the rule does not either
      if Params().get_bool("NeuralNetworkLateralControl") and CP_SP.neuralNetworkLateralControl.model.path not in (MOCK_MODEL_PATH, ''):
        steer = False
    except Exception:  # not readable: the rule stays on with its one fixed limit (it must not go off for this)
      cloudlog.exception("stock-like cruise: curve speed, neural network lateral control unreadable, fixed limit")
      steer = False
    if problems:
      cloudlog.error({"event": "stock-like cruise curve speed tune", "problems": problems})
    return (lat, cap, jerk, share, tol, steer) if on else None

  def _update_steer_table(self, sm) -> None:
    """hands the learned lateral acceleration factor by speed to the curve speed rule, built as the steering controller builds its table
    (latcontrol_torque_ext.update_speed_dep_torque, under the conditions of controlsd_ext.run_ext)"""
    if not sm.updated['lateralTorqueParameters'] or not sm.valid['lateralTorqueParameters']:
      return  # (the controller also keeps its last table when a message is not valid)
    speeds, factors = [], []
    try:
      tp = sm['lateralTorqueParameters']
      centers, lafs, frictions, valid = (list(x) for x in (tp.speedBinCenters, tp.speedBinLatAccelFactors, tp.speedBinFrictions, tp.speedBinValid))
      # (no learned node: the controller steers by the global factor at every speed; the rule then keeps its one fixed limit, without allowance)
      if tp.useParams and any(valid) and len(centers) == len(lafs) == len(frictions) == len(valid):
        cfg = get_speed_dep_config().get(self.CP.carFingerprint, {})
        speeds, factors, _ = build_speed_dep_bp(centers, lafs, frictions, valid, cfg.get('laf_bp'), cfg.get('friction_bp'),
                                                tp.latAccelFactorFiltered, tp.frictionCoefficientFiltered)
    except Exception:  # the car must drive: no table, the rule uses its one fixed limit (and logs the change)
      speeds, factors = [], []
    self.curve_rule.set_steer_table(speeds, factors)

  def update(self, sm):
    LongitudinalPlannerSP.update(self, sm)

    v_ego = sm['carState'].vEgo
    personality = sm['selfdriveState'].personality
    v_cruise_kph = min(sm['carState'].vCruise, V_CRUISE_MAX)
    v_cruise = v_cruise_kph * CV.KPH_TO_MS
    a_cruise_min = A_CRUISE_MIN
    if sm['controlsState'].forceDecel:
      v_cruise = 0.0
      a_cruise_min = A_FORCE_DECEL_MIN

    long_control_off = sm['controlsState'].longControlState == LongCtrlState.off

    # Reset current state when not engaged, or user is controlling the speed
    reset_state = long_control_off if self.CP.openpilotLongitudinalControl else not sm['selfdriveState'].enabled
    # PCM cruise speed may be updated a few cycles later, check if initialized
    v_cruise_initialized = sm['carState'].vCruise != V_CRUISE_UNSET
    reset_state = reset_state or not v_cruise_initialized

    if reset_state:
      self.v_desired_filter.x = v_ego
      self.output_a_target = np.clip(sm['carState'].aEgo, ACCEL_MIN, ACCEL_MAX)
      self.a_cruise = self.output_a_target
      self.accel_boost.reset()
      self.curve_speed.reset()
      if self.model_gate is not None:
        self.model_gate.reset()
      if self.urgent_rule is not None:
        self.urgent_rule.reset()
      if self.urgent_release is not None:
        self.urgent_release.reset()
      self.release_removed = 0.0
      if self.stop_rule is not None:
        self.stop_rule.reset()
      if self.curve_rule is not None:
        self.curve_rule.reset()
      if self.glide is not None:
        self.glide.reset()

    # Prevent divergence, smooth in current v_ego
    self.v_desired_filter.x = max(0.0, self.v_desired_filter.update(v_ego))

    # No change cost when user is controlling the speed, or when standstill
    prev_accel_constraint = not (reset_state or sm['carState'].standstill)

    # Get new v_cruise and a_target from Smart Cruise Control and Speed Limit Assist
    # the last request without the hold after urgent braking and the glide: they only lower what is sent, no state or rule of the planner may see them
    prev_output_a_target = self.output_a_target + self.release_removed  # the cruise law's lower bound, before update_targets reseeds it
    v_cruise, self.output_a_target = LongitudinalPlannerSP.update_targets(self, sm, self.v_desired_filter.x, prev_output_a_target, v_cruise)

    self.mpc.set_weights(prev_accel_constraint, personality=personality)
    if self.CP.openpilotLongitudinalControl and not self.stock_like_acc:
      self.mpc.set_cur_state(self.v_desired_filter.x, self.output_a_target)
      self.mpc.update(sm['modelV2'], sm['radarState'], personality=personality)
    else:
      self.mpc.set_cur_state(v_ego, sm['carState'].aEgo)
      self.mpc.update(None, sm['radarState'], personality=personality)

    self.v_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.v_solution)
    self.a_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC, self.mpc.a_solution)
    self.j_desired_trajectory = np.interp(CONTROL_N_T_IDX, T_IDXS_MPC[:-1], self.mpc.j_solution)

    # TODO counter is only needed because radar is glitchy, remove once radar is gone
    self.fcw = self.mpc.crash_cnt > 2 and not sm['carState'].standstill
    if self.fcw:
      cloudlog.info("FCW triggered")

    # Save starting point for next iteration
    a_prev = self.output_a_target

    action_t =  self.CP.longitudinalActuatorDelay + DT_MDL
    output_a_target_mpc = get_accel_from_plan(self.v_desired_trajectory, self.a_desired_trajectory, CONTROL_N_T_IDX,
                                              action_t=action_t)
    output_should_stop_mpc = should_stop(v_ego, output_a_target_mpc)
    curve_offset = self.curve_speed.update(sm['modelV2'], sm['vehicleParameters'].roll)
    output_a_target_e2e = sm['modelV2'].action.desiredAcceleration + curve_offset
    output_should_stop_e2e = sm['modelV2'].action.shouldStop

    self.a_cruise = get_cruise_accel(v_cruise, self.v_desired_filter.x, self.a_cruise, prev_output_a_target, self.dt, a_cruise_min)
    cruise_should_stop = should_stop(v_ego, self.a_cruise)

    pred_lat = math.nan
    if self.model_gate is not None:
      # controller 4: no accel boost on the model's request (the curve offset stays). The gate's curve drop trigger reads the lateral
      # acceleration that the model's path predicts (CurveSpeed's formula, its own copy: it works also when Smart Cruise Control Vision
      # replaces CurveSpeed and the curve offset is always 0)
      pred_lat = pred_lat_accel(sm['modelV2'], sm['vehicleParameters'].roll)
      model_gate_on = not reset_state and self.model_gate.update(v_ego, sm['modelV2'].velocity.x, output_should_stop_e2e, curve_offset,
                                                                  output_a_target_e2e, sm['carState'].aEgo, pred_lat)
      # gentle onset: when the gate opens the model's request starts at this planner's own request and falls to the model's at a limited
      # rate that grows with depth, as a transition only (none for the stop triggers). The cruise law's output is the planner's request while closed
      output_a_target_e2e = self.model_gate.onset(output_a_target_e2e, self.a_cruise)
    else:
      output_a_target_e2e = self.accel_boost.update(sm, output_a_target_e2e, curve_offset)

    candidate_mpc = (output_a_target_mpc, self.mpc.source, output_should_stop_mpc)
    candidate_cruise = (self.a_cruise, LongitudinalPlanSource.cruise, cruise_should_stop)
    candidate_e2e = (output_a_target_e2e, LongitudinalPlanSource.e2e, output_should_stop_e2e)
    candidates = [candidate_mpc, candidate_cruise, candidate_e2e]
    if self.stock_like_acc_model:
      # controller 4: the cruise law toward the set speed (v_cruise is 0 under a forced slow-down, so it brakes then); the model's candidate
      # joins only while the gate is open. The model's shouldStop counts only then too; the cruise law's own stop only under a forced slow-down
      candidates = [candidate_cruise, candidate_e2e] if model_gate_on else [candidate_cruise]
      stop_candidates = [candidate_e2e] if model_gate_on else []
      if sm['controlsState'].forceDecel:
        stop_candidates.append(candidate_cruise)

    output_a_target, self.mpc.source, _ = min(candidates, key=lambda c: c[0])
    self.urgency = 0.0
    self.stop_target_dist, self.stop_target_accel, self.stop_target_state = 0.0, 0.0, 0.0
    stop_candidates_extra = []
    if self.stop_rule is not None and not reset_state:
      # controller 4, the stop-point target and the gentle early braking: only lowers the request (the minimum with the candidates above); the
      # urgent rule below works on the new minimum. At the end of a stop it reports a stop, so LongControl holds the car (the car controller's
      # network stop hold). The model's own shouldStop counts only while the gate is open (as for the stop candidates above)
      lead = sm['radarState'].leadOne
      st = self.stop_rule.update(v_ego, sm['modelV2'].position.x, sm['modelV2'].velocity.x, lead.present, lead.dRel, output_a_target,
                                 bool(output_should_stop_e2e and model_gate_on), bool(sm['carControl'].cruiseControl.override or sm['carState'].gasPressed),
                                 self.glide.short if self.glide is not None else 0.0)  # (of the last frame: how much slower the glide made the car)
      if st.a_req < output_a_target:
        output_a_target = st.a_req
      if st.should_stop:
        stop_candidates_extra.append((st.a_req, LongitudinalPlanSource.e2e, True))
      self.stop_target_dist, self.stop_target_accel, self.stop_target_state = st.remaining, (st.a_req if st.a_req < math.inf else 0.0), float(st.state)
    held = math.inf
    if self.urgent_rule is not None and not reset_state:
      # controller 4, urgent braking: the request (the lowest candidate, after the gate's onset) is lowered toward the model's hardest planned
      # braking of the next 2 s by the urgency u (0 = untouched); u also goes to the car controller, which lets the request fall faster
      lead = sm['radarState'].leadOne
      urgency, hard2 = self.urgent_rule.update(sm['modelV2'].acceleration.x, v_ego, lead.present, lead.dRel, lead.vRel, lead.vLead,
                                               lead.aLeadK)
      self.urgency = urgency
      output_a_target = lower_request(output_a_target, hard2, urgency)
      if self.urgent_release is not None:
        # the let-go after it: hold, then a slow rise (never above the request of the line before). Kept aside until the last line: the curve speed
        # rule below ends when the planner's own request is as low as its own, and the hold must not end it early
        held = self.urgent_release.update(output_a_target, urgency, v_ego, bool(sm['carControl'].cruiseControl.override or sm['carState'].gasPressed))
    if self.curve_rule is not None and self.curve_rule.steer:
      self._update_steer_table(sm)
    if self.curve_rule is not None and not reset_state:
      # controller 4, the curve speed rule: last, as min(the request above, the rule's request), so it only lowers the final request of this frame;
      # mpc.source and the stop flags stay as they are. The driver's accelerator resets it (as for the stop rule)
      if sm['carControl'].cruiseControl.override or sm['carState'].gasPressed:
        self.curve_rule.reset()
      else:
        output_a_target = self.curve_rule.update(sm['modelV2'], sm['vehicleParameters'].roll, v_ego, sm['carState'].aEgo, float(output_a_target),
                                                 pred_lat)
    self.output_should_stop = any(should_stop for _, _, should_stop in (stop_candidates + stop_candidates_extra if self.stock_like_acc_model else candidates))
    glide = math.inf
    if self.glide is not None and not reset_state:
      # controller 4, the glide before a planned slowdown: the last minimum, kept aside like the hold (no rule above sees its request)
      lead = sm['radarState'].leadOne
      a_base = float(np.clip(min(output_a_target, held), ACCEL_MIN, ACCEL_MAX))
      glide = self.glide.update(v_ego, model_gate_on, self.model_gate.trigger, sm['modelV2'].velocity.x, lead.present, lead.dRel, a_base,
                                bool(sm['carControl'].cruiseControl.override or sm['carState'].gasPressed))
    self.output_a_target = np.clip(min(output_a_target, held, glide), ACCEL_MIN, ACCEL_MAX)

    # the speed state follows the request without the hold and the glide (a_prev is without them too): with them in it, the cruise law would ask
    # for more later
    self.release_removed = float(np.clip(output_a_target, ACCEL_MIN, ACCEL_MAX) - self.output_a_target) if min(held, glide) < output_a_target else 0.0
    self.v_desired_filter.x = self.v_desired_filter.x + self.dt * (self.output_a_target + self.release_removed + a_prev) / 2.0

  def publish(self, sm, pm):
    plan_send = messaging.new_message('longitudinalPlan')

    plan_send.valid = sm.all_checks()

    longitudinalPlan = plan_send.longitudinalPlan
    longitudinalPlan.modelMonoTime = sm.logMonoTime['modelV2']
    longitudinalPlan.processingDelay = (plan_send.logMonoTime - sm.logMonoTime['modelV2']) / 1e9
    longitudinalPlan.solverExecutionTime = self.mpc.solve_time

    longitudinalPlan.speeds = self.v_desired_trajectory.tolist()
    longitudinalPlan.accels = self.a_desired_trajectory.tolist()
    longitudinalPlan.jerks = self.j_desired_trajectory.tolist()

    longitudinalPlan.hasLead = sm['radarState'].leadOne.present or sm['radarState'].leadTwo.present
    longitudinalPlan.longitudinalPlanSource = self.mpc.source
    longitudinalPlan.fcw = self.fcw

    longitudinalPlan.aTarget = float(self.output_a_target)
    longitudinalPlan.shouldStop = bool(self.output_should_stop)
    longitudinalPlan.allowBrake = True

    pm.send('longitudinalPlan', plan_send)

    self.publish_longitudinal_plan_sp(sm, pm)
