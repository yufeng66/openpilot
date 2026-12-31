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

from openpilot.sunnypilot.selfdrive.controls.lib.chill_mode import chill_mode_param, get_allow_throttle, get_max_accel
from openpilot.sunnypilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlannerSP
from openpilot.sunnypilot.selfdrive.controls.lib.nnlc.helpers import MOCK_MODEL_PATH
from openpilot.sunnypilot.selfdrive.controls.lib.speed_dep_helpers import build_speed_dep_bp
from openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_curve_speed import StockAccCurveSpeed
from openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_glide import SHORT_MAX, StockAccGlide
from openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_model_gate import PLAN_DROP_CURVE_FROM_S, StockAccModelGate, pred_lat_accel
from openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_stop_target import StockAccStopTarget
from openpilot.sunnypilot.selfdrive.controls.lib.stock_acc_urgency import StockAccUrgency, StockAccUrgentRelease, lower_request
from opendbc.sunnypilot.car.interfaces import get_speed_dep_config
from opendbc.sunnypilot.car.hyundai.stock_acc import TUNE_PARAM_KEY, stock_like_acc_enabled, stock_like_acc_model
from opendbc.sunnypilot.car.hyundai.stock_acc.params import PlannerSwitches, planner_switches_from_tune

J_CRUISE_VALS = [1.6, 1.2, 0.8, 0.6]
J_CRUISE_BP = [0., 10.0, 25., 40.]
A_CRUISE_MIN = -0.5
A_FORCE_DECEL_MIN = -1.2  # unresponsive driver, soft disable
CONTROL_N_T_IDX = ModelConstants.T_IDXS[:CONTROL_N]


def get_cruise_accel(v_cruise, v_ego, a_cruise_prev, a_target_prev, dt, a_min=A_CRUISE_MIN, a_max=ACCEL_MAX):
  target_accel = np.clip(v_cruise - v_ego, a_min, a_max)  # (a_max wins when it is below a_min)
  j_cruise = np.interp(v_ego, J_CRUISE_BP, J_CRUISE_VALS)
  target_accel = float(np.clip(target_accel, min(a_cruise_prev, a_target_prev) - j_cruise * dt, a_cruise_prev + j_cruise * dt))

  return target_accel


class LongitudinalPlanner(LongitudinalPlannerSP):
  def __init__(self, CP, CP_SP, init_v=0.0, init_a=0.0, dt=DT_MDL):
    self.CP = CP
    # stock-like cruise (Hyundai, fork-only; the param HyundaiStockLikeAcc): Stock Copy or Stock+Model, see opendbc's stock_acc. Under Stock Copy the
    # car controller does not follow this plan; the plan still runs for the collision warning and the forced deceleration, so its state follows the car
    self.stock_like_acc = stock_like_acc_enabled(CP, CP_SP)
    # Stock+Model (HyundaiStockLikeAcc = 3): the car controller takes the lower of its own (tuned law's) request and this plan's output.
    # The output is the cruise law toward the set speed, plus the driving model's own request (no accel boost) only while the model gate
    # is open, i.e. while the model plans a slowdown (stop, red light, curve, slow traffic). The mpc still runs
    self.stock_like_acc_model = stock_like_acc_model(CP, CP_SP)
    # the parts of Stock+Model, each with its own switch in the live tune HyundaiStockAccTune (read once, at start); None = switched off, or another mode
    self.model_gate: StockAccModelGate | None = None
    self.urgent_rule: StockAccUrgency | None = None
    self.urgent_release: StockAccUrgentRelease | None = None
    self.stop_rule: StockAccStopTarget | None = None
    self.curve_rule: StockAccCurveSpeed | None = None
    self.glide: StockAccGlide | None = None
    if self.stock_like_acc_model:
      switches = self._tune_switches()
      self.model_gate = StockAccModelGate(dt, curve_drop=switches.curve_drop, copy_go=switches.copy_go, plan_drop=switches.plan_drop,
                                          plan_drop_curve=switches.plan_drop_curve)
      if switches.copy_go:
        cloudlog.warning("stock-like cruise: copy_go on")
      if switches.plan_drop:
        cloudlog.warning("stock-like cruise: plan_drop on, plan_drop_curve %s", switches.plan_drop_curve)
      if switches.urgent:
        self.urgent_rule = StockAccUrgency()
        if switches.urgent_release:  # the hold and the slow rise after urgent braking
          self.urgent_release = StockAccUrgentRelease(dt)
      if switches.stop_target or switches.early_brake:  # one module for the stop-point target and the gentle early braking
        self.stop_rule = StockAccStopTarget(dt, stop_target=switches.stop_target, early_brake=switches.early_brake, steady_stop=switches.steady_stop,
                                            unit_profile=switches.unit_profile, unit_early=switches.unit_early)
        if switches.unit_profile or switches.unit_early:  # (off by default: one line that says what the tune switched on)
          cloudlog.warning("stock-like cruise: unit_profile %s, unit_early %s%s", switches.unit_profile, switches.unit_early,
                           "" if switches.unit_profile else " (no effect without unit_profile)")
      if switches.curve_speed:  # the curve speed rule, a last resort
        self.curve_rule = StockAccCurveSpeed(dt, steer=self._curve_speed_steer(CP_SP))
      if switches.glide:  # the glide before a planned slowdown
        self.glide = StockAccGlide(dt)
    self.release_removed = 0.0  # m/s^2: what the hold and the glide took off the last request (the planner's state goes on without them)
    # Chill Mode (fork param ChillMode, read once, at start): no candidate from the driving model, only the lead optimizer and the cruise law with
    # the acceleration limits it had in that mode. Only while the cruise controller selector reads "sunnypilot" (chill_mode_param)
    self.chill = bool(CP.openpilotLongitudinalControl and chill_mode_param() and not self.stock_like_acc)
    self.allow_throttle = True
    if self.chill:
      cloudlog.warning("chill mode on: the plan follows the car ahead and the set speed only")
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
  def _tune_switches() -> PlannerSwitches:
    try:
      return planner_switches_from_tune(Params().get(TUNE_PARAM_KEY))
    except Exception:  # the car must drive: a param that cannot be read gives the defaults
      cloudlog.exception("stock-like cruise: live tune unreadable, defaults")
      return PlannerSwitches()

  @staticmethod
  def _curve_speed_steer(CP_SP) -> bool:
    """whether the curve speed rule reads the learned steering table. With neural network lateral control the steering controller does not use the
    table: then the rule does not either, and keeps its one fixed limit"""
    try:
      return not (Params().get_bool("NeuralNetworkLateralControl") and CP_SP.neuralNetworkLateralControl.model.path not in (MOCK_MODEL_PATH, ''))
    except Exception:  # not readable: the rule stays on with its one fixed limit (it must not go off for this)
      cloudlog.exception("stock-like cruise: curve speed, neural network lateral control unreadable, fixed limit")
      return False

  def _watch_car_go(self, sm) -> None:
    """copy_go: shows the model gate the request that the car controller sent (carOutput), so that it sees when the copy of the car's cruise starts the car"""
    fresh = sm.alive['carOutput'] and sm.valid['carOutput']
    lead = sm['radarState'].leadOne
    self.model_gate.watch_car(sm['controlsState'].longControlState == LongCtrlState.stopping, sm['carOutput'].actuatorsOutput.accel if fresh else math.nan,
                              bool(sm['carControl'].cruiseControl.override or sm['carState'].gasPressed), lead.present, lead.dRel)

  def _watch_sent(self, sm) -> None:
    """plan_drop: shows the model gate the request that the car controller sent last (carOutput): its hand-over to the model's request starts there"""
    fresh = sm.alive['carOutput'] and sm.valid['carOutput']
    self.model_gate.watch_sent(sm['carOutput'].actuatorsOutput.accel if fresh else math.nan)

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

    a_cruise_max = ACCEL_MAX
    if self.chill:
      self.allow_throttle = get_allow_throttle(sm)
      a_cruise_max = get_max_accel(sm, self.CP, self.allow_throttle)
    self.a_cruise = get_cruise_accel(v_cruise, self.v_desired_filter.x, self.a_cruise, prev_output_a_target, self.dt, a_cruise_min, a_cruise_max)
    cruise_should_stop = should_stop(v_ego, self.a_cruise)

    pred_lat = math.nan
    if self.model_gate is not None:
      # Stock+Model: no accel boost on the model's request (the curve offset stays, but not with plan_drop). The gate's curve drop trigger reads the lateral
      # acceleration that the model's path predicts (CurveSpeed's formula, its own copy: it works also when Smart Cruise Control Vision
      # replaces CurveSpeed and the curve offset is always 0)
      pred_lat = pred_lat_accel(sm['modelV2'], sm['vehicleParameters'].roll)
      pred_ahead = math.nan
      if self.model_gate.plan_drop_curve:  # only what is still some seconds ahead: the car may accelerate while it finishes the bend
        pred_ahead = pred_lat_accel(sm['modelV2'], sm['vehicleParameters'].roll, PLAN_DROP_CURVE_FROM_S)
      if self.model_gate.copy_go:
        self._watch_car_go(sm)
      if self.model_gate.plan_drop:  # the model's own request, without the curve offset (plan_drop_curve: the gate has its own)
        self._watch_sent(sm)
        output_a_target_e2e = sm['modelV2'].action.desiredAcceleration
      model_gate_on = not reset_state and self.model_gate.update(v_ego, sm['modelV2'].velocity.x, output_should_stop_e2e, curve_offset,
                                                                  output_a_target_e2e, sm['carState'].aEgo, pred_lat, pred_ahead)
      # gentle onset: when the gate opens the model's request starts at this planner's own request and falls to the model's at a limited
      # rate that grows with depth, as a transition only (none for the stop triggers). The cruise law's output is the planner's request while closed
      output_a_target_e2e = self.model_gate.onset(output_a_target_e2e, self.a_cruise)
    else:
      output_a_target_e2e = self.accel_boost.update(sm, output_a_target_e2e, curve_offset)

    candidate_mpc = (output_a_target_mpc, self.mpc.source, output_should_stop_mpc)
    candidate_cruise = (self.a_cruise, LongitudinalPlanSource.cruise, cruise_should_stop)
    candidate_e2e = (output_a_target_e2e, LongitudinalPlanSource.e2e, output_should_stop_e2e)
    candidates = [candidate_mpc, candidate_cruise, candidate_e2e]
    if self.chill:  # the driving model's request and its stop do not count
      candidates = [candidate_mpc, candidate_cruise]
    if self.stock_like_acc_model:
      # Stock+Model: the cruise law toward the set speed (v_cruise is 0 under a forced slow-down, so it brakes then); the model's candidate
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
      # Stock+Model, the stop-point target and the gentle early braking: only lowers the request (the minimum with the candidates above); the
      # urgent rule below works on the new minimum. At the end of a stop it reports a stop, so LongControl holds the car (the car controller's
      # network stop hold). The model's own shouldStop counts only while the gate is open (as for the stop candidates above)
      lead = sm['radarState'].leadOne
      st = self.stop_rule.update(v_ego, sm['modelV2'].position.x, sm['modelV2'].velocity.x, lead.present, lead.dRel, output_a_target,
                                 bool(output_should_stop_e2e and model_gate_on), bool(sm['carControl'].cruiseControl.override or sm['carState'].gasPressed),
                                 # how much slower the car is because of the glide (of the last frame) and of the gate's trigger 'plan drop'
                                 min((self.glide.short if self.glide is not None else 0.0) + self.model_gate.short, SHORT_MAX))
      if st.a_req < output_a_target:
        output_a_target = st.a_req
      if st.should_stop:
        stop_candidates_extra.append((st.a_req, LongitudinalPlanSource.e2e, True))
      self.stop_target_dist, self.stop_target_accel, self.stop_target_state = st.remaining, (st.a_req if st.a_req < math.inf else 0.0), float(st.state)
    held = math.inf
    if self.urgent_rule is not None and not reset_state:
      # Stock+Model, urgent braking: the request (the lowest candidate, after the gate's onset) is lowered toward the model's hardest planned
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
      # Stock+Model, the curve speed rule: last, as min(the request above, the rule's request), so it only lowers the final request of this frame;
      # mpc.source and the stop flags stay as they are. The driver's accelerator resets it (as for the stop rule)
      if sm['carControl'].cruiseControl.override or sm['carState'].gasPressed:
        self.curve_rule.reset()
      else:
        output_a_target = self.curve_rule.update(sm['modelV2'], sm['vehicleParameters'].roll, v_ego, sm['carState'].aEgo, float(output_a_target),
                                                 pred_lat)
    self.output_should_stop = any(should_stop for _, _, should_stop in (stop_candidates + stop_candidates_extra if self.stock_like_acc_model else candidates))
    glide = math.inf
    if self.glide is not None and not reset_state:
      # Stock+Model, the glide before a planned slowdown: the last minimum, kept aside like the hold (no rule above sees its request)
      lead = sm['radarState'].leadOne
      a_base = float(np.clip(min(output_a_target, held), ACCEL_MIN, ACCEL_MAX))
      # (the gate's state without the trigger 'plan drop': an opening by it is no start, and it does not use up the glide of a later deep plan)
      glide = self.glide.update(v_ego, model_gate_on and self.model_gate.base_on, self.model_gate.trigger, sm['modelV2'].velocity.x,
                                lead.present, lead.dRel, a_base, bool(sm['carControl'].cruiseControl.override or sm['carState'].gasPressed))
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
    if self.chill:
      longitudinalPlan.allowThrottle = self.allow_throttle

    pm.send('longitudinalPlan', plan_send)

    self.publish_longitudinal_plan_sp(sm, pm)
