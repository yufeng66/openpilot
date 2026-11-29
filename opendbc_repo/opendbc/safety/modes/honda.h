#pragma once

#include "opendbc/safety/declarations.h"

// All common address checks except SCM_BUTTONS which isn't on one Nidec safety configuration
#define HONDA_COMMON_NO_SCM_FEEDBACK_RX_CHECKS(pt_bus)                                                                                      \
  {.msg = {{0x1A6, (pt_bus), 8, 25U, .max_counter = 3U, .ignore_quality_flag = true},                  /* SCM_BUTTONS */       \
           {0x296, (pt_bus), 4, 25U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }}},                                 \
  {.msg = {{0x158, (pt_bus), 8, 100U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* ENGINE_DATA */      \
  {.msg = {{0x17C, (pt_bus), 8, 100U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* POWERTRAIN_DATA */  \

#define HONDA_COMMON_RX_CHECKS(pt_bus)                                                                                                  \
  HONDA_COMMON_NO_SCM_FEEDBACK_RX_CHECKS(pt_bus)                                                                                        \
  {.msg = {{0x326, (pt_bus), 8, 10U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* SCM_FEEDBACK */  \

// Alternate brake message is used on some Honda Bosch, and Honda Bosch radarless (where PT bus is 0)
#define HONDA_ALT_BRAKE_ADDR_CHECK(pt_bus)                                                                                              \
  {.msg = {{0x1BE, (pt_bus), 3, 50U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* BRAKE_MODULE */  \

// Accord on the angle-loop EPS firmware: the measured angle and the wheel speeds the angle setpoint check uses
#define HONDA_ANGLE_LOOP_RX_CHECKS(pt_bus)                                                                                              \
  {.msg = {{0x14A, (pt_bus), 8, 100U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* STEERING_SENSORS */  \
  {.msg = {{0x1D0, (pt_bus), 8, 50U, .ignore_counter = true, .ignore_quality_flag = true}, { 0 }, { 0 }}},  /* WHEEL_SPEEDS */  \

enum {
  HONDA_BTN_NONE = 0,
  HONDA_BTN_MAIN = 1,
  HONDA_BTN_CANCEL = 2,
  HONDA_BTN_SET = 3,
  HONDA_BTN_RESUME = 4,
};

static int honda_brake = 0;
static bool honda_brake_switch_prev = false;
static bool honda_alt_brake_msg = false;
static bool honda_fwd_brake = false;
static bool honda_bosch_long = false;
static bool honda_bosch_radarless = false;
static bool honda_bosch_canfd = false;
static bool honda_nidec_stock_long = false;
// Accord on the angle-loop ("6x") EPS firmware: 0xE4 carries an angle setpoint, see honda_angle_loop_steer_check
static bool honda_angle_loop = false;
// STEERING_SENSORS samples in a row that report a valid absolute angle, counted up to MAX_SAMPLE_VALS + 1: steering
// needs a full angle window of them
static int honda_angle_valid_samples = 0;
// range of openpilot's angle limiter setpoint that is consistent with the frames sent so far, in 0xE4 units
static int honda_angle_limiter_min = 0;
static int honda_angle_limiter_max = 0;
static int honda_angle_blocked_frames = 0;  // steering requests blocked in a row
typedef enum {HONDA_NIDEC, HONDA_BOSCH} HondaHw;
static HondaHw honda_hw = HONDA_NIDEC;

static unsigned int honda_get_pt_bus(void) {
  return ((honda_hw == HONDA_BOSCH) && !honda_bosch_radarless && !honda_bosch_canfd) ? 1U : 0U;
}

static uint32_t honda_get_checksum(const CANPacket_t *msg) {
  int checksum_byte = GET_LEN(msg) - 1U;
  return (uint8_t)(msg->data[checksum_byte]) & 0xFU;
}

static uint32_t honda_compute_checksum(const CANPacket_t *msg) {
  int len = GET_LEN(msg);
  uint8_t checksum = 0U;
  unsigned int addr = msg->addr;
  while (addr > 0U) {
    checksum += (uint8_t)(addr & 0xFU); addr >>= 4;
  }
  for (int j = 0; j < len; j++) {
    uint8_t byte = msg->data[j];
    checksum += (uint8_t)(byte & 0xFU) + (byte >> 4U);
    if (j == (len - 1)) {
      checksum -= (byte & 0xFU);  // remove checksum in message
    }
  }
  return (uint8_t)((8U - checksum) & 0xFU);
}

static uint8_t honda_get_counter(const CANPacket_t *msg) {
  int counter_byte = GET_LEN(msg) - 1U;
  return (msg->data[counter_byte] >> 4U) & 0x3U;
}

// restart the angle limiter range at the wheel: the last 6 STEERING_SENSORS samples, within openpilot's setpoint limit
static void honda_angle_limiter_restart(void) {
  const int max_angle = 4000;  // 400 deg, as HONDA_ANGLE_LOOP_LIMITS.max_angle
  honda_angle_limiter_min = SAFETY_CLAMP(angle_meas.min, -max_angle, max_angle);
  honda_angle_limiter_max = SAFETY_CLAMP(angle_meas.max, -max_angle, max_angle);
}

static void honda_rx_hook(const CANPacket_t *msg) {
  const bool pcm_cruise = ((honda_hw == HONDA_BOSCH) && !honda_bosch_long) || (honda_hw == HONDA_NIDEC);
  unsigned int pt_bus = honda_get_pt_bus();

  // sample speed
  if (msg->addr == 0x158U) {
    vehicle_moving = msg->data[0] | msg->data[1];
  }

  // check ACC main state
  // 0x326 for all Bosch and some Nidec, 0x1A6 for some Nidec
  if ((msg->addr == 0x326U) || (msg->addr == 0x1A6U)) {
    acc_main_on = GET_BIT(msg, ((msg->addr == 0x326U) ? 28U : 47U));
    // dp - ALKA: ACC main on = ALKA enabled
    if (alka_allowed && ((alternative_experience & ALT_EXP_ALKA) != 0)) {
      lkas_on = acc_main_on;
    }
    if (!acc_main_on) {
      controls_allowed = false;
    }
  }

  // enter controls when PCM enters cruise state
  if (pcm_cruise && (msg->addr == 0x17CU)) {
    const bool cruise_engaged = GET_BIT(msg, 38U);
    // engage on rising edge
    if (cruise_engaged && !cruise_engaged_prev) {
      controls_allowed = true;
    }

    // Since some Nidec cars can brake down to 0 after the PCM disengages,
    // we don't disengage when the PCM does.
    if (!cruise_engaged && (honda_hw != HONDA_NIDEC)) {
      controls_allowed = false;
    }
    cruise_engaged_prev = cruise_engaged;
  }

  // state machine to enter and exit controls for button enabling
  // 0x1A6 for the ILX, 0x296 for the Civic Touring
  if (((msg->addr == 0x1A6U) || (msg->addr == 0x296U)) && (msg->bus == pt_bus)) {
    int button = (msg->data[0] & 0xE0U) >> 5;

    // enter controls on the falling edge of set or resume
    bool set = (button != HONDA_BTN_SET) && (cruise_button_prev == HONDA_BTN_SET);
    bool res = (button != HONDA_BTN_RESUME) && (cruise_button_prev == HONDA_BTN_RESUME);
    if (acc_main_on && !pcm_cruise && (set || res)) {
      controls_allowed = true;
    }

    // exit controls once main or cancel are pressed
    if ((button == HONDA_BTN_MAIN) || (button == HONDA_BTN_CANCEL)) {
      controls_allowed = false;
    }
    cruise_button_prev = button;
  }

  // user brake signal on 0x17C reports applied brake from computer brake on accord
  // and crv, which prevents the usual brake safety from working correctly. these
  // cars have a signal on 0x1BE which only detects user's brake being applied so
  // in these cases, this is used instead.
  // most hondas: 0x17C
  // accord, crv: 0x1BE
  if (honda_alt_brake_msg) {
    if (msg->addr == 0x1BEU) {
      brake_pressed = GET_BIT(msg, 4U);
    }
  } else {
    if (msg->addr == 0x17CU) {
      // also if brake switch is 1 for two CAN frames, as brake pressed is delayed
      const bool brake_switch = GET_BIT(msg, 32U);
      brake_pressed = (GET_BIT(msg, 53U)) || (brake_switch && honda_brake_switch_prev);
      honda_brake_switch_prev = brake_switch;
    }
  }

  if (msg->addr == 0x17CU) {
    gas_pressed = msg->data[0] != 0U;
  }

  // Accord angle-loop EPS: inputs of the angle setpoint check, all on the powertrain bus
  if (honda_angle_loop && (msg->bus == pt_bus)) {
    // STEERING_SENSORS: STEER_ANGLE in -0.1 deg, the scale and sign of the 0xE4 setpoint
    if (msg->addr == 0x14AU) {
      update_sample(&angle_meas, to_signed((msg->data[0] << 8) | msg->data[1], 16));
      // the angle is a valid absolute angle only while all three STEER_SENSOR_STATUS bits are 1. Count the valid
      // samples in a row, so that no sample from an invalid state is left in the angle window when steering resumes
      if ((msg->data[4] & 0x7U) == 0x7U) {
        honda_angle_valid_samples += 1;
        // the window has just become fully valid: restart the limiter range at it. A restart while steering was not
        // allowed may have used samples from the invalid state
        if (honda_angle_valid_samples == MAX_SAMPLE_VALS) {
          honda_angle_limiter_restart();
        }
        honda_angle_valid_samples = SAFETY_MIN(honda_angle_valid_samples, MAX_SAMPLE_VALS + 1);
      } else {
        honda_angle_valid_samples = 0;
      }
    }

    // WHEEL_SPEEDS: the average of the four wheels, as openpilot's vEgoRaw above 6 m/s
    if (msg->addr == 0x1D0U) {
      uint32_t fl = ((uint32_t)msg->data[0] << 7) | ((uint32_t)msg->data[1] >> 1);
      uint32_t fr = (((uint32_t)msg->data[1] & 0x1U) << 14) | ((uint32_t)msg->data[2] << 6) | ((uint32_t)msg->data[3] >> 2);
      uint32_t rl = (((uint32_t)msg->data[3] & 0x3U) << 13) | ((uint32_t)msg->data[4] << 5) | ((uint32_t)msg->data[5] >> 3);
      uint32_t rr = (((uint32_t)msg->data[5] & 0x7U) << 12) | ((uint32_t)msg->data[6] << 4) | ((uint32_t)msg->data[7] >> 4);
      UPDATE_VEHICLE_SPEED((fl + fr + rl + rr) / 4.0 * 0.01 * KPH_TO_MS);
    }

    // ENGINE_DATA: XMISSION_SPEED as the second speed source. On this car it reads 2.6-3.2 % below the wheel-speed
    // average (median ratio 1.027 over all logs of 2026-11-26/28), so it is compared scaled by 1.028: the largest
    // difference over those logs is then 0.41 m/s above 5 m/s (1.08 m/s unscaled) and 0.79 m/s near standstill
    if (msg->addr == 0x158U) {
      speed_mismatch_check(((msg->data[0] << 8) | msg->data[1]) * 0.01 * KPH_TO_MS * 1.028);
    }
  }

  // disable stock Honda AEB in alternative experience
  if (!(alternative_experience & ALT_EXP_DISABLE_STOCK_AEB)) {
    if ((msg->bus == 2U) && (msg->addr == 0x1FAU)) {
      bool honda_stock_aeb = GET_BIT(msg, 29U);
      int honda_stock_brake = (msg->data[0] << 2) | (msg->data[1] >> 6);

      // Forward AEB when stock braking is higher than openpilot braking
      // only stop forwarding when AEB event is over
      if (!honda_stock_aeb) {
        honda_fwd_brake = false;
      } else if (honda_stock_brake >= honda_brake) {
        honda_fwd_brake = true;
      } else {
        // Leave Honda forward brake as is
      }
    }
  }
}

// Accord on the angle-loop ("6x") EPS firmware. The EPS closes its own angle loop on the 0xE4 setpoint and applies no
// rate limit or plausibility check of its own. openpilot sends the setpoint of the vehicle model limiter (lateral
// accel and jerk, as Tesla), but it clips what it SENDS to the measured angle +/- an error band, and it does not feed
// the clipped value back into the limiter (carcontroller.py _update_angle). The panda cannot see that limiter, so it
// keeps [honda_angle_limiter_min, honda_angle_limiter_max], the range of every limiter setpoint that is consistent
// with the frames so far. A steering frame passes if
//  - it is a limiter setpoint: within one jerk step of that range and inside the lateral accel limit, or
//  - it is a limiter setpoint pulled towards the wheel by the error clip: at least the smallest error band away
//    from a recent measured angle, on the side away from the wheel. The limiter setpoint then lies beyond it.
// So every setpoint that passes lies between a setpoint the Tesla rule accepts and the wheel.
// A blocked steering request never reaches the EPS (the radar repeats the last accepted frame to the EPS) and says
// nothing about openpilot's limiter, which runs on: the range then carries the prediction for a few frames, and
// restarts at the wheel after that and on every idle frame.
static bool honda_angle_loop_steer_check(const CANPacket_t *msg) {
  const AngleSteeringLimits HONDA_ANGLE_LOOP_LIMITS = {
    .max_angle = 4000,  // 400 deg, openpilot's setpoint limit (the EPS clamps its setpoint at +-4096)
    .angle_deg_to_can = 10,
    .frequency = 100U,
  };

  // NOTE: HONDA_ACCORD on the angle-loop EPS, to match openpilot
  const AngleSteeringParams HONDA_ANGLE_LOOP_PARAMS = {
    .slip_factor = -0.0006999872680281922,  // calc_slip_factor(VM)
    .steer_ratio = 16.84,
    .wheelbase = 2.83,
  };

  // smallest error band openpilot clips the sent setpoint to (ANGLE_ERROR_MAX_V), 12.2 deg
  const int HONDA_ANGLE_LOOP_MIN_ERROR = 122;
  const int HONDA_ANGLE_LOOP_ARM = 2;  // STEER_CONTROL_ARM: the EPS angle loop runs only while it reads 2
  // openpilot's MAX_ANGLE_RATE, 2.5 deg per frame, + 1 count: the step limit where the jerk limit is looser (low speed)
  const int HONDA_ANGLE_LOOP_MAX_DELTA = 26;
  // blocked steering requests in a row over which the range carries the prediction, before it restarts at the wheel
  const int HONDA_ANGLE_LOOP_MAX_CARRY = 4;

  // as steer_angle_cmd_checks_vm
  static const float MAX_LATERAL_ACCEL = ISO_LATERAL_ACCEL + (EARTH_G * AVERAGE_ROAD_ROLL);  // ~3.6 m/s^2
  static const float MAX_LATERAL_JERK = 3.0 + (EARTH_G * AVERAGE_ROAD_ROLL);  // ~3.6 m/s^3

  // STEER_TORQUE carries the setpoint in -0.1 deg, STEER_TORQUE_REQUEST is byte 2 bit 7, STEER_CONTROL_ARM bits 3:2
  const int desired_angle = to_signed((msg->data[0] << 8) | msg->data[1], 16);
  const bool steer_req = GET_BIT(msg, 23U);
  const int arm = (msg->data[2] >> 2) & 0x3U;

  // the measured angle must be valid over the whole angle window: the EPS servoes from it and every limit below is
  // relative to it
  const bool steer_allowed = lat_control_allowed() && (honda_angle_valid_samples >= MAX_SAMPLE_VALS) && !safety_rx_checks_invalid;

  bool violation = false;
  int predicted_min = honda_angle_limiter_min;
  int predicted_max = honda_angle_limiter_max;

  if (steer_req) {
    // fudge the speed by 1 m/s each way, so that openpilot's speed lies between the two
    const float speed_lower = SAFETY_MAX((vehicle_speed.min / VEHICLE_SPEED_FACTOR) - 1.0, 1.0);
    const float speed_upper = SAFETY_MAX((vehicle_speed.max / VEHICLE_SPEED_FACTOR) + 1.0, 1.0);
    const float curvature_factor_lower = get_curvature_factor(speed_lower, HONDA_ANGLE_LOOP_PARAMS);
    const float curvature_factor_upper = get_curvature_factor(speed_upper, HONDA_ANGLE_LOOP_PARAMS);

    // *** ISO lateral jerk limit, as steer_angle_cmd_checks_vm ***
    const float max_curvature_rate_sec = MAX_LATERAL_JERK / (speed_lower * speed_lower);
    const float max_angle_rate_sec = get_angle_from_curvature(max_curvature_rate_sec, curvature_factor_lower, HONDA_ANGLE_LOOP_PARAMS);
    const float max_angle_delta = max_angle_rate_sec / (float)HONDA_ANGLE_LOOP_LIMITS.frequency;
    const int max_angle_delta_can = SAFETY_MIN((int)((max_angle_delta * HONDA_ANGLE_LOOP_LIMITS.angle_deg_to_can) + 1.), HONDA_ANGLE_LOOP_MAX_DELTA);

    // *** ISO lateral accel limit: the highest limit openpilot can use as steer_angle_cmd_checks_vm, and the lowest ***
    const float max_angle_upper = get_angle_from_curvature(MAX_LATERAL_ACCEL / (speed_lower * speed_lower), curvature_factor_lower, HONDA_ANGLE_LOOP_PARAMS);
    const float max_angle_lower = get_angle_from_curvature(MAX_LATERAL_ACCEL / (speed_upper * speed_upper), curvature_factor_upper, HONDA_ANGLE_LOOP_PARAMS);
    const int max_angle_upper_can = SAFETY_MIN((int)((max_angle_upper * HONDA_ANGLE_LOOP_LIMITS.angle_deg_to_can) + 1.), HONDA_ANGLE_LOOP_LIMITS.max_angle);
    const int max_angle_lower_can = SAFETY_CLAMP((int)((max_angle_lower * HONDA_ANGLE_LOOP_LIMITS.angle_deg_to_can) - 1.), 0, max_angle_upper_can);

    // the limiter setpoint of this frame: one jerk step beyond last frame's range, then clipped to the accel limit as
    // openpilot clips it. The clip can step a setpoint that is beyond the limit down to the limit, as on activation
    // while cornering above the limit
    const int stepped_min = honda_angle_limiter_min - max_angle_delta_can;
    const int stepped_max = honda_angle_limiter_max + max_angle_delta_can;
    const int limiter_min = (stepped_min >= 0) ? SAFETY_MIN(stepped_min, max_angle_lower_can) : SAFETY_MAX(stepped_min, -max_angle_upper_can);
    const int limiter_max = (stepped_max <= 0) ? SAFETY_MAX(stepped_max, -max_angle_lower_can) : SAFETY_MIN(stepped_max, max_angle_upper_can);
    predicted_min = limiter_min;
    predicted_max = limiter_max;

    if (steer_allowed) {
      // the error clip pulls the sent setpoint towards the wheel, so a setpoint that is at least the smallest error band
      // below (above) a recent measured angle may come from a limiter setpoint at or below (above) it
      const bool limiter_at_or_below = desired_angle <= (angle_meas.max - HONDA_ANGLE_LOOP_MIN_ERROR + 1);
      const bool limiter_at_or_above = desired_angle >= (angle_meas.min + HONDA_ANGLE_LOOP_MIN_ERROR - 1);
      const int new_limiter_min = limiter_at_or_below ? limiter_min : SAFETY_MAX(limiter_min, desired_angle);
      const int new_limiter_max = limiter_at_or_above ? limiter_max : SAFETY_MIN(limiter_max, desired_angle);

      if (new_limiter_min > new_limiter_max) {
        violation = true;
      } else {
        honda_angle_limiter_min = new_limiter_min;
        honda_angle_limiter_max = new_limiter_max;
      }

      // *** angle real time rate limit check ***
      // start a new window first if the last one has expired: rt_angle_rate_limit_check compares the count before it
      // restarts the window, so after a burst the first request of any later window (as when steering resumes after
      // an idle period) would be blocked by the old count
      const uint32_t ts = microsecond_timer_get();
      if (safety_get_ts_elapsed(ts, ts_angle_check_last) >= MAX_RT_INTERVAL) {
        rt_angle_msgs = 0U;
        ts_angle_check_last = ts;
      }
      violation |= rt_angle_rate_limit_check(HONDA_ANGLE_LOOP_LIMITS);

      // the EPS angle loop must be armed whenever a setpoint is requested
      violation |= arm != HONDA_ANGLE_LOOP_ARM;
    }
  }

  // not steering: the field carries no setpoint (not the measured angle, as on Tesla)
  if (!steer_req) {
    violation |= desired_angle != 0;
  }

  // no steering request while lateral control is not allowed
  if (!steer_allowed) {
    violation |= steer_req;
  }

  // a blocked steering request: carry the predicted range, as openpilot's limiter runs on, for up to
  // HONDA_ANGLE_LOOP_MAX_CARRY requests in a row. This does not widen the envelope: the range grows by one jerk step per
  // frame whether the frame passes or not
  if (steer_req && violation) {
    honda_angle_blocked_frames = SAFETY_MIN(honda_angle_blocked_frames + 1, HONDA_ANGLE_LOOP_MAX_CARRY + 1);
  } else {
    honda_angle_blocked_frames = 0;
  }
  const bool carry = steer_req && violation && (honda_angle_blocked_frames <= HONDA_ANGLE_LOOP_MAX_CARRY);
  if (carry) {
    honda_angle_limiter_min = predicted_min;
    honda_angle_limiter_max = predicted_max;
  }

  // otherwise restart the limiter range from the wheel: openpilot seeds its limiter from the measured angle while not
  // steering
  if (!carry && (violation || !steer_req)) {
    honda_angle_limiter_restart();
  }

  return violation;
}

static bool honda_tx_hook(const CANPacket_t *msg) {

  const LongitudinalLimits HONDA_BOSCH_LONG_LIMITS = {
    .max_accel = 200,   // accel is used for brakes
    .min_accel = -350,

    .max_gas = 2000,
    .inactive_gas = -30000,
  };

  const LongitudinalLimits HONDA_NIDEC_LONG_LIMITS = {
    .max_gas = 198,  // 0xc6
    .max_brake = 255,

    .inactive_speed = 0,
  };

  bool tx = true;

  unsigned int bus_pt = honda_get_pt_bus();
  unsigned int bus_buttons = (honda_bosch_radarless) ? 2U : bus_pt;  // the camera controls ACC on radarless Bosch cars

  // ACC_HUD: safety check (nidec w/o pedal)
  if ((msg->addr == 0x30CU) && (msg->bus == bus_pt)) {
    int pcm_speed = (msg->data[0] << 8) | msg->data[1];
    int pcm_gas = msg->data[2];

    bool violation = false;
    violation |= longitudinal_speed_checks(pcm_speed, HONDA_NIDEC_LONG_LIMITS);
    violation |= longitudinal_gas_checks(pcm_gas, HONDA_NIDEC_LONG_LIMITS);
    if (violation) {
      tx = false;
    }
  }

  // BRAKE: safety check (nidec)
  if ((msg->addr == 0x1FAU) && (msg->bus == bus_pt)) {
    honda_brake = (msg->data[0] << 2) + ((msg->data[1] >> 6) & 0x3U);
    if (longitudinal_brake_checks(honda_brake, HONDA_NIDEC_LONG_LIMITS)) {
      tx = false;
    }
    if (honda_fwd_brake) {
      tx = false;
    }
  }

  // BRAKE/GAS: safety check (bosch)
  if ((msg->addr == 0x1DFU) && (msg->bus == bus_pt)) {
    int accel = (msg->data[3] << 3) | ((msg->data[4] >> 5) & 0x7U);
    accel = to_signed(accel, 11);

    int gas = (msg->data[0] << 8) | msg->data[1];
    gas = to_signed(gas, 16);

    bool violation = false;
    violation |= longitudinal_accel_checks(accel, HONDA_BOSCH_LONG_LIMITS);
    violation |= longitudinal_gas_checks(gas, HONDA_BOSCH_LONG_LIMITS);
    if (violation) {
      tx = false;
    }
  }

  // ACCEL: safety check (radarless)
  if ((msg->addr == 0x1C8U) && (msg->bus == bus_pt)) {
    int accel = (msg->data[0] << 4) | (msg->data[1] >> 4);
    accel = to_signed(accel, 12);

    bool violation = false;
    violation |= longitudinal_accel_checks(accel, HONDA_BOSCH_LONG_LIMITS);
    if (violation) {
      tx = false;
    }
  }

  // STEER: safety check
  if (honda_angle_loop && (msg->addr == 0xE4U)) {
    // Accord angle-loop EPS: 0xE4 carries an angle setpoint
    if (honda_angle_loop_steer_check(msg)) {
      tx = false;
    }
  } else if ((msg->addr == 0xE4U) || (msg->addr == 0x194U)) {
    // dp - ALKA: use lat_control_allowed() instead of controls_allowed
    if (!lat_control_allowed()) {
      bool steer_applied = msg->data[0] | msg->data[1];
      if (steer_applied) {
        tx = false;
      }
    }
  } else {
  }

  // Bosch supplemental control check
  if (msg->addr == 0xE5U) {
    if ((GET_BYTES(msg, 0, 4) != 0x10800004U) || ((GET_BYTES(msg, 4, 4) & 0x00FFFFFFU) != 0x0U)) {
      tx = false;
    }
  }

  // FORCE CANCEL: safety check only relevant when spamming the cancel button in Bosch HW
  // ensuring that only the cancel button press is sent (VAL 2) when controls are off.
  // This avoids unintended engagements while still allowing resume spam
  if ((msg->addr == 0x296U) && !controls_allowed && (msg->bus == bus_buttons)) {
    if (((msg->data[0] >> 5) & 0x7U) != 2U) {
      tx = false;
    }
  }

  // Only tester present ("\x02\x3E\x80\x00\x00\x00\x00\x00") allowed on diagnostics address
  if (msg->addr == 0x18DAB0F1U) {
    if ((GET_BYTES(msg, 0, 4) != 0x00803E02U) || (GET_BYTES(msg, 4, 4) != 0x0U)) {
      tx = false;
    }
  }

  return tx;
}

static safety_config honda_nidec_init(uint16_t param) {
  alka_allowed = true;  // dp - ALKA enabled for Honda Nidec

  // Steering-only (stock long)
  static CanMsg HONDA_N_STOCK_LONG_TX_MSGS[] = {{0xE4, 0, 5, .check_relay = true}, {0x194, 0, 4, .check_relay = true},
                                                 {0x33D, 0, 5, .check_relay = true}};

  // 0x1FA is dynamically forwarded based on stock AEB
  // 0xE4 is steering on all cars except CRV and RDX, 0x194 for CRV and RDX,
  // 0x1FA is brake control, 0x30C is acc hud, 0x33D is lkas hud
  static CanMsg HONDA_N_TX_MSGS[] = {{0xE4, 0, 5, .check_relay = true}, {0x194, 0, 4, .check_relay = true}, {0x1FA, 0, 8, .check_relay = false},
                                     {0x30C, 0, 8, .check_relay = true}, {0x33D, 0, 5, .check_relay = true}};

  const uint16_t HONDA_PARAM_NIDEC_ALT = 4;
  const uint16_t HONDA_PARAM_NIDEC_STOCK_LONG = 32;  // matches python HondaSafetyFlags.NIDEC_STOCK_LONG

  honda_hw = HONDA_NIDEC;
  honda_brake = 0;
  honda_brake_switch_prev = false;
  honda_fwd_brake = false;
  honda_alt_brake_msg = false;
  honda_bosch_long = false;
  honda_bosch_radarless = false;
  honda_bosch_canfd = false;
  honda_nidec_stock_long = GET_FLAG(param, HONDA_PARAM_NIDEC_STOCK_LONG);
  honda_angle_loop = false;
  honda_angle_valid_samples = 0;
  honda_angle_limiter_min = 0;
  honda_angle_limiter_max = 0;
  honda_angle_blocked_frames = 0;

  safety_config ret;

  bool enable_nidec_alt = GET_FLAG(param, HONDA_PARAM_NIDEC_ALT);

  if (enable_nidec_alt) {
    // For Nidecs with main on signal on an alternate msg (missing 0x326)
    static RxCheck honda_nidec_alt_rx_checks[] = {
      HONDA_COMMON_NO_SCM_FEEDBACK_RX_CHECKS(0)
      {.msg = {{0x1FA, 2, 8, 50U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  // BRAKE_COMMAND
    };

    SET_RX_CHECKS(honda_nidec_alt_rx_checks, ret);
  } else {
    // Nidec includes BRAKE_COMMAND
    static RxCheck honda_nidec_common_rx_checks[] = {
      HONDA_COMMON_RX_CHECKS(0)
      {.msg = {{0x1FA, 2, 8, 50U, .max_counter = 3U, .ignore_quality_flag = true}, { 0 }, { 0 }}},  // BRAKE_COMMAND
    };

    SET_RX_CHECKS(honda_nidec_common_rx_checks, ret);
  }

  if (honda_nidec_stock_long) {
    SET_TX_MSGS(HONDA_N_STOCK_LONG_TX_MSGS, ret);
  } else {
    SET_TX_MSGS(HONDA_N_TX_MSGS, ret);
  }

  return ret;
}

static safety_config honda_bosch_init(uint16_t param) {

  static CanMsg HONDA_BOSCH_TX_MSGS[] = {{0xE4, 0, 5, .check_relay = true}, {0xE5, 0, 8, .check_relay = true}, {0x296, 1, 4, .check_relay = false},
                                         {0x33D, 0, 5, .check_relay = true}, {0x33D, 0, 8, .check_relay = true}, {0x33DA, 0, 5, .check_relay = true}, {0x33DB, 0, 8, .check_relay = true}};  // Bosch

  static CanMsg HONDA_BOSCH_LONG_TX_MSGS[] = {{0xE4, 1, 5, .check_relay = true}, {0x1DF, 1, 8, .check_relay = true}, {0x1EF, 1, 8, .check_relay = false},
                                              {0x1FA, 1, 8, .check_relay = false}, {0x30C, 1, 8, .check_relay = false}, {0x33D, 1, 5, .check_relay = true}, {0x33D, 1, 8, .check_relay = true},
                                              {0x33DA, 1, 5, .check_relay = true}, {0x33DB, 1, 8, .check_relay = true}, {0x39F, 1, 8, .check_relay = false},
                                              {0x18DAB0F1, 1, 8, .check_relay = false}};  // Bosch w/ gas and brakes

  static CanMsg HONDA_RADARLESS_TX_MSGS[] = {{0xE4, 0, 5, .check_relay = true}, {0x296, 2, 4, .check_relay = false}, {0x33D, 0, 8, .check_relay = true}};  // Bosch radarless

  static CanMsg HONDA_RADARLESS_LONG_TX_MSGS[] = {{0xE4, 0, 5, .check_relay = true}, {0x33D, 0, 8, .check_relay = true}, {0x1C8, 0, 8, .check_relay = true},
                                                  {0x30C, 0, 8, .check_relay = true}};  // Bosch radarless w/ gas and brakes

  static CanMsg HONDA_CANFD_TX_MSGS[] = {{0xE4, 0, 5, .check_relay = true}, {0x296, 0, 4, .check_relay = false}, {0x33D, 0, 8, .check_relay = true}};


  const uint16_t HONDA_PARAM_ALT_BRAKE = 1;
  const uint16_t HONDA_PARAM_RADARLESS = 8;
  const uint16_t HONDA_PARAM_BOSCH_CANFD = 16;
  const uint16_t HONDA_PARAM_EPS_ANGLE_LOOP = 64;  // matches python HondaSafetyFlags.EPS_ANGLE_LOOP

  // Bosch radarless has the powertrain bus on bus 0
  static RxCheck honda_bosch_pt0_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(0)
  };

  static RxCheck honda_bosch_pt0_alt_brake_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(0)
    HONDA_ALT_BRAKE_ADDR_CHECK(0)
  };

  // Bosch has powertrain on bus 1, verified 0x1A6 does not exist
  static RxCheck honda_bosch_pt1_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(1)
  };

  static RxCheck honda_bosch_pt1_alt_brake_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(1)
    HONDA_ALT_BRAKE_ADDR_CHECK(1)
  };

  // Accord on the angle-loop EPS firmware (powertrain on bus 1). Without these inputs, the angle never becomes valid
  // and the angle-loop setpoint check allows no steering
  static RxCheck honda_bosch_pt1_angle_loop_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(1)
    HONDA_ANGLE_LOOP_RX_CHECKS(1)
  };

  static RxCheck honda_bosch_pt1_alt_brake_angle_loop_rx_checks[] = {
    HONDA_COMMON_RX_CHECKS(1)
    HONDA_ALT_BRAKE_ADDR_CHECK(1)
    HONDA_ANGLE_LOOP_RX_CHECKS(1)
  };

  honda_hw = HONDA_BOSCH;
  honda_brake_switch_prev = false;
  honda_bosch_radarless = GET_FLAG(param, HONDA_PARAM_RADARLESS);
  honda_bosch_canfd = GET_FLAG(param, HONDA_PARAM_BOSCH_CANFD);
  // Checking for alternate brake override from safety parameter
  honda_alt_brake_msg = GET_FLAG(param, HONDA_PARAM_ALT_BRAKE);
  honda_angle_loop = GET_FLAG(param, HONDA_PARAM_EPS_ANGLE_LOOP);
  honda_angle_valid_samples = 0;
  honda_angle_limiter_min = 0;
  honda_angle_limiter_max = 0;
  honda_angle_blocked_frames = 0;
  // dp - ALKA enabled for Honda Bosch, but not on the angle-loop EPS: its setpoint check is designed for steering
  // inside a cruise engagement only
  alka_allowed = !honda_angle_loop;

  // radar disabled so allow gas/brakes
#ifdef ALLOW_DEBUG
  const uint16_t HONDA_PARAM_BOSCH_LONG = 2;
  honda_bosch_long = GET_FLAG(param, HONDA_PARAM_BOSCH_LONG);
#endif

  safety_config ret;
  if (honda_bosch_radarless || honda_bosch_canfd) {
    if (honda_alt_brake_msg) {
      SET_RX_CHECKS(honda_bosch_pt0_alt_brake_rx_checks, ret);
    } else {
      SET_RX_CHECKS(honda_bosch_pt0_rx_checks, ret);
    }
  } else if (honda_angle_loop) {
    if (honda_alt_brake_msg) {
      SET_RX_CHECKS(honda_bosch_pt1_alt_brake_angle_loop_rx_checks, ret);
    } else {
      SET_RX_CHECKS(honda_bosch_pt1_angle_loop_rx_checks, ret);
    }
  } else {
   if (honda_alt_brake_msg) {
     SET_RX_CHECKS(honda_bosch_pt1_alt_brake_rx_checks, ret);
   } else {
     SET_RX_CHECKS(honda_bosch_pt1_rx_checks, ret);
   }
  }

  if (honda_bosch_radarless) {
    if (honda_bosch_long) {
      SET_TX_MSGS(HONDA_RADARLESS_LONG_TX_MSGS, ret);
    } else {
      SET_TX_MSGS(HONDA_RADARLESS_TX_MSGS, ret);
    }
  } else if (honda_bosch_canfd) {
    SET_TX_MSGS(HONDA_CANFD_TX_MSGS, ret);
  } else {
    if (honda_bosch_long) {
      SET_TX_MSGS(HONDA_BOSCH_LONG_TX_MSGS, ret);
    } else {
      SET_TX_MSGS(HONDA_BOSCH_TX_MSGS, ret);
    }
  }
  return ret;
}

static bool honda_nidec_fwd_hook(int bus_num, int addr) {
  bool block_msg = false;

  if (bus_num == 2) {
    // forwarded if stock AEB is active
    bool is_brake_msg = addr == 0x1FA;
    block_msg = is_brake_msg && !honda_fwd_brake && !honda_nidec_stock_long;
  }

  return block_msg;
}

const safety_hooks honda_nidec_hooks = {
  .init = honda_nidec_init,
  .rx = honda_rx_hook,
  .tx = honda_tx_hook,
  .fwd = honda_nidec_fwd_hook,
  .get_counter = honda_get_counter,
  .get_checksum = honda_get_checksum,
  .compute_checksum = honda_compute_checksum,
};

const safety_hooks honda_bosch_hooks = {
  .init = honda_bosch_init,
  .rx = honda_rx_hook,
  .tx = honda_tx_hook,
  .get_counter = honda_get_counter,
  .get_checksum = honda_get_checksum,
  .compute_checksum = honda_compute_checksum,
};
