import pyray as rl
from dataclasses import dataclass
from openpilot.common.constants import CV
from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.ui.onroad.exp_button import ExpButton
from openpilot.selfdrive.ui.ui_state import ui_state, UIStatus
from openpilot.system.ui.lib.application import gui_app, FontWeight
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.lib.text_measure import measure_text_cached
from openpilot.system.ui.widgets import Widget
from openpilot.selfdrive.ui.mici.onroad.torque_bar import TorqueBar
from dragonpilot.selfdrive.ui.onroad.round_gauge import RoundGaugeHud  # dp
from dragonpilot.selfdrive.ui.onroad.round_gauge_logic import speed_limit_display  # dp

# Constants
SET_SPEED_NA = 255
KM_TO_MILE = 0.621371
CRUISE_DISABLED_CHAR = '–'

# dp - left column layout (speed under the MAX box, engine RPM at the bottom), offsets from the HUD rect
LEFT_COLUMN_MIN_X = 16  # a text too wide to centre on the column starts here
SPEED_UNIT_OFFSET_Y = 110  # unit centre below the speed number centre
ENGINE_RPM_OFFSET_Y = 146  # RPM number centre above the rect bottom
ENGINE_RPM_UNIT_OFFSET_Y = 70  # RPM unit centre above the rect bottom
ENGINE_RPM_OFF = 50  # below this the engine is off (the text would read 0.0)
STEER_ANGLE_COLUMN_X = 500  # centre of the steering angle column, from the HUD rect's left edge


@dataclass(frozen=True)
class UIConfig:
  header_height: int = 300
  border_size: int = 30
  button_size: int = 192
  set_speed_width_metric: int = 200
  set_speed_width_imperial: int = 172
  set_speed_height: int = 204
  wheel_icon_size: int = 144


@dataclass(frozen=True)
class FontSizes:
  current_speed: int = 176
  speed_unit: int = 66
  max_speed: int = 40
  set_speed: int = 90
  engine_rpm: int = 120  # dp
  engine_rpm_unit: int = 46  # dp


@dataclass(frozen=True)
class Colors:
  WHITE = rl.WHITE
  DISENGAGED = rl.Color(145, 155, 149, 255)
  OVERRIDE = rl.Color(145, 155, 149, 255)  # Added
  ENGAGED = rl.Color(128, 216, 166, 255)
  DISENGAGED_BG = rl.Color(0, 0, 0, 153)
  OVERRIDE_BG = rl.Color(145, 155, 149, 204)
  ENGAGED_BG = rl.Color(128, 216, 166, 204)
  GREY = rl.Color(166, 166, 166, 255)
  DARK_GREY = rl.Color(114, 114, 114, 255)
  BLACK_TRANSLUCENT = rl.Color(0, 0, 0, 166)
  WHITE_TRANSLUCENT = rl.Color(255, 255, 255, 200)
  ENGINE_OFF = rl.Color(255, 255, 255, 115)  # dp
  BORDER_TRANSLUCENT = rl.Color(255, 255, 255, 75)
  HEADER_GRADIENT_START = rl.Color(0, 0, 0, 114)
  HEADER_GRADIENT_END = rl.BLANK


UI_CONFIG = UIConfig()
FONT_SIZES = FontSizes()
COLORS = Colors()


class HudRenderer(Widget):
  def __init__(self):
    super().__init__()
    """Initialize the HUD renderer."""
    self.is_cruise_set: bool = False
    self.is_cruise_available: bool = True
    self.set_speed: float = SET_SPEED_NA
    self.speed: float = 0.0
    self.v_ego_cluster_seen: bool = False
    self.engine_rpm: float = 0.0  # dp
    self.steering_angle_deg: float = 0.0  # dp
    self.speed_limit: int = 0  # dp - the car's speed limit sign in the display unit, 0 = none or not current

    self._font_semi_bold: rl.Font = gui_app.font(FontWeight.SEMI_BOLD)
    self._font_bold: rl.Font = gui_app.font(FontWeight.BOLD)
    self._font_medium: rl.Font = gui_app.font(FontWeight.MEDIUM)

    self._exp_button: ExpButton = ExpButton(UI_CONFIG.button_size, UI_CONFIG.wheel_icon_size)

    self._torque_bar = TorqueBar(scale=4.0)

    # dp - round gauges, None = the text HUD. A failure here must not stop the UI (ui.py has no handler): log, text HUD.
    # The gauges narrow the torque bar; the stock bar is kept for the fallback, so a failure creates nothing new.
    self._dp_gauges: RoundGaugeHud | None = None
    self._dp_stock_torque_bar = self._torque_bar
    try:
      self._dp_gauges = RoundGaugeHud.create()
      if self._dp_gauges is not None:
        self._torque_bar = TorqueBar(scale=self._dp_gauges.torque_bar_scale)
    except Exception:
      self._dp_gauges = None
      self._torque_bar = self._dp_stock_torque_bar
      RoundGaugeHud.disable()
      cloudlog.exception("dp round gauges: start-up failed, using the text HUD")

  def _update_state(self) -> None:
    """Update HUD state based on car state and controls state."""
    sm = ui_state.sm
    if sm.recv_frame["carState"] < ui_state.started_frame:
      self.is_cruise_set = False
      self.set_speed = SET_SPEED_NA
      self.speed = 0.0
      self.engine_rpm = 0.0  # dp
      self.steering_angle_deg = 0.0  # dp
      self.speed_limit = 0  # dp
      return

    controls_state = sm['controlsState']
    car_state = sm['carState']

    v_cruise_cluster = car_state.vCruiseCluster
    self.set_speed = (
      controls_state.deprecated.vCruise if v_cruise_cluster == 0.0 else v_cruise_cluster
    )
    self.is_cruise_set = 0 < self.set_speed < SET_SPEED_NA
    self.is_cruise_available = self.set_speed != -1

    if self.is_cruise_set and not ui_state.is_metric:
      self.set_speed *= KM_TO_MILE

    v_ego_cluster = car_state.vEgoCluster
    self.v_ego_cluster_seen = self.v_ego_cluster_seen or v_ego_cluster != 0.0
    v_ego = v_ego_cluster if self.v_ego_cluster_seen else car_state.vEgo
    speed_conversion = CV.MS_TO_KPH if ui_state.is_metric else CV.MS_TO_MPH
    self.speed = max(0.0, v_ego * speed_conversion)

    # dp - the Honda car state fills this field; it keeps its upstream name so that car.capnp stays untouched
    self.engine_rpm = max(0.0, car_state.engineRpmDEPRECATED)
    self.steering_angle_deg = car_state.steeringAngleDeg  # dp - measured wheel angle, positive = left
    # dp - the car's own speed limit sign (carStateExt, m/s), only from a live, valid message of this drive
    self.speed_limit = speed_limit_display(sm['carStateExt'].speedLimit, sm.alive['carStateExt'], sm.valid['carStateExt'],
                                           sm.recv_frame['carStateExt'], ui_state.started_frame, ui_state.is_metric)

  def _render(self, rect: rl.Rectangle) -> None:
    """Render HUD elements to the screen."""
    # Draw the header background
    rl.draw_rectangle_gradient_v(
      int(rect.x),
      int(rect.y),
      int(rect.width),
      UI_CONFIG.header_height,
      COLORS.HEADER_GRADIENT_START,
      COLORS.HEADER_GRADIENT_END,
    )

    # dp - the gauges draw speed, MAX, RPM (Honda) and the steering angle; if they fail they turn off and the text
    # readouts below and the stock torque bar take over in the same frame
    if self._dp_gauges is not None and not self._dp_gauges.render(rect, self):
      self._dp_gauges = None
      self._torque_bar = self._dp_stock_torque_bar

    if self._dp_gauges is None:
      if self.is_cruise_available:
        self._draw_set_speed(rect)

      self._draw_current_speed(rect)

      # dp - only the Honda car state fills engineRpm
      if ui_state.CP is not None and ui_state.CP.brand == "honda":
        self._draw_engine_rpm(rect)

    button_x = rect.x + rect.width - UI_CONFIG.border_size - UI_CONFIG.button_size
    button_y = rect.y + UI_CONFIG.border_size
    self._exp_button.render(rl.Rectangle(button_x, button_y, UI_CONFIG.button_size, UI_CONFIG.button_size))

    if ui_state.sm['controlsState'].lateralControlState.which() != 'angleState':
      self._torque_bar.render(rect)
    elif self._dp_gauges is None:
      # dp - with angle steering there is no torque bar, the measured wheel angle is shown instead
      self._draw_steering_angle(rect)

  def user_interacting(self) -> bool:
    return self._exp_button.is_pressed

  def _draw_set_speed(self, rect: rl.Rectangle) -> None:
    """Draw the MAX speed indicator box."""
    set_speed_width = UI_CONFIG.set_speed_width_metric if ui_state.is_metric else UI_CONFIG.set_speed_width_imperial
    x = rect.x + 60 + (UI_CONFIG.set_speed_width_imperial - set_speed_width) // 2
    y = rect.y + 45

    set_speed_rect = rl.Rectangle(x, y, set_speed_width, UI_CONFIG.set_speed_height)
    rl.draw_rectangle_rounded(set_speed_rect, 0.35, 10, COLORS.BLACK_TRANSLUCENT)
    rl.draw_rectangle_rounded_lines_ex(set_speed_rect, 0.35, 10, 6, COLORS.BORDER_TRANSLUCENT)

    max_color = COLORS.GREY
    set_speed_color = COLORS.DARK_GREY
    if self.is_cruise_set:
      set_speed_color = COLORS.WHITE
      if ui_state.status == UIStatus.ENGAGED:
        max_color = COLORS.ENGAGED
      elif ui_state.status == UIStatus.DISENGAGED:
        max_color = COLORS.DISENGAGED
      elif ui_state.status == UIStatus.OVERRIDE:
        max_color = COLORS.OVERRIDE

    max_text = tr("MAX")
    max_text_width = measure_text_cached(self._font_semi_bold, max_text, FONT_SIZES.max_speed).x
    rl.draw_text_ex(
      self._font_semi_bold,
      max_text,
      rl.Vector2(x + (set_speed_width - max_text_width) / 2, y + 27),
      FONT_SIZES.max_speed,
      0,
      max_color,
    )

    set_speed_text = CRUISE_DISABLED_CHAR if not self.is_cruise_set else str(round(self.set_speed))
    speed_text_width = measure_text_cached(self._font_bold, set_speed_text, FONT_SIZES.set_speed).x
    rl.draw_text_ex(
      self._font_bold,
      set_speed_text,
      rl.Vector2(x + (set_speed_width - speed_text_width) / 2, y + 77),
      FONT_SIZES.set_speed,
      0,
      set_speed_color,
    )

  def _left_column_x(self, rect: rl.Rectangle, text_width: float) -> float:
    """dp - left edge of a text centred on the MAX box column, shifted right if it would pass the rect edge."""
    center_x = rect.x + 60 + UI_CONFIG.set_speed_width_imperial / 2
    return max(rect.x + LEFT_COLUMN_MIN_X, center_x - text_width / 2)

  def _draw_current_speed(self, rect: rl.Rectangle) -> None:
    """Draw the current vehicle speed and unit."""
    # dp - left column under the MAX box, number centred at mid-height (the mirror hides the top centre)
    speed_center_y = rect.y + rect.height / 2
    speed_text = str(round(self.speed))
    speed_text_size = measure_text_cached(self._font_bold, speed_text, FONT_SIZES.current_speed)
    speed_pos = rl.Vector2(self._left_column_x(rect, speed_text_size.x), speed_center_y - speed_text_size.y / 2)
    rl.draw_text_ex(self._font_bold, speed_text, speed_pos, FONT_SIZES.current_speed, 0, COLORS.WHITE)

    unit_text = tr("km/h") if ui_state.is_metric else tr("mph")
    unit_text_size = measure_text_cached(self._font_medium, unit_text, FONT_SIZES.speed_unit)
    unit_pos = rl.Vector2(self._left_column_x(rect, unit_text_size.x), speed_center_y + SPEED_UNIT_OFFSET_Y - unit_text_size.y / 2)
    rl.draw_text_ex(self._font_medium, unit_text, unit_pos, FONT_SIZES.speed_unit, 0, COLORS.WHITE_TRANSLUCENT)

  def _draw_engine_rpm(self, rect: rl.Rectangle) -> None:
    """dp - draw the engine RPM at the bottom of the left column, dimmed while the engine is off."""
    rpm_text = f"{self.engine_rpm / 1000:.1f}"
    rpm_color = COLORS.WHITE if self.engine_rpm >= ENGINE_RPM_OFF else COLORS.ENGINE_OFF
    rpm_text_size = measure_text_cached(self._font_bold, rpm_text, FONT_SIZES.engine_rpm)
    rpm_center_y = rect.y + rect.height - ENGINE_RPM_OFFSET_Y
    rpm_pos = rl.Vector2(self._left_column_x(rect, rpm_text_size.x), rpm_center_y - rpm_text_size.y / 2)
    rl.draw_text_ex(self._font_bold, rpm_text, rpm_pos, FONT_SIZES.engine_rpm, 0, rpm_color)

    unit_text = "krpm"
    unit_text_size = measure_text_cached(self._font_medium, unit_text, FONT_SIZES.engine_rpm_unit)
    unit_center_y = rect.y + rect.height - ENGINE_RPM_UNIT_OFFSET_Y
    unit_pos = rl.Vector2(self._left_column_x(rect, unit_text_size.x), unit_center_y - unit_text_size.y / 2)
    rl.draw_text_ex(self._font_medium, unit_text, unit_pos, FONT_SIZES.engine_rpm_unit, 0, COLORS.WHITE_TRANSLUCENT)

  def _draw_steering_angle(self, rect: rl.Rectangle) -> None:
    """dp - draw the measured steering wheel angle right of the engine RPM, the minus sign hangs to the left."""
    angle = round(self.steering_angle_deg, 1)
    angle_text = f"{abs(angle):.1f}"
    angle_text_size = measure_text_cached(self._font_bold, angle_text, FONT_SIZES.engine_rpm)
    column_x = rect.x + STEER_ANGLE_COLUMN_X
    angle_center_y = rect.y + rect.height - ENGINE_RPM_OFFSET_Y
    angle_left = column_x - angle_text_size.x / 2
    angle_pos = rl.Vector2(angle_left, angle_center_y - angle_text_size.y / 2)
    rl.draw_text_ex(self._font_bold, angle_text, angle_pos, FONT_SIZES.engine_rpm, 0, COLORS.WHITE)

    if angle < 0:
      minus_size = measure_text_cached(self._font_bold, "-", FONT_SIZES.engine_rpm)
      minus_pos = rl.Vector2(angle_left - minus_size.x, angle_center_y - minus_size.y / 2)
      rl.draw_text_ex(self._font_bold, "-", minus_pos, FONT_SIZES.engine_rpm, 0, COLORS.WHITE)

    unit_text = "deg"
    unit_text_size = measure_text_cached(self._font_medium, unit_text, FONT_SIZES.engine_rpm_unit)
    unit_center_y = rect.y + rect.height - ENGINE_RPM_UNIT_OFFSET_Y
    unit_pos = rl.Vector2(column_x - unit_text_size.x / 2, unit_center_y - unit_text_size.y / 2)
    rl.draw_text_ex(self._font_medium, unit_text, unit_pos, FONT_SIZES.engine_rpm_unit, 0, COLORS.WHITE_TRANSLUCENT)
