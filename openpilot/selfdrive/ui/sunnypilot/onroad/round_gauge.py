"""
Round gauges for the big onroad screen, behind the param RoundGauges: a speedometer with the set speed and the speed limit, and an
engine tachometer with the steering angle. They stand in for the speed number, the set speed box and the speed limit sign.

round_gauge_logic.py has the rules, round_gauge_face.py makes the images. This file draws them: per frame, for each gauge, one image
copied to the screen (it is opaque but for its rim), then small anti-aliased markers and a few texts.

Any exception in here turns the gauges off for the rest of the drive, logged once. The stock screen is drawn from the same frame on.
"""
import math
from collections.abc import Callable

import numpy as np
import raylib_nb as rl

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.ui.sunnypilot.onroad import round_gauge_face as face
from openpilot.selfdrive.ui.sunnypilot.onroad import round_gauge_logic as logic
from openpilot.selfdrive.ui.sunnypilot.onroad.developer_ui import DeveloperUiState, get_bottom_dev_ui_offset
from openpilot.selfdrive.ui.sunnypilot.onroad.round_gauge_logic import GaugeInputs
from openpilot.selfdrive.ui.ui_state import ui_state
from openpilot.system.ui.lib.application import gui_app, FontWeight, FONT_SCALE, font_fallback
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.lib.text_measure import measure_text_cached

SPEEDO_MPH = face.DialSpec(120, 10, 2.5)
SPEEDO_KPH = face.DialSpec(200, 20, 5)
TACHO = face.DialSpec(7, 1, 0.25, red_from=6, gap_arc=True)  # x1000 rpm
STEER_ARC_FULL_DEG = 90  # wheel angle at which the steering marker reaches the end of the tachometer's gap arc

R = logic.GAUGE_RADIUS

# distances below the dial's center
CENTER_VALUE_Y = -0.03 * R
CENTER_LABEL_Y = 0.335 * R
MAX_ROW_Y = -0.43 * R
GAP_TEXT_Y = 0.715 * R
SIGN_Y = 0.745 * R
SIGN_SIZE = (83, 103)

# text sizes as shown, after FONT_SCALE
NUMBER_TEXT = 0.149 * R  # the scale's numbers
CENTER_VALUE_TEXT = 0.745 * R
CENTER_LABEL_TEXT = 0.168 * R
GAP_TEXT = 0.373 * R
MAX_LABEL_TEXT = 0.130 * R
MAX_VALUE_TEXT = 0.29 * R
SIGN_LEGEND_TEXT = 0.205 * SIGN_SIZE[0]
SIGN_VALUE_TEXT = 0.621 * SIGN_SIZE[0]

WHITE = rl.Color(255, 255, 255, 255)
BLACK = rl.Color(0, 0, 0, 255)
LABEL = rl.Color(200, 198, 194, 255)
IDLE_TEXT = rl.Color(140, 138, 135, 255)
ENGAGED = rl.Color(128, 216, 166, 255)
DISENGAGED = rl.Color(145, 155, 149, 255)
LIMIT_ASSIST = rl.Color(0, 255, 0, 255)

CRUISE_DISABLED_CHAR = '–'
NOT_FINITE_TEXT = '---'

CAPTURE_POS = 100  # x and y on the screen, within the onroad view's scissor


def _rgb(color: rl.Color) -> face.RGB:
  return (color.r, color.g, color.b)


def _rect_tuple(rect: rl.Rectangle) -> logic.Box:
  return (rect.x, rect.y, rect.width, rect.height)


def _text_width(font: rl.Font, text: str, shown_size: float) -> float:
  return measure_text_cached(font, text, 100).x * shown_size / FONT_SCALE / 100


def _capture_text(font: rl.Font, text: str, shown_size: float) -> np.ndarray:
  """The alpha of a text, from the top of its line. It is drawn on the screen, read back, and the screen is then restored"""
  screen = rl.cpu.screen()
  scale = screen.shape[1] / gui_app.width  # not 1 only in a scaled window on a PC
  w = math.ceil(_text_width(font, text, shown_size)) + 1
  h = math.ceil(1.2 * shown_size)
  region = screen[screen.shape[0] - CAPTURE_POS - h:screen.shape[0] - CAPTURE_POS, CAPTURE_POS:CAPTURE_POS + w]
  saved = region.copy()
  try:
    region[:] = 0
    rl.draw_text_ex(font, text, rl.Vector2(CAPTURE_POS / scale, CAPTURE_POS / scale), shown_size / FONT_SCALE / scale, 0, WHITE)
    rl.cpu.screen()  # raylib batches what it draws, this has it drawn
    return region[::-1, :, 0].copy()
  finally:
    region[:] = saved


_digit_centers: dict[tuple[int, int], float] = {}


def _digit_center(font: rl.Font) -> float:
  """The vertical middle of a digit from the top of its line, as a fraction of the font size"""
  font = font_fallback(font)
  key = (font.texture.id, font.baseSize)
  if key not in _digit_centers:
    size = 100
    rows = np.flatnonzero(_capture_text(font, "0", size).max(axis=1) > 127)
    _digit_centers[key] = float(rows[0] + rows[-1] + 1) / 2 / size
  return _digit_centers[key]


def _text_mask(font: rl.Font, text: str, shown_size: float) -> np.ndarray:
  """The alpha of a text, with the middle of its digits (or capitals) in the middle"""
  mask = _capture_text(font, text, shown_size)
  half = round(shown_size * 0.45)
  middle = round(_digit_center(font) * shown_size)
  return mask[max(middle - half, 0):middle + half]


def _draw_text(font: rl.Font, text: str, shown_size: float, x: float, center_y: float, color: rl.Color, align: float = 0.5) -> None:
  """align: where x is in the text, from 0 at its left end to 1 at its right end"""
  x -= align * _text_width(font, text, shown_size)
  y = center_y - _digit_center(font) * shown_size
  rl.draw_text_ex(font, text, rl.Vector2(round(x), round(y)), shown_size / FONT_SCALE, 0, color)


def _blit(pixels: np.ndarray, x: float, y: float) -> None:
  h, w = pixels.shape
  scaled = rl.cpu.screen().shape[1] != gui_app.width
  rl.cpu.target_raylib()
  rl.cpu.blit(pixels, w, h, 4 * w, False, rl.Rectangle(0, 0, w, h), rl.Rectangle(x, y, w, h), rl.Vector2(0, 0), 0.0, WHITE, scaled)


def _blit_sprite(sprite: face.Sprite, cx: float, cy: float) -> None:
  _blit(sprite.pixels, cx + sprite.x, cy + sprite.y)


class RoundGauges:
  def __init__(self):
    self._dials: dict[face.DialSpec, face.Dial] = {}
    self._signs: dict[bool, face.Sprite] = {}
    self._boxes: list[logic.Box] = []  # the gauges on the screen, none while they are off
    self._failed_drive: float | None = None

  def render(self, rect: rl.Rectangle, get_inputs: Callable[[], GaugeInputs]) -> bool:
    """Returns False when the gauges are off or failed: the stock screen is to be drawn"""
    if not ui_state.round_gauges or self._failed_drive == ui_state.started_time:
      self._boxes = []
      return False
    try:
      self._draw(_rect_tuple(rect), get_inputs())
      return True
    except Exception:
      self._fail("drawing")
      return False

  def dm_icon_position(self, rect: rl.Rectangle) -> tuple[float, float] | None:
    """The center of the driver monitoring icon while a gauge has its stock place"""
    try:
      return logic.place(_rect_tuple(rect), logic.DM_ICON_POS) if self._boxes else None
    except Exception:
      self._fail("the driver monitoring icon's position")
      return None

  def text_x(self, x: float, y: float, width: float, height: float, rect: rl.Rectangle) -> float:
    """The x that keeps a line of text clear of the gauges"""
    try:
      return logic.clear_of_boxes(x, y, width, height, self._boxes, rect.x + rect.width / 2)
    except Exception:
      self._fail("keeping a text clear")
      return x

  def alert_circle_center(self, x: float, y: float, radius: float, rect: rl.Rectangle) -> tuple[float, float]:
    """The center that keeps sunnypilot's round alerts (standstill timer, green light) clear of the gauges"""
    try:
      return logic.circle_clear_of_boxes(x, y, radius, rect.y, self._boxes)
    except Exception:
      self._fail("keeping a round alert clear")
      return x, y

  def _fail(self, what: str) -> None:
    cloudlog.exception(f"round gauges: {what} failed, they are off for this drive")
    self._failed_drive = ui_state.started_time
    self._boxes = []
    self._dials = {}
    self._signs = {}

  def _dial(self, spec: face.DialSpec) -> face.Dial:
    if spec not in self._dials:
      font = gui_app.font(FontWeight.SEMI_BOLD)
      self._dials[spec] = face.Dial(spec, R, {label: _text_mask(font, label, NUMBER_TEXT) for label in spec.labels})
    return self._dials[spec]

  def _sign(self, over: bool) -> face.Sprite:
    if over not in self._signs:
      font = gui_app.font(FontWeight.BOLD)
      # the sign's own text, as on the road: not translated
      legend = (_text_mask(font, "SPEED", SIGN_LEGEND_TEXT), _text_mask(font, "LIMIT", SIGN_LEGEND_TEXT))
      self._signs[over] = face.speed_limit_sign(*SIGN_SIZE, legend, over)
    return self._signs[over]

  def _draw(self, rect: logic.Box, inputs: GaugeInputs) -> None:
    right_panel = ui_state.developer_ui in (DeveloperUiState.RIGHT, DeveloperUiState.BOTH)
    rect = logic.gauge_rect(rect, right_panel, get_bottom_dev_ui_offset())
    x, y = logic.place(rect, logic.SPEEDO_POS)
    centers = [(round(x), round(y))]
    self._draw_speedo(*centers[0], inputs)
    if inputs.engine_rpm is not None:
      x, y = logic.place(rect, logic.TACHO_POS)
      centers.append((round(x), round(y)))
      self._draw_tacho(*centers[1], inputs.engine_rpm, inputs.steering_angle_deg, inputs.ev_at_zero_rpm)
    self._boxes = [logic.gauge_box(center) for center in centers]

  def _draw_speedo(self, cx: int, cy: int, inputs: GaugeInputs) -> None:
    dial = self._dial(SPEEDO_KPH if inputs.is_metric else SPEEDO_MPH)
    top = dial.spec.max_value
    speed, limit = inputs.speed, inputs.speed_limit
    set_speed = logic.display_int(inputs.set_speed) if inputs.set_speed is not None else None
    over = logic.over_limit(speed, limit, inputs.is_metric)
    status_color = ENGAGED if inputs.engaged and set_speed is not None else DISENGAGED

    dial.set_fill(logic.fill_angle_deg(speed, top), logic.value_angle_deg(limit, top) if over else None)
    _blit(dial.pixels, cx - dial.size // 2, cy - dial.size // 2)
    if limit > 0:
      _blit_sprite(face.bar_marker(logic.value_angle_deg(limit, top), R, face.WHITE), cx, cy)
    if set_speed is not None:
      _blit_sprite(face.notch_marker(logic.value_angle_deg(set_speed, top), R, _rgb(status_color)), cx, cy)

    semi_bold, bold = gui_app.font(FontWeight.SEMI_BOLD), gui_app.font(FontWeight.BOLD)
    shown = logic.display_int(speed)
    _draw_text(semi_bold, str(shown) if shown is not None else NOT_FINITE_TEXT, CENTER_VALUE_TEXT, cx, cy + CENTER_VALUE_Y, WHITE)
    _draw_text(gui_app.font(FontWeight.MEDIUM), tr("km/h") if inputs.is_metric else tr("mph"), CENTER_LABEL_TEXT, cx, cy + CENTER_LABEL_Y, LABEL)

    if inputs.cruise_available:
      label, value = tr("MAX"), str(set_speed) if set_speed is not None else CRUISE_DISABLED_CHAR
      value_color = DISENGAGED if set_speed is None else LIMIT_ASSIST if inputs.limit_assist else WHITE
      label_width = _text_width(semi_bold, label, MAX_LABEL_TEXT) + 0.05 * R
      left = cx - (label_width + _text_width(bold, value, MAX_VALUE_TEXT)) / 2
      _draw_text(semi_bold, label, MAX_LABEL_TEXT, left, cy + MAX_ROW_Y, status_color, 0)
      _draw_text(bold, value, MAX_VALUE_TEXT, left + label_width, cy + MAX_ROW_Y, value_color, 0)

    if limit > 0:
      _blit_sprite(self._sign(over), cx, round(cy + SIGN_Y))
      size = min(SIGN_VALUE_TEXT, SIGN_VALUE_TEXT * 0.84 * SIGN_SIZE[0] / _text_width(bold, str(limit), SIGN_VALUE_TEXT))
      _draw_text(bold, str(limit), size, cx, cy + SIGN_Y + 0.18 * SIGN_SIZE[1], BLACK)

  def _draw_tacho(self, cx: int, cy: int, rpm: float, angle: float | None, ev_at_zero_rpm: bool) -> None:
    dial = self._dial(TACHO)
    on = logic.engine_on(rpm) or not ev_at_zero_rpm
    if on:
      dial.set_fill(logic.fill_angle_deg(rpm / 1000, dial.spec.max_value))
    _blit(dial.pixels if on else dial.dimmed, cx - dial.size // 2, cy - dial.size // 2)
    if angle is not None:
      _blit_sprite(face.gap_marker(-angle / STEER_ARC_FULL_DEG, R, face.WHITE), cx, cy)

    shown = f"{rpm / 1000:.1f}" if math.isfinite(rpm) else NOT_FINITE_TEXT
    value, label, color, label_color = (shown, "×1000 rpm", WHITE, LABEL) if on else ("EV", tr("engine off"), IDLE_TEXT, IDLE_TEXT)
    _draw_text(gui_app.font(FontWeight.SEMI_BOLD), value, CENTER_VALUE_TEXT, cx, cy + CENTER_VALUE_Y, color)
    _draw_text(gui_app.font(FontWeight.MEDIUM), label, CENTER_LABEL_TEXT, cx, cy + CENTER_LABEL_Y, label_color)
    if angle is not None:
      self._draw_angle(angle, cx, cy + GAP_TEXT_Y)

  @staticmethod
  def _draw_angle(angle: float, cx: float, cy: float) -> None:
    """The wheel angle, centered without its minus sign: that hangs left, so the digits don't jump when the sign changes"""
    font = gui_app.font(FontWeight.SEMI_BOLD)
    if not math.isfinite(angle):
      _draw_text(font, NOT_FINITE_TEXT, GAP_TEXT, cx, cy, WHITE)
      return
    angle = round(angle, 1)
    # one size below 100 degrees and one from there on, so that the longest text of each fits the gap
    widest = _text_width(font, "-888.8°" if abs(angle) >= 100 else "-88.8°", GAP_TEXT)
    size = GAP_TEXT * min(1.0, R / widest)
    text = f"{abs(angle):.1f}°"
    left = cx - _text_width(font, text, size) / 2
    _draw_text(font, text, size, left, cy, WHITE, 0)
    if angle < 0:
      _draw_text(font, "-", size, left, cy, WHITE, 1)


round_gauges = RoundGauges()
