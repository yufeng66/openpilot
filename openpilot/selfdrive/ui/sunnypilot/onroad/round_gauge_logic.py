"""
The rules of the round gauges (round_gauge.py) that need no display: layout, scale mapping, speed limit gate, over-limit rule.
"""
import math
from dataclasses import dataclass

from openpilot.common.constants import CV

SWEEP_DEG = 270  # ring sweep, the gap is at the bottom
START_DEG = -SWEEP_DEG / 2  # zero of the scale, clockwise from the top
END_DEG = SWEEP_DEG / 2
BAND_OVERRUN_DEG = 5  # the band runs this far past both scale ends, so the first and last numbers sit on it
MARKER_REACH = 1.045  # the set speed notch reaches out to this fraction of the radius

ENGINE_RPM_OFF = 50  # below this the engine is off (a hybrid that drives electrically)

SPEED_LIMIT_MARGIN_MPH = 5  # "over the limit" from this much above it: the sign gets a red frame, the fill turns red
SPEED_LIMIT_MARGIN_KPH = 8

RIGHT_PANEL_WIDTH = 230  # the developer UI's column at the right edge
TEXT_MARGIN = 20
ALERT_CIRCLE_Y = 336  # sunnypilot's round alerts, below the top of the onroad rect while the tachometer has their stock place

Box = tuple[float, float, float, float]


@dataclass(frozen=True)
class GaugeInputs:
  """What the gauges show, in the display unit. None: the car does not have it, or not now"""
  speed: float
  is_metric: bool = False
  engaged: bool = False
  cruise_available: bool = True
  set_speed: float | None = None
  limit_assist: bool = False  # the speed limit assist drives the set speed: it is shown in green
  speed_limit: int = 0  # 0: none
  engine_rpm: float | None = None  # None: no tachometer
  ev_at_zero_rpm: bool = True  # engine off: a hybrid shows EV, a car whose engine stops at standstill the number 0.0
  steering_angle_deg: float | None = None  # shown in the tachometer, positive = left


# "layout C", for the 2100 x 1020 content rect of the comma three: speedometer bottom left, tachometer bottom right, the driver
# monitoring icon top left. negative = from the right / bottom
GAUGE_RADIUS = 245
SPEEDO_POS = (285, -263)
TACHO_POS = (-285, -263)
DM_ICON_POS = (150, 150)


def place(rect: Box, pos: tuple[float, float]) -> tuple[float, float]:
  """A layout position -> screen coordinates in the rect (x, y, width, height)"""
  x, y = pos
  rx, ry, rw, rh = rect
  return (rx + (x if x >= 0 else rw + x), ry + (y if y >= 0 else rh + y))


def gauge_rect(rect: Box, right_panel: bool, bottom_panel_height: float) -> Box:
  """The part of the onroad rect the developer UI leaves for the gauges"""
  x, y, w, h = rect
  return (x, y, w - (RIGHT_PANEL_WIDTH if right_panel else 0), h - bottom_panel_height)


def gauge_box(center: tuple[float, float]) -> Box:
  """Screen box (x0, y0, x1, y1) around a gauge and its markers"""
  cx, cy = center
  r = GAUGE_RADIUS * MARKER_REACH
  return (cx - r, cy - r, cx + r, cy + r)


def clear_of_boxes(x: float, y: float, width: float, height: float, boxes: list[Box], center_x: float) -> float:
  """The x of a line of text at (x, y), moved sideways out of a gauge box it would overlap, towards the screen's center"""
  for x0, y0, x1, y1 in boxes:
    if x < x1 and x + width > x0 and y < y1 and y + height > y0:
      x = x1 + TEXT_MARGIN if (x0 + x1) / 2 < center_x else x0 - TEXT_MARGIN - width
  return x


def circle_clear_of_boxes(x: float, y: float, radius: float, rect_y: float, boxes: list[Box]) -> tuple[float, float]:
  """The center of a round alert at (x, y), moved up and left of the gauge it would overlap"""
  for x0, y0, x1, y1 in boxes:
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    distance = radius + (x1 - x0) / 2
    if math.hypot(x - cx, y - cy) < distance:
      y = rect_y + ALERT_CIRCLE_Y
      x = min(x, cx - math.sqrt(max(distance ** 2 - (cy - y) ** 2, 0.0)))
  return x, y


def value_angle_deg(value: float, top: float) -> float:
  """Scale value -> ring angle in degrees, clockwise from the top (START_DEG .. END_DEG). NaN is at the start"""
  if math.isnan(value) or top <= 0:
    return START_DEG
  return START_DEG + SWEEP_DEG * min(max(value / top, 0.0), 1.0)


def fill_angle_deg(value: float, top: float) -> float | None:
  """End angle of the fill, None for no fill (zero, negative or NaN). From the scale's end on, the fill covers the band
  overrun too, so the last number is all on the fill"""
  if math.isnan(value) or value <= 0:
    return None
  if value >= top:
    return END_DEG + BAND_OVERRUN_DEG
  return value_angle_deg(value, top)


def display_int(value: float) -> int | None:
  """The integer shown for a value (Python round, like the stock speed), None if it is not finite"""
  return round(value) if math.isfinite(value) else None


def engine_on(rpm: float) -> bool:
  return math.isfinite(rpm) and rpm >= ENGINE_RPM_OFF


def over_limit(speed: float, limit: int, is_metric: bool) -> bool:
  """The shown (rounded) speed is at or above limit + margin, so the rule agrees with the number on the screen"""
  shown = display_int(speed)
  if limit <= 0 or shown is None:
    return False
  return shown >= limit + (SPEED_LIMIT_MARGIN_KPH if is_metric else SPEED_LIMIT_MARGIN_MPH)


def speed_limit_display(speed_limit_ms: float, current: bool, is_metric: bool) -> int:
  """The car's speed limit (m/s, 0 = none) -> the limit to show in the display unit, 0 = show nothing. current: from a live
  and valid message of this drive"""
  if not current or not math.isfinite(speed_limit_ms) or speed_limit_ms <= 0:
    return 0
  return round(speed_limit_ms * (CV.MS_TO_KPH if is_metric else CV.MS_TO_MPH))
