"""dp - the pure parts of the round gauges (round_gauge.py): layouts, scale mapping, the speed limit gate and the over-limit
rule, the shader check and the keep-out boxes for other HUD texts. No raylib here, so the tests run without a display.
"""
import math
from dataclasses import dataclass

from openpilot.common.constants import CV

SWEEP_DEG = 270  # ring sweep, the gap is at the bottom
START_DEG = -SWEEP_DEG / 2  # zero of the scale, clockwise from the top
END_DEG = SWEEP_DEG / 2
BAND_OVERRUN_DEG = 5  # the band runs this far past both scale ends, so the first and last numbers sit on it
PLATE_RADIUS = 1.0  # dark plate behind the gauge, as a fraction of the outer radius R
MARKER_REACH = 1.045  # the set speed notch reaches out to this fraction of R

SPEED_LIMIT_MARGIN_MPH = 5  # "over the limit" from this much above the limit (the sign gets a red frame, the fill turns red)
SPEED_LIMIT_MARGIN_KPH = 8


@dataclass(frozen=True)
class GaugeLayout:
  speedo: tuple[float, float, float]  # centre x, centre y, outer radius; negative x / y count from the right / bottom
  tacho: tuple[float, float, float]
  dm_icon: tuple[float, float] | None = None  # centre of the driver monitoring icon on the onroad screen, None = stock place
  torque_bar_scale: float = 4.0  # the stock torque bar (torque steering only), narrower when the gauges flank it


# positions are for the 2100 x 1020 content rect of the comma three (2160 x 1080 minus the 30 px border)
LAYOUTS = {
  # flanking: speedometer at the bottom left, tachometer at the bottom right, the driver monitoring icon moves to the top left
  "C": GaugeLayout(speedo=(285, -263, 245), tacho=(-285, -263, 245), dm_icon=(150, 150), torque_bar_scale=3.0),
  # left column: speedometer above the tachometer; an alert from the bottom leaves the speed visible
  "B": GaugeLayout(speedo=(265, 255, 230), tacho=(265, -218, 200)),
}


def place(rect: tuple[float, float, float, float], x: float, y: float) -> tuple[float, float]:
  """A layout position (negative = from the right / bottom) -> screen coordinates in the rect (x, y, width, height)."""
  rx, ry, rw, rh = rect
  return (rx + (x if x >= 0 else rw + x), ry + (y if y >= 0 else rh + y))


def gauge_box(rect: tuple[float, float, float, float], gauge: tuple[float, float, float]) -> tuple[float, float, float, float]:
  """Screen box (x0, y0, x1, y1) around a gauge plate and its markers."""
  cx, cy = place(rect, gauge[0], gauge[1])
  r = gauge[2] * MARKER_REACH
  return (cx - r, cy - r, cx + r, cy + r)


def keep_out_boxes(layout: GaugeLayout, rect: tuple[float, float, float, float], with_tacho: bool) -> list[tuple[float, float, float, float]]:
  boxes = [gauge_box(rect, layout.speedo)]
  if with_tacho:
    boxes.append(gauge_box(rect, layout.tacho))
  return boxes


def scale_fraction(value: float, top: float) -> float:
  """value / top clamped to 0..1; NaN and -inf give 0, +inf gives 1."""
  if math.isnan(value) or top <= 0:
    return 0.0
  return min(max(value / top, 0.0), 1.0)


def value_angle_deg(value: float, top: float) -> float:
  """Scale value -> ring angle in degrees, clockwise from the top (START_DEG .. END_DEG)."""
  return START_DEG + SWEEP_DEG * scale_fraction(value, top)


def fill_angle_deg(value: float, top: float) -> float | None:
  """End angle of the fill, None for no fill (zero, negative or NaN). At and above the scale end the fill covers the
  band overrun too, so the last number is all on the fill."""
  if math.isnan(value) or value <= 0:
    return None
  if value >= top:
    return END_DEG + BAND_OVERRUN_DEG
  return value_angle_deg(value, top)


def display_int(value: float) -> int | None:
  """The integer the HUD shows for a value (Python round, as the stock speed), None if it is not finite."""
  return round(value) if math.isfinite(value) else None


def over_limit(speed: float, limit: int, is_metric: bool) -> bool:
  """The shown speed is at or above limit + margin (5 mph / 8 km/h). The rule uses the shown (rounded) speed, so it
  agrees with the number on the screen. No limit (0) is never over."""
  shown = display_int(speed)
  if limit <= 0 or shown is None:
    return False
  return shown >= limit + (SPEED_LIMIT_MARGIN_KPH if is_metric else SPEED_LIMIT_MARGIN_MPH)


def speed_limit_display(speed_limit_ms: float, alive: bool, valid: bool, recv_frame: int, started_frame: int, is_metric: bool) -> int:
  """carStateExt.speedLimit (m/s, 0 = none) -> the limit to show in the display unit, 0 = show nothing. Only a message of
  this drive (recv_frame >= started_frame: the SubMaster keeps the last one of the previous drive) that is alive and
  valid counts."""
  if not (alive and valid and recv_frame >= started_frame):
    return 0
  if not math.isfinite(speed_limit_ms) or speed_limit_ms <= 0:
    return 0
  return round(speed_limit_ms * (CV.MS_TO_KPH if is_metric else CV.MS_TO_MPH))


def shader_usable(shader_id: int, default_shader_id: int, locations: list[int]) -> bool:
  """raylib returns id 0 when a shader fails to compile and the default shader's id when it fails to link; a uniform the
  driver did not find has location -1. Use the shader only if none of that happened."""
  return shader_id > 0 and shader_id != default_shader_id and all(loc >= 0 for loc in locations)
