"""
The pixels of the round gauges, made with numpy: no display needed.

The UI draws on the CPU, without shaders, and there a blended pixel costs much more than a copied one. So a dial is an opaque
image that is only copied to the screen: a complete idle dial and a complete filled dial are made once, and the shown image
changes from one to the other just where the fill's edge moved since the last frame.

Images are packed premultiplied RGBA (uint32, r in the low byte), as rl.cpu.blit takes them. Edges are anti-aliased by the
distance of the pixel's center to them.
"""
import functools
import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np

from openpilot.selfdrive.ui.sunnypilot.onroad.round_gauge_logic import BAND_OVERRUN_DEG, END_DEG, MARKER_REACH, value_angle_deg

RGB = tuple[int, int, int]

# ring geometry as fractions of the outer radius
BAND_INNER = 0.68  # the center disc fills the inside
DISC_EDGE_W = 0.012
TICK_MAJOR = (0.09, 0.017)  # length, width
TICK_MINOR = (0.045, 0.009)
NUMBER_RADIUS = 0.79
GAP_ARC_RADIUS = 0.955  # thin arc in the bottom gap
GAP_ARC_W = 0.02
GAP_ARC_HALF_DEG = 36  # half sweep of the gap arc around the bottom

ORANGE: RGB = (255, 74, 18)
OVER_TINT = (1.0, 0.62, 0.70)  # turns the orange fill red above the speed limit
IDLE_BRIGHTNESS = 0.45  # of the tachometer while the engine is off
BAND: RGB = (58, 54, 51)
DISC: RGB = (10, 10, 10)
PLATE: RGB = (14, 13, 12)
BLACK: RGB = (0, 0, 0)
WHITE: RGB = (255, 255, 255)
TICK: RGB = (238, 236, 232)
TICK_DIM: RGB = (150, 146, 142)
TICK_ON_FILL: RGB = (40, 16, 6)
RED_ZONE: RGB = (255, 64, 52)
GAP_TRACK: RGB = (105, 100, 96)
SIGN_RED: RGB = (255, 52, 40)
MARKER_OUTLINE_ALPHA = 200 / 255

NO_FILL_DEG = -200.0  # before the band's start


@dataclass(frozen=True)
class DialSpec:
  max_value: float
  label_step: float
  minor_step: float
  red_from: float | None = None
  gap_arc: bool = False

  @property
  def labels(self) -> list[str]:
    return [f"{i * self.label_step:g}" for i in range(round(self.max_value / self.label_step) + 1)]


@dataclass(frozen=True)
class Sprite:
  """An image and where its top left goes, from the dial's center"""
  pixels: np.ndarray
  x: int
  y: int


def _coverage(distance: np.ndarray) -> np.ndarray:
  """How much of a pixel is inside an edge, from its center's distance inwards"""
  return np.clip(distance + 0.5, 0.0, 1.0)


def _paint(image: np.ndarray, coverage: np.ndarray, color: RGB) -> None:
  image += coverage[..., None] * (np.array(color, dtype=np.float32) - image)


def _pack(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
  """float color 0-255 and alpha 0-1 -> packed premultiplied pixels"""
  out = np.empty((*alpha.shape, 4), dtype=np.uint8)
  out[..., :3] = np.rint(np.clip(rgb, 0, 255) * alpha[..., None])
  out[..., 3] = np.rint(255 * alpha)
  return out.view(np.uint32)[..., 0]


def _offsets(x0: int, y0: int, width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
  """The pixel centers of a window at (x0, y0), from the dial's center"""
  dy, dx = np.mgrid[y0:y0 + height, x0:x0 + width].astype(np.float32) + 0.5
  return dx, dy


def _paint_tick(image: np.ndarray, radius: float, deg: float, length: float, width: float, color: RGB) -> None:
  center = image.shape[0] // 2
  sin, cos = math.sin(math.radians(deg)), math.cos(math.radians(deg))
  ends = np.array([[(radius - length) * sin, -(radius - length) * cos], [radius * sin, -radius * cos]])
  x0, y0 = np.floor(ends.min(axis=0) - width - 1).astype(int)
  x1, y1 = np.ceil(ends.max(axis=0) + width + 1).astype(int)
  x0, y0, x1, y1 = max(x0, -center), max(y0, -center), min(x1, center), min(y1, center)
  dx, dy = _offsets(x0, y0, x1 - x0, y1 - y0)
  along = dx * sin - dy * cos
  across = np.abs(dx * cos + dy * sin)
  _paint(image[y0 + center:y1 + center, x0 + center:x1 + center], _coverage(width / 2 - across) * _coverage(along - (radius - length)), color)


def _paint_mask(image: np.ndarray, mask: np.ndarray, cx: float, cy: float, color: RGB) -> None:
  h, w = mask.shape
  x, y = round(cx - w / 2), round(cy - h / 2)
  _paint(image[y:y + h, x:x + w], mask / 255, color)


class Dial:
  """A dial whose shown image follows the fill. label_masks: the alpha of each scale number, its middle in the mask's middle"""

  def __init__(self, spec: DialSpec, radius: float, label_masks: Mapping[str, np.ndarray]):
    self.spec = spec
    self.size = 2 * math.ceil(radius + 1)
    center = self.size // 2
    dx, dy = _offsets(-center, -center, self.size, self.size)
    r = np.hypot(dx, dy)
    deg = np.degrees(np.arctan2(dx, -dy))
    arc = np.radians(1) * r  # px per degree

    alpha = _coverage(radius - r)
    face = np.empty((self.size, self.size, 3), dtype=np.float32)
    face[:] = PLATE
    inner = radius * BAND_INNER
    _paint(face, _coverage(inner - r), BLACK)
    _paint(face, _coverage(inner - radius * DISC_EDGE_W - r), DISC)
    if spec.gap_arc:
      middle, half = radius * GAP_ARC_RADIUS, radius * GAP_ARC_W / 2
      _paint(face, _coverage(half - np.abs(r - middle)) * _coverage((GAP_ARC_HALF_DEG - 180 + np.abs(deg)) * arc), GAP_TRACK)
    band = _coverage(r - inner) * _coverage((END_DEG + BAND_OVERRUN_DEG - np.abs(deg)) * arc)

    idle = self._scale(face, band, radius, label_masks, filled=False)
    filled = self._scale(face, band, radius, label_masks, filled=True)
    self._idle = _pack(idle, alpha)
    self._filled = _pack(filled, alpha).ravel()
    self._filled_over = _pack(filled * np.array(OVER_TINT, dtype=np.float32), alpha).ravel()
    self.dimmed = _pack(idle * IDLE_BRIGHTNESS, alpha)
    self.pixels = self._idle.copy()

    # the band's pixels in the order the fill reaches them
    band_pixels = np.flatnonzero(self._idle.ravel() != self._filled)
    band_deg = deg.ravel()[band_pixels]
    order = np.argsort(band_deg)
    self._band_pixels = band_pixels[order]
    self._band_deg = band_deg[order]
    self._band_arc = arc.ravel()[self._band_pixels]
    self._edge_deg = math.degrees(1.0 / inner)  # the fill's edge is blended over less than this to each side
    self._fill_deg = NO_FILL_DEG
    self._over_deg: float | None = None

  def _scale(self, face: np.ndarray, band: np.ndarray, radius: float, label_masks: Mapping[str, np.ndarray], filled: bool) -> np.ndarray:
    image = face.copy()
    _paint(image, band, ORANGE if filled else BAND)
    spec, center = self.spec, self.size / 2
    per_label = round(spec.label_step / spec.minor_step)
    for i in range(round(spec.max_value / spec.minor_step) + 1):
      value = i * spec.minor_step
      deg = value_angle_deg(value, spec.max_value)
      major = i % per_label == 0
      red = spec.red_from is not None and value >= spec.red_from
      color = TICK_ON_FILL if filled else RED_ZONE if red else TICK if major else TICK_DIM
      length, width = TICK_MAJOR if major else TICK_MINOR
      _paint_tick(image, radius, deg, length * radius, width * radius, color)
      if major:
        a = math.radians(deg)
        _paint_mask(image, label_masks[f"{value:g}"], center + NUMBER_RADIUS * radius * math.sin(a),
                    center - NUMBER_RADIUS * radius * math.cos(a), color)
    return image

  def set_fill(self, fill_deg: float | None, over_deg: float | None = None) -> None:
    """Fill the band up to an angle (None: not at all), in red from over_deg on"""
    fill = NO_FILL_DEG if fill_deg is None else fill_deg
    if fill == self._fill_deg and over_deg == self._over_deg:
      return
    lo, hi = min(fill, self._fill_deg) - self._edge_deg, max(fill, self._fill_deg) + self._edge_deg
    if over_deg != self._over_deg:
      lo = NO_FILL_DEG
    self._fill_deg, self._over_deg = fill, over_deg

    changed = slice(*np.searchsorted(self._band_deg, (lo, hi)))
    pixels = self._band_pixels[changed]
    deg = self._band_deg[changed]
    filled = self._filled[pixels]
    if over_deg is not None:
      filled = np.where(deg > over_deg, self._filled_over[pixels], filled)
    idle = self._idle.ravel()[pixels]
    coverage = _coverage((fill - deg) * self._band_arc[changed])
    shown = np.where(coverage == 1, filled, idle)
    edge = np.flatnonzero((coverage > 0) & (coverage < 1))
    a, b = (c[edge].view(np.uint8).reshape(-1, 4).astype(np.float32) for c in (idle, filled))
    shown[edge] = np.rint(a + coverage[edge, None] * (b - a)).astype(np.uint8).view(np.uint32)[:, 0]
    self.pixels.ravel()[pixels] = shown


@functools.lru_cache(maxsize=64)
def _marker(deg: float, r_in: float, r_out: float, half_in: float, half_out: float, color: RGB, outline: float) -> Sprite:
  """A bar across the ring, half_in wide to each side at its inner end and half_out at its outer end, outlined in black"""
  sin, cos = math.sin(math.radians(deg)), math.cos(math.radians(deg))
  corners = np.array([(r * sin + side * cos, -r * cos + side * sin)
                      for r, half in ((r_in - outline, half_in + outline), (r_out + outline, half_out + outline)) for side in (-half, half)])
  x0, y0 = np.floor(corners.min(axis=0) - 1).astype(int)
  x1, y1 = np.ceil(corners.max(axis=0) + 1).astype(int)
  dx, dy = _offsets(x0, y0, x1 - x0, y1 - y0)
  along = dx * sin - dy * cos
  across = np.abs(dx * cos + dy * sin)

  def bar(grow: float, half_grow_in: float) -> np.ndarray:
    lo, hi = r_in - grow, r_out + grow
    half = np.interp(along, (lo, hi), (half_in + half_grow_in, half_out + outline * (grow > 0)))
    return _coverage(half - across) * _coverage(along - lo) * _coverage(hi - along)

  # a notch's outline comes to a point as well
  black = bar(outline, outline if half_in > 0 else 0.0) * MARKER_OUTLINE_ALPHA
  colored = bar(0.0, 0.0)
  alpha = colored + black * (1 - colored)
  rgb = np.array(color, dtype=np.float32) * (colored / np.maximum(alpha, 1e-6))[..., None]
  return Sprite(np.ascontiguousarray(_pack(rgb, alpha)), int(x0), int(y0))


def notch_marker(deg: float, radius: float, color: RGB) -> Sprite:
  """A triangle pointing in from the ring's outer edge"""
  return _marker(round(deg, 1), 0.875 * radius, MARKER_REACH * radius, 0.0, 0.055 * radius, color, 3.0)


def bar_marker(deg: float, radius: float, color: RGB) -> Sprite:
  """A thin bar across the whole ring"""
  return _marker(round(deg, 1), BAND_INNER * radius, 1.03 * radius, 0.011 * radius, 0.011 * radius, color, 2.5)


def gap_marker(position: float, radius: float, color: RGB) -> Sprite:
  """A short bar on the gap arc, position -1 (its left end) to 1"""
  position = 0.0 if math.isnan(position) else min(max(position, -1.0), 1.0)
  return _marker(round(180 - GAP_ARC_HALF_DEG * position, 1), (GAP_ARC_RADIUS - 0.045) * radius, (GAP_ARC_RADIUS + 0.045) * radius,
                 0.017 * radius, 0.017 * radius, color, 2.5)


def speed_limit_sign(width: int, height: int, legend_masks: tuple[np.ndarray, np.ndarray], over: bool) -> Sprite:
  """A blank US speed limit sign, from its center. over: with a red frame"""
  pad = round(0.1 * width)
  w, h = width + 2 * pad, height + 2 * pad
  dx, dy = np.abs(_offsets(-w // 2, -h // 2, w, h))

  def box(inset: float, corner: float) -> np.ndarray:
    qx, qy = dx - (width / 2 - inset - corner), dy - (height / 2 - inset - corner)
    return _coverage(corner - np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) - np.minimum(np.maximum(qx, qy), 0))

  image = np.empty((h, w, 3), dtype=np.float32)
  image[:] = SIGN_RED if over else WHITE
  alpha = box(-0.075 * width, 0.13 * width) if over else box(0, 0.08 * width)
  _paint(image, box(0, 0.08 * width), WHITE)
  line = 0.045 * width
  _paint(image, box(0.6 * line, 0.075 * width), BLACK)
  _paint(image, box(1.6 * line, 0.05 * width), WHITE)
  for mask, y in zip(legend_masks, (0.20, 0.36), strict=True):
    _paint_mask(image, mask, w / 2, pad + y * height, BLACK)
  return Sprite(_pack(image, alpha), -w // 2, -h // 2)
