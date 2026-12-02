"""dp - round "instrument cluster" gauges for the big (comma three) onroad HUD: a speedometer and an engine tachometer.

The style follows a classic two-dial cluster: a wide dark ring band with ticks and numbers, an orange fill from zero to the
current value, the numbers and ticks on the filled part drawn dark, a near-black centre disc with the big value, and a
small readout in the gap at the bottom of the ring (the speed limit sign; the steering wheel angle).

Drawing cost and edge quality:
- The static parts of each dial (plate, band, ticks, numbers, centre disc) are drawn once at start-up into two cached
  textures: an "idle" face and an "active" (filled) face. They are drawn at SUPERSAMPLE times the size and halved in
  exact 2:1 steps, so every edge is anti-aliased whether or not the display has multisampling. The faces hold digits
  only; every word (units, labels) is drawn per frame, so a language change needs no rebuild.
- Per frame one quad per dial is drawn with a small shader: it shows the active face inside the fill sector and the
  idle face outside it, with an analytic one-pixel soft edge, and it draws the ring markers (cruise set speed, speed
  limit, steering) analytically as well. Only the centre numbers and the gap texts are drawn as text per frame.
- The cached textures are premultiplied (see _begin_premultiplied_output) and are drawn with BLEND_ALPHA_PREMULTIPLY.
- If the shader is not usable, a plain fallback draws the idle face, a thin fill strip and simple markers.
- Any exception at start-up, in a frame, or in the two functions other renderers call (dm_icon_position,
  lead_text_keep_out) turns the gauges off for the rest of the run (logged once); the HUD then draws its stock text
  readouts and the stock torque bar (hud_renderer.py).

Not covered: a non-Honda car with angle steering gets no steering angle readout in the gauge layouts (the angle sits
in the tachometer, which only Honda cars have; no such car runs this fork).
"""
import math
from dataclasses import dataclass

import pyray as rl

from openpilot.common.swaglog import cloudlog
from openpilot.selfdrive.ui.ui_state import ui_state, UIStatus
from openpilot.system.ui.lib.application import gui_app, FontWeight, FONT_SCALE, GL_VERSION, font_fallback
from openpilot.system.ui.lib.multilang import tr
from openpilot.system.ui.lib.text_measure import measure_text_cached
from dragonpilot.selfdrive.ui.onroad.round_gauge_logic import (LAYOUTS, GaugeLayout, START_DEG, END_DEG, BAND_OVERRUN_DEG, PLATE_RADIUS,
                                                               MARKER_REACH, display_int, fill_angle_deg, keep_out_boxes, over_limit,
                                                               place, shader_usable, value_angle_deg)

# Which layout the HUD uses: "C" (flanking, the default) or "B" (left column). None keeps the stock text HUD.
GAUGE_LAYOUT: str | None = "C"

SPEEDO_MAX_MPH = 120  # end of the speedometer scale, mph
SPEEDO_MAX_KPH = 200  # end of the speedometer scale, km/h
TACHO_MAX_KRPM = 7  # end of the tachometer scale, x1000 rpm
TACHO_RED_KRPM = 6  # red zone from here (2.0 L Atkinson hybrid engine, power peak at 6200 rpm)
ENGINE_RPM_OFF = 50  # below this the engine is off (EV drive of the hybrid)
STEER_ARC_FULL_DEG = 90  # wheel angle at which the steering marker reaches the end of the tachometer's gap arc

SUPERSAMPLE = 4  # power of two; the faces are drawn at this scale and halved to 1x

# ring geometry as fractions of the outer radius R
BAND_INNER = 0.68  # band from 0.68 R to R; the centre disc fills the inside
TICK_MAJOR_LEN = 0.09
TICK_MINOR_LEN = 0.045
TICK_MAJOR_W = 0.017
TICK_MINOR_W = 0.009
NUMBER_RADIUS = 0.79
GAP_ARC_RADIUS = 0.955  # thin arc in the bottom gap
GAP_ARC_W = 0.02
GAP_ARC_HALF_DEG = 36  # half sweep of the gap arc around the bottom
GAP_TEXT_Y = 0.715  # centre of the gap readout below the gauge centre
CENTER_VALUE_Y = -0.03
CENTER_LABEL_Y = 0.335
MAX_ROW_Y = -0.43  # "MAX 72" row inside the speedometer disc
SIGN_W, SIGN_H = 0.34, 0.42  # speed limit sign, centred in the speedometer gap
SIGN_Y = 0.745
FALLBACK_FILL_W = 0.05  # without the shader: the fill is a strip of this width on the inner edge of the band

# Text sizes: the font size the screen shows, as a fraction of R. The app multiplies every font size by FONT_SCALE
# (1.16 on the comma three, 1.242 with BIG=1 on a PC), so text() divides by it: the text looks the same either way.
NUMBER_TEXT = 0.149  # ring numbers
CENTER_VALUE_TEXT = 0.745  # big centre number
CENTER_LABEL_TEXT = 0.168  # "mph", "×1000 rpm"
GAP_TEXT = 0.373  # steering angle in the tachometer gap
MAX_LABEL_TEXT = 0.130
MAX_VALUE_TEXT = 0.211
SIGN_LEGEND_TEXT = 0.205  # "SPEED" / "LIMIT", as a fraction of the sign width
SIGN_VALUE_TEXT = 0.621  # the limit, as a fraction of the sign width

# colours; the band and the disc stay a little translucent over the camera view
ORANGE = rl.Color(255, 74, 18, 255)
BAND = rl.Color(58, 54, 51, 250)
DISC = rl.Color(10, 10, 10, 245)
PLATE = rl.Color(14, 13, 12, 245)
DISC_EDGE = rl.Color(0, 0, 0, 255)
TICK = rl.Color(238, 236, 232, 255)
TICK_DIM = rl.Color(150, 146, 142, 255)
TICK_ON_FILL = rl.Color(40, 16, 6, 255)
RED_ZONE = rl.Color(255, 64, 52, 255)
LABEL = rl.Color(200, 198, 194, 255)
GAP_TRACK = rl.Color(105, 100, 96, 255)
WHITE = rl.Color(255, 255, 255, 255)
SIGN_RED = rl.Color(255, 52, 40, 255)
OVER_RED = rl.Color(255, 46, 13, 255)  # the fallback's fill above the limit
ENGAGED = rl.Color(128, 216, 166, 255)
DISENGAGED = rl.Color(145, 155, 149, 255)
MARKER_OUTLINE = rl.Color(0, 0, 0, 200)
OVER_TINT = (1.0, 0.62, 0.70, 1.0)  # multiplies the orange fill above the speed limit: ORANGE -> red
IDLE_TINT = 0.45  # brightness of the tachometer face while the engine is off
IDLE_TEXT = rl.Color(140, 138, 135, 255)

CRUISE_DISABLED_CHAR = '–'
NOT_FINITE_TEXT = '---'
MAX_MARKERS = 6
UNIFORMS = ("activeFace", "faceSize", "fillAngle", "overAngle", "overTint", "markerGeom", "markerWidth", "markerColor")

_VS = GL_VERSION + """
in vec3 vertexPosition;
in vec2 vertexTexCoord;
in vec4 vertexColor;
uniform mat4 mvp;
out vec2 fragTexCoord;
out vec4 fragColor;
void main() {
  fragTexCoord = vertexTexCoord;
  fragColor = vertexColor;
  gl_Position = mvp * vec4(vertexPosition, 1.0);
}
"""

_FS = GL_VERSION + """
in vec2 fragTexCoord;
in vec4 fragColor;             // tint: dims the faces (engine off), not the markers
uniform sampler2D texture0;    // idle face (premultiplied)
uniform sampler2D activeFace;  // filled face (premultiplied)
uniform vec2 faceSize;         // px
uniform float fillAngle;       // rad, clockwise from the top
uniform float overAngle;       // the fill above this angle is multiplied by overTint
uniform vec4 overTint;
uniform vec4 markerGeom[6];    // angle (rad), inner radius, outer radius (px)
uniform vec4 markerWidth[6];   // half width at the inner and at the outer radius (px)
uniform vec4 markerColor[6];   // premultiplied, alpha 0 = unused
out vec4 finalColor;
const float PI = 3.14159265;
void main() {
  vec2 p = (fragTexCoord - 0.5) * faceSize;
  float r = length(p);
  float a = atan(p.x, -p.y);
  vec4 base = texture(texture0, fragTexCoord);
  vec4 act = texture(activeFace, fragTexCoord);
  act *= mix(vec4(1.0), overTint, clamp((a - overAngle) * r + 0.5, 0.0, 1.0));
  vec4 col = mix(base, act, clamp((fillAngle - a) * r + 0.5, 0.0, 1.0)) * fragColor;
  for (int i = 0; i < 6; i++) {
    vec4 g = markerGeom[i];
    float da = mod(a - g.x + PI, 2.0 * PI) - PI;
    float t = clamp((r - g.y) / max(g.z - g.y, 0.001), 0.0, 1.0);
    float hw = mix(markerWidth[i].x, markerWidth[i].y, t);
    float cov = clamp(hw - abs(da) * r + 0.5, 0.0, 1.0) * clamp(r - g.y + 0.5, 0.0, 1.0) * clamp(g.z - r + 0.5, 0.0, 1.0);
    col = markerColor[i] * cov + col * (1.0 - markerColor[i].a * cov);
  }
  finalColor = col;
}
"""

_GL_ONE = 1
_GL_SRC_ALPHA = 0x0302
_GL_ONE_MINUS_SRC_ALPHA = 0x0303
_GL_FUNC_ADD = 0x8006

# the layout of the gauges that are running; None before they are built and after a failure turned them off
_active_layout: GaugeLayout | None = None


@dataclass(frozen=True)
class DialSpec:
  max_value: float
  label_step: float
  minor_step: float
  red_from: float | None = None


SPEEDO_MPH = DialSpec(SPEEDO_MAX_MPH, 10, 2.5)
SPEEDO_KPH = DialSpec(SPEEDO_MAX_KPH, 20, 5)
TACHO = DialSpec(TACHO_MAX_KRPM, 1, 0.25, red_from=TACHO_RED_KRPM)


def _rect_tuple(rect: rl.Rectangle) -> tuple[float, float, float, float]:
  return (rect.x, rect.y, rect.width, rect.height)


def _tacho_shown() -> bool:
  return ui_state.CP is not None and ui_state.CP.brand == "honda"


def _fail(what: str) -> None:
  """Turn the gauges off after an exception (call it from an except block): log it and clear _active_layout. Only the
  first failure logs, as every gauge entry point returns early once the gauges are off. The HUD sees it on its next
  render() and draws its text readouts from then on."""
  global _active_layout
  _active_layout = None
  cloudlog.exception(f"dp round gauges: {what} failed, the HUD falls back to its text readouts")


def dm_icon_position(rect: rl.Rectangle) -> tuple[float, float] | None:
  """Centre of the driver monitoring icon on the onroad screen if the running gauge layout moves it, else None.
  Called by another renderer (driver_state.py), so it never raises: an exception turns the gauges off."""
  if _active_layout is None or _active_layout.dm_icon is None:
    return None
  try:
    return place(_rect_tuple(rect), *_active_layout.dm_icon)
  except Exception:
    _fail("the driver monitoring icon position")
    return None


def lead_text_keep_out(rect: rl.Rectangle) -> list[tuple[float, float, float, float]] | None:
  """Screen boxes of the running gauges for the lead readout to stay clear of; None when the gauges are not running.
  Called by another renderer (model_renderer.py), so it never raises: an exception turns the gauges off."""
  if _active_layout is None:
    return None
  try:
    return keep_out_boxes(_active_layout, _rect_tuple(rect), _tacho_shown())
  except Exception:
    _fail("the lead readout keep-out")
    return None


def _polar(cx: float, cy: float, r: float, deg: float) -> rl.Vector2:
  a = math.radians(deg)
  return rl.Vector2(cx + r * math.sin(a), cy - r * math.cos(a))


def _ring(cx, cy, r_in, r_out, deg0, deg1, color):
  # raylib angles: 0 = +x, clockwise on screen; ours: 0 = up, clockwise
  segments = max(8, int(abs(deg1 - deg0) * 1.5))
  rl.draw_ring(rl.Vector2(cx, cy), r_in, r_out, deg0 - 90, deg1 - 90, segments, color)


_cap_center_ratio: dict[tuple[int, int], float] = {}


def _font_cap_center(font: rl.Font, size: float) -> float:
  """Distance from the top of a text line to the vertical centre of a digit, for draw_text_ex at this font size.
  font_fallback first: after a language change the cached Font structs of the widgets point to unloaded glyph data."""
  font = font_fallback(font)
  key = (font.texture.id, font.baseSize)
  ratio = _cap_center_ratio.get(key)
  if ratio is None:
    glyph = rl.get_glyph_info(font, ord('0'))
    rec = rl.get_glyph_atlas_rec(font, ord('0'))
    ratio = (glyph.offsetY + rec.height / 2) / font.baseSize
    _cap_center_ratio[key] = ratio
  return ratio * size * FONT_SCALE


def text(font: rl.Font, s: str, shown_size: float, cx: float, cy: float, color: rl.Color, align: str = "center") -> float:
  """Draw s at the font size shown_size on screen (see the text sizes above), the digit centre at cy; align is the
  anchor of cx ("center", "left", "right"). Returns the width."""
  size = shown_size / FONT_SCALE
  width = measure_text_cached(font, s, size).x
  x = cx - width / 2 if align == "center" else (cx if align == "left" else cx - width)
  rl.draw_text_ex(font, s, rl.Vector2(round(x), round(cy - _font_cap_center(font, size))), size, 0, color)
  return width


def text_width(font: rl.Font, s: str, shown_size: float) -> float:
  return measure_text_cached(font, s, shown_size / FONT_SCALE).x


def _begin_premultiplied_output():
  # colour: normal alpha blending; alpha: accumulates as coverage. Over a transparent target this writes premultiplied
  # colour, over an opaque one it writes the normal blend with alpha 1.
  rl.rl_set_blend_factors_separate(_GL_SRC_ALPHA, _GL_ONE_MINUS_SRC_ALPHA, _GL_ONE, _GL_ONE_MINUS_SRC_ALPHA, _GL_FUNC_ADD, _GL_FUNC_ADD)
  rl.begin_blend_mode(rl.BlendMode.BLEND_CUSTOM_SEPARATE)


def render_supersampled(width: int, height: int, draw) -> rl.Texture:
  """Draw draw(scale) into a SUPERSAMPLE x render texture, halve it in exact 2:1 bilinear steps (a box filter) and
  return a 1x premultiplied texture. Call outside of a frame (at start-up): it switches render targets. On an
  exception the render target is restored and the render textures are unloaded before it propagates."""
  targets: list = []
  in_texture_mode = False
  try:
    scale = SUPERSAMPLE
    src = rl.load_render_texture(width * scale, height * scale)
    targets.append(src)
    rl.begin_texture_mode(src)
    in_texture_mode = True
    rl.clear_background(rl.BLANK)
    _begin_premultiplied_output()
    draw(scale)
    rl.end_blend_mode()
    rl.end_texture_mode()
    in_texture_mode = False
    while scale > 1:
      scale //= 2
      dst = rl.load_render_texture(width * scale, height * scale)
      targets.append(dst)
      rl.set_texture_filter(src.texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
      rl.begin_texture_mode(dst)
      in_texture_mode = True
      rl.clear_background(rl.BLANK)
      rl.begin_blend_mode(rl.BlendMode.BLEND_ALPHA_PREMULTIPLY)
      rl.draw_texture_pro(src.texture, rl.Rectangle(0, 0, src.texture.width, -src.texture.height),
                          rl.Rectangle(0, 0, dst.texture.width, dst.texture.height), rl.Vector2(0, 0), 0, WHITE)
      rl.end_blend_mode()
      rl.end_texture_mode()
      in_texture_mode = False
      targets.remove(src)
      rl.unload_render_texture(src)
      src = dst
    image = rl.load_image_from_texture(src.texture)
    rl.image_flip_vertical(image)
    texture = rl.load_texture_from_image(image)
    rl.unload_image(image)
    rl.set_texture_filter(texture, rl.TextureFilter.TEXTURE_FILTER_BILINEAR)
    rl.set_texture_wrap(texture, rl.TextureWrap.TEXTURE_WRAP_CLAMP)
    return texture
  finally:
    if in_texture_mode:
      rl.end_blend_mode()
      rl.end_texture_mode()
    for t in targets:
      rl.unload_render_texture(t)


class _Shader:
  _instance: "_Shader | None" = None

  def __init__(self):
    self.shader = rl.load_shader_from_memory(_VS, _FS)
    self.loc = {n: rl.get_shader_location(self.shader, n) for n in UNIFORMS}
    self.valid = shader_usable(self.shader.id, rl.rl_get_shader_id_default(), list(self.loc.values()))
    if not self.valid:
      cloudlog.error(f"dp round gauges: shader not usable (id {self.shader.id}, uniforms {self.loc}), using the plain drawing")
    self.f1 = rl.ffi.new("float[]", 1)
    self.f2 = rl.ffi.new("float[]", 2)
    self.f4 = rl.ffi.new("float[]", 4)
    self.geom = rl.ffi.new("float[]", 4 * MAX_MARKERS)
    self.width = rl.ffi.new("float[]", 4 * MAX_MARKERS)
    self.color = rl.ffi.new("float[]", 4 * MAX_MARKERS)

  @classmethod
  def get(cls) -> "_Shader":
    if cls._instance is None:
      cls._instance = cls()
    return cls._instance

  def set_float(self, name: str, value: float):
    self.f1[0] = value
    rl.set_shader_value(self.shader, self.loc[name], self.f1, rl.ShaderUniformDataType.SHADER_UNIFORM_FLOAT)


@dataclass
class Marker:
  deg: float  # clockwise from the top
  r_in: float  # px
  r_out: float
  hw_in: float  # half width at r_in, px
  hw_out: float
  color: rl.Color


class Dial:
  """One round gauge with cached idle / active faces."""

  def __init__(self, spec: DialSpec, radius: float, gap_arc: bool = False):
    self.spec = spec
    self.r = radius
    self.size = 2 * math.ceil(radius * 1.06 + 4)
    self._gap_arc = gap_arc
    self._font_numbers = gui_app.font(FontWeight.SEMI_BOLD)
    self.idle = render_supersampled(self.size, self.size, lambda s: self._draw_face(s, False))
    self.active = render_supersampled(self.size, self.size, lambda s: self._draw_face(s, True))
    self._shader = _Shader.get()

  def _draw_face(self, s: float, active: bool):
    c = self.size * s / 2
    r = self.r * s
    spec = self.spec

    # plate, centre disc with a thin dark edge against the band, band
    rl.draw_circle_sector(rl.Vector2(c, c), r * PLATE_RADIUS, 0, 360, 360, PLATE)
    rl.draw_circle_sector(rl.Vector2(c, c), r * BAND_INNER, 0, 360, 360, DISC)
    _ring(c, c, r * (BAND_INNER - 0.012), r * BAND_INNER, 0, 360, DISC_EDGE)
    _ring(c, c, r * BAND_INNER, r, START_DEG - BAND_OVERRUN_DEG, END_DEG + BAND_OVERRUN_DEG, ORANGE if active else BAND)

    n_minor = round(spec.max_value / spec.minor_step)
    per_label = round(spec.label_step / spec.minor_step)
    for i in range(n_minor + 1):
      value = i * spec.minor_step
      deg = value_angle_deg(value, spec.max_value)
      major = i % per_label == 0
      red = spec.red_from is not None and value >= spec.red_from - 1e-6
      color = TICK_ON_FILL if active else (RED_ZONE if red else (TICK if major else TICK_DIM))
      length = (TICK_MAJOR_LEN if major else TICK_MINOR_LEN) * r
      width = (TICK_MAJOR_W if major else TICK_MINOR_W) * r
      rl.draw_line_ex(_polar(c, c, r - length, deg), _polar(c, c, r + 0.5 * s, deg), width, color)
      if major:
        p = _polar(c, c, NUMBER_RADIUS * r, deg)
        text(self._font_numbers, f"{value:g}", NUMBER_TEXT * r, p.x, p.y, color)

    if self._gap_arc:
      _ring(c, c, r * (GAP_ARC_RADIUS - GAP_ARC_W / 2), r * (GAP_ARC_RADIUS + GAP_ARC_W / 2), 180 - GAP_ARC_HALF_DEG, 180 + GAP_ARC_HALF_DEG, GAP_TRACK)

  def draw(self, cx: float, cy: float, value: float, markers: list[Marker], over_value: float | None = None, brightness: float = 1.0):
    """value on the dial's scale (NaN / <= 0 = no fill); over_value: the fill above it turns red (None = never)."""
    x, y = round(cx - self.size / 2), round(cy - self.size / 2)
    b = round(255 * brightness)
    tint = rl.Color(b, b, b, 255)  # premultiplied: darker, but as opaque as before
    top = self.spec.max_value
    fill_deg = fill_angle_deg(value, top)
    over_deg = value_angle_deg(over_value, top) if over_value is not None else None
    sh = self._shader
    if not sh.valid:
      self._draw_plain(cx, cy, x, y, tint, fill_deg, over_deg, markers)
      return

    # the blend mode switch flushes the draw batch, which also drops the extra texture binding: switch first
    rl.begin_shader_mode(sh.shader)
    rl.begin_blend_mode(rl.BlendMode.BLEND_ALPHA_PREMULTIPLY)
    sh.f2[0], sh.f2[1] = self.size, self.size
    rl.set_shader_value(sh.shader, sh.loc["faceSize"], sh.f2, rl.ShaderUniformDataType.SHADER_UNIFORM_VEC2)
    sh.set_float("fillAngle", math.radians(fill_deg) if fill_deg is not None else -99.0)
    sh.set_float("overAngle", math.radians(over_deg) if over_deg is not None else 99.0)
    for i, v in enumerate(OVER_TINT):
      sh.f4[i] = v
    rl.set_shader_value(sh.shader, sh.loc["overTint"], sh.f4, rl.ShaderUniformDataType.SHADER_UNIFORM_VEC4)
    for i in range(MAX_MARKERS):
      m = markers[i] if i < len(markers) else None
      k = 4 * i
      if m is None:
        sh.color[k:k + 4] = [0.0, 0.0, 0.0, 0.0]
        continue
      a = m.color.a / 255
      sh.geom[k:k + 4] = [math.radians(m.deg), m.r_in, m.r_out, 0.0]
      sh.width[k:k + 4] = [m.hw_in, m.hw_out, 0.0, 0.0]
      sh.color[k:k + 4] = [m.color.r / 255 * a, m.color.g / 255 * a, m.color.b / 255 * a, a]
    vec4 = rl.ShaderUniformDataType.SHADER_UNIFORM_VEC4
    rl.set_shader_value_v(sh.shader, sh.loc["markerGeom"], sh.geom, vec4, MAX_MARKERS)
    rl.set_shader_value_v(sh.shader, sh.loc["markerWidth"], sh.width, vec4, MAX_MARKERS)
    rl.set_shader_value_v(sh.shader, sh.loc["markerColor"], sh.color, vec4, MAX_MARKERS)
    rl.set_shader_value_texture(sh.shader, sh.loc["activeFace"], self.active)
    rl.draw_texture_v(self.idle, rl.Vector2(x, y), tint)
    rl.end_blend_mode()
    rl.end_shader_mode()

  def _draw_plain(self, cx, cy, x, y, tint, fill_deg, over_deg, markers):
    """Fallback without the shader (no multisampling assumed, so the fill and the markers may show stair steps): the
    idle face, the fill as a strip on the inner edge of the band (it leaves the numbers and ticks readable) and the
    markers as plain lines."""
    rl.begin_blend_mode(rl.BlendMode.BLEND_ALPHA_PREMULTIPLY)
    rl.draw_texture_v(self.idle, rl.Vector2(x, y), tint)
    rl.end_blend_mode()
    r_in, r_out = self.r * BAND_INNER, self.r * (BAND_INNER + FALLBACK_FILL_W)
    start = START_DEG - BAND_OVERRUN_DEG
    if fill_deg is not None:
      split = min(max(over_deg, start), fill_deg) if over_deg is not None else fill_deg
      _ring(cx, cy, r_in, r_out, start, split, ORANGE)
      if split < fill_deg:
        _ring(cx, cy, r_in, r_out, split, fill_deg, OVER_RED)
    for m in markers:
      rl.draw_line_ex(_polar(cx, cy, m.r_in, m.deg), _polar(cx, cy, m.r_out, m.deg), max(2.0, m.hw_in + m.hw_out), m.color)

  def ring_marker(self, value: float, color: rl.Color, notch: bool) -> list[Marker]:
    """A marker across the band at a scale value: a notch (triangle from the outer edge) or a thin bar, with a dark outline."""
    deg = value_angle_deg(value, self.spec.max_value)
    r = self.r
    if notch:
      r_in, r_out, hw_out = r * 0.875, r * MARKER_REACH, r * 0.055
      return [Marker(deg, r_in - 3, r_out + 2, 0.0, hw_out + 3.5, MARKER_OUTLINE), Marker(deg, r_in, r_out, 0.0, hw_out, color)]
    r_in, r_out, hw = r * BAND_INNER, r * 1.03, r * 0.011
    return [Marker(deg, r_in, r_out + 2, hw + 2.5, hw + 2.5, MARKER_OUTLINE), Marker(deg, r_in, r_out, hw, hw, color)]

  def gap_marker(self, pos: float, color: rl.Color) -> list[Marker]:
    """A short bar on the gap arc; pos -1 (left end) .. +1 (right end), NaN = centre."""
    pos = 0.0 if math.isnan(pos) else max(-1.0, min(1.0, pos))
    deg = 180 - GAP_ARC_HALF_DEG * pos
    r0, r1 = self.r * (GAP_ARC_RADIUS - 0.045), self.r * (GAP_ARC_RADIUS + 0.045)
    hw = 0.017 * self.r
    return [Marker(deg, r0 - 2, r1 + 2, hw + 2.5, hw + 2.5, MARKER_OUTLINE), Marker(deg, r0, r1, hw, hw, color)]


class SpeedLimitSign:
  """US style "SPEED LIMIT" sign, cached blank in a normal and an over-the-limit variant; the number is drawn per frame.
  The legend is the sign's own text (as on the road), so it is not translated."""

  def __init__(self, width: float, height: float):
    self.w, self.h = round(width), round(height)
    self.pad = round(0.10 * width)
    self._font = gui_app.font(FontWeight.BOLD)
    self.normal = render_supersampled(self.w + 2 * self.pad, self.h + 2 * self.pad, lambda s: self._draw(s, False))
    self.over = render_supersampled(self.w + 2 * self.pad, self.h + 2 * self.pad, lambda s: self._draw(s, True))

  def _draw(self, s: float, over: bool):
    p, w, h = self.pad * s, self.w * s, self.h * s
    if over:
      g = 0.075 * self.w * s
      rl.draw_rectangle_rounded(rl.Rectangle(p - g, p - g, w + 2 * g, h + 2 * g), 0.26, 32, SIGN_RED)
    rl.draw_rectangle_rounded(rl.Rectangle(p, p, w, h), 0.16, 32, WHITE)
    b = 0.045 * self.w * s
    rl.draw_rectangle_rounded_lines_ex(rl.Rectangle(p + 1.6 * b, p + 1.6 * b, w - 3.2 * b, h - 3.2 * b), 0.12, 32, b, rl.BLACK)
    size = SIGN_LEGEND_TEXT * self.w * s
    text(self._font, "SPEED", size, p + w / 2, p + 0.20 * h, rl.BLACK)
    text(self._font, "LIMIT", size, p + w / 2, p + 0.36 * h, rl.BLACK)

  def draw(self, cx: float, cy: float, value: int, over: bool):
    rl.begin_blend_mode(rl.BlendMode.BLEND_ALPHA_PREMULTIPLY)
    pos = rl.Vector2(round(cx - self.w / 2 - self.pad), round(cy - self.h / 2 - self.pad))
    rl.draw_texture_v(self.over if over else self.normal, pos, WHITE)
    rl.end_blend_mode()
    s = str(value)
    size = SIGN_VALUE_TEXT * self.w
    size = min(size, size * 0.84 * self.w / text_width(self._font, s, size))
    text(self._font, s, size, cx, cy - self.h / 2 + 0.68 * self.h, rl.BLACK)


class RoundGaugeHud:
  """Draws the gauges of GAUGE_LAYOUT. Build at start-up (it renders the cached faces): create() may raise, the caller
  falls back to the text HUD. render() never raises: on an exception it logs once, turns the gauges off and returns False."""

  def __init__(self, layout: GaugeLayout):
    global _active_layout
    self.layout = layout
    sr = layout.speedo[2]
    self._speedo = {False: Dial(SPEEDO_MPH, sr), True: Dial(SPEEDO_KPH, sr)}
    self._tacho = Dial(TACHO, layout.tacho[2], gap_arc=True)
    self._sign = SpeedLimitSign(SIGN_W * sr, SIGN_H * sr)
    self._font_bold = gui_app.font(FontWeight.BOLD)
    self._font_semi = gui_app.font(FontWeight.SEMI_BOLD)
    self._font_medium = gui_app.font(FontWeight.MEDIUM)
    _active_layout = layout

  @classmethod
  def create(cls) -> "RoundGaugeHud | None":
    layout = LAYOUTS.get(GAUGE_LAYOUT) if GAUGE_LAYOUT else None
    return cls(layout) if layout is not None else None

  @property
  def torque_bar_scale(self) -> float:
    return self.layout.torque_bar_scale

  @staticmethod
  def disable() -> None:
    global _active_layout
    _active_layout = None

  def render(self, rect: rl.Rectangle, hud) -> bool:
    """hud: the HudRenderer, for its state (speed, set_speed, is_cruise_set, is_cruise_available, engine_rpm,
    steering_angle_deg, speed_limit). Returns False if the gauges are off: they failed here or elsewhere (_fail)."""
    if _active_layout is None:
      return False
    try:
      self._draw_speedo(rect, hud)
      if _tacho_shown():
        self._draw_tacho(rect, hud)
      return True
    except Exception:
      rl.end_blend_mode()
      rl.end_shader_mode()
      _fail("drawing")
      return False

  def _status_color(self, hud) -> rl.Color:
    return ENGAGED if hud.is_cruise_set and ui_state.status == UIStatus.ENGAGED else DISENGAGED

  def _draw_speedo(self, rect: rl.Rectangle, hud) -> None:
    dial = self._speedo[ui_state.is_metric]
    cx, cy = place(_rect_tuple(rect), self.layout.speedo[0], self.layout.speedo[1])
    r = dial.r
    limit = hud.speed_limit if hud.speed_limit > 0 else 0
    over = over_limit(hud.speed, limit, ui_state.is_metric)

    markers: list[Marker] = []
    if limit:
      markers += dial.ring_marker(limit, WHITE, notch=False)
    if hud.is_cruise_set and math.isfinite(hud.set_speed):
      markers += dial.ring_marker(hud.set_speed, self._status_color(hud), notch=True)
    dial.draw(cx, cy, hud.speed, markers, over_value=limit if over else None)

    speed = display_int(hud.speed)
    text(self._font_semi, str(speed) if speed is not None else NOT_FINITE_TEXT, CENTER_VALUE_TEXT * r, cx, cy + CENTER_VALUE_Y * r, WHITE)
    text(self._font_medium, tr("km/h") if ui_state.is_metric else tr("mph"), CENTER_LABEL_TEXT * r, cx, cy + CENTER_LABEL_Y * r, LABEL)
    if hud.is_cruise_available:
      self._draw_max_row(cx, cy + MAX_ROW_Y * r, r, hud)
    if limit:
      self._sign.draw(cx, cy + SIGN_Y * r, limit, over)

  def _draw_max_row(self, cx: float, cy: float, r: float, hud) -> None:
    label = tr("MAX")
    set_speed = display_int(hud.set_speed) if hud.is_cruise_set else None
    value = str(set_speed) if set_speed is not None else CRUISE_DISABLED_CHAR
    gap = 0.05 * r
    label_w = text_width(self._font_semi, label, MAX_LABEL_TEXT * r)
    value_w = text_width(self._font_bold, value, MAX_VALUE_TEXT * r)
    left = cx - (label_w + gap + value_w) / 2
    text(self._font_semi, label, MAX_LABEL_TEXT * r, left, cy, self._status_color(hud) if hud.is_cruise_set else DISENGAGED, "left")
    text(self._font_bold, value, MAX_VALUE_TEXT * r, left + label_w + gap, cy, WHITE if hud.is_cruise_set else DISENGAGED, "left")

  def _draw_tacho(self, rect: rl.Rectangle, hud) -> None:
    dial = self._tacho
    cx, cy = place(_rect_tuple(rect), self.layout.tacho[0], self.layout.tacho[1])
    r = dial.r
    rpm = hud.engine_rpm
    engine_on = math.isfinite(rpm) and rpm >= ENGINE_RPM_OFF
    show_angle = ui_state.sm['controlsState'].lateralControlState.which() == 'angleState'
    angle = hud.steering_angle_deg

    markers = dial.gap_marker(-angle / STEER_ARC_FULL_DEG, WHITE) if show_angle else []
    dial.draw(cx, cy, rpm / 1000 if engine_on else 0.0, markers, brightness=1.0 if engine_on else IDLE_TINT)

    if engine_on:
      text(self._font_semi, f"{rpm / 1000:.1f}", CENTER_VALUE_TEXT * r, cx, cy + CENTER_VALUE_Y * r, WHITE)
      text(self._font_medium, "×1000 rpm", CENTER_LABEL_TEXT * r, cx, cy + CENTER_LABEL_Y * r, LABEL)
    else:
      text(self._font_semi, "EV", CENTER_VALUE_TEXT * r, cx, cy + CENTER_VALUE_Y * r, IDLE_TEXT)
      text(self._font_medium, tr("engine off"), CENTER_LABEL_TEXT * r, cx, cy + CENTER_LABEL_Y * r, IDLE_TEXT)
    if show_angle:
      self._draw_angle(angle, GAP_TEXT * r, cx, cy + GAP_TEXT_Y * r, 1.0 * r)

  def _draw_angle(self, value: float, size: float, x: float, cy: float, max_width: float) -> None:
    """The wheel angle with one decimal and a degree sign, centred on x without the minus sign (it hangs left, so the
    digits do not jump when the sign changes). The size only steps down for angles of 100 degrees and more, so that
    "-888.8°" still fits into max_width; below that "-88.8°" sets it."""
    font = self._font_semi
    if not math.isfinite(value):
      text(font, NOT_FINITE_TEXT, size, x, cy, WHITE)
      return
    value = round(value, 1)
    widest = text_width(font, "-888.8°" if abs(value) >= 99.95 else "-88.8°", size)
    size = min(size, size * max_width / widest)
    s = f"{abs(value):.1f}°"
    left = x - text_width(font, s, size) / 2
    text(font, s, size, left, cy, WHITE, "left")
    if value < 0:
      text(font, "-", size, left, cy, WHITE, "right")

