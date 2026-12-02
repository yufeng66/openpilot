"""dp - the round gauges (dragonpilot/selfdrive/ui/onroad/round_gauge.py): the pure parts in round_gauge_logic.py, the
glyphs the module draws, and its failure containment (with raylib and the UI modules stubbed). No raylib or GL needed."""
import ast
import importlib
import importlib.util
import math
import sys
import types
from pathlib import Path

import pytest

from openpilot.common.constants import CV
from dragonpilot.selfdrive.ui.onroad import round_gauge_logic as g

NAN, INF = math.nan, math.inf
RECT = (30.0, 30.0, 2100.0, 1020.0)  # the content rect of the big onroad view (2160x1080 minus the 30 px border)
REPO = Path(__file__).resolve().parents[4]


# --- scale mapping ---

@pytest.mark.parametrize("value, top, frac", [
  (0.0, 120, 0.0), (60.0, 120, 0.5), (120.0, 120, 1.0), (135.0, 120, 1.0), (-3.0, 120, 0.0),
  (NAN, 120, 0.0), (INF, 120, 1.0), (-INF, 120, 0.0), (5.0, 0, 0.0),
])
def test_scale_fraction(value, top, frac):
  assert g.scale_fraction(value, top) == frac


def test_value_angle_ends_and_middle():
  assert g.value_angle_deg(0, 120) == g.START_DEG == -135
  assert g.value_angle_deg(60, 120) == 0  # straight up
  assert g.value_angle_deg(120, 120) == g.END_DEG == 135
  assert g.value_angle_deg(1e9, 120) == 135
  assert g.value_angle_deg(NAN, 120) == -135
  assert g.value_angle_deg(-INF, 120) == -135


@pytest.mark.parametrize("value, angle", [
  (0.0, None), (-1.0, None), (NAN, None), (-INF, None),
  (30.0, -67.5),
  (120.0, 135 + g.BAND_OVERRUN_DEG),  # full scale fills the band overrun too, so the last number is all on the fill
  (135.0, 135 + g.BAND_OVERRUN_DEG), (INF, 135 + g.BAND_OVERRUN_DEG),
])
def test_fill_angle(value, angle):
  assert g.fill_angle_deg(value, 120) == angle


# --- over the limit ---

@pytest.mark.parametrize("speed, limit, metric, over", [
  (68.0, 65, False, False),
  (69.6, 65, False, True),  # shows 70 = 65 + 5
  (70.0, 65, False, True),
  (71.0, 65, False, True),
  (67.5, 63, False, True),  # shows 68 (Python round, as the speed number) = 63 + 5: the rule follows the shown number
  (67.5, 65, False, False),
  (107.0, 100, True, False),  # metric margin is 8 km/h
  (108.0, 100, True, True),
  (90.0, 0, False, False),  # no limit
  (NAN, 65, False, False),
  (INF, 65, False, False),
])
def test_over_limit(speed, limit, metric, over):
  assert g.over_limit(speed, limit, metric) is over


# --- speed limit gate and conversion ---

LIMIT_55 = 24.5872  # 55 mph in m/s


@pytest.mark.parametrize("v, alive, valid, recv, started, metric, shown", [
  (LIMIT_55, True, True, 100, 50, False, 55),
  (LIMIT_55, True, True, 50, 50, False, 55),  # the first message of this drive
  (LIMIT_55, True, True, 100, 50, True, round(LIMIT_55 * CV.MS_TO_KPH)),
  (LIMIT_55, False, True, 100, 50, False, 0),  # not alive
  (LIMIT_55, True, False, 100, 50, False, 0),  # not valid
  (LIMIT_55, True, True, 49, 50, False, 0),  # stale: the last message of the previous drive
  (0.0, True, True, 100, 50, False, 0),  # no sign
  (-1.0, True, True, 100, 50, False, 0),
  (NAN, True, True, 100, 50, False, 0),
  (INF, True, True, 100, 50, False, 0),
])
def test_speed_limit_display(v, alive, valid, recv, started, metric, shown):
  assert g.speed_limit_display(v, alive, valid, recv, started, metric) == shown


def test_speed_limit_metric_value():
  assert g.speed_limit_display(LIMIT_55, True, True, 1, 0, True) == 89


# --- shader check ---

LOCS = [0, 1, 2, 3, 4, 5, 6, 7]


@pytest.mark.parametrize("shader_id, locs, usable", [
  (5, LOCS, True),
  (0, [-1] * 8, False),  # compile failure: raylib returns id 0
  (3, LOCS, False),  # link failure: raylib returns the default shader (id 3 below)
  (5, LOCS[:7] + [-1], False),  # a uniform the driver did not find
])
def test_shader_usable(shader_id, locs, usable):
  assert g.shader_usable(shader_id, 3, locs) is usable


# --- glyphs ---

@pytest.fixture
def device_chars(monkeypatch):
  # the font build script imports pyray at the top but _char_sets() does not use it
  monkeypatch.setitem(sys.modules, "pyray", types.ModuleType("pyray"))
  path = REPO / "selfdrive" / "assets" / "fonts" / "process.py"
  spec = importlib.util.spec_from_file_location("dp_test_font_process", path)
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return {chr(c) for c in module._char_sets()[0]}


GAUGE_SOURCE = REPO / "dragonpilot" / "selfdrive" / "ui" / "onroad" / "round_gauge.py"
SHADER_SOURCES = {"_VS", "_FS"}  # GLSL, not drawn


def _module_strings() -> set[str]:
  """Every string literal in round_gauge.py (f-string parts included) except docstrings and the shader sources, so a
  new drawn text is covered without a hand-kept list. Log messages and keys come along too; they are plain ASCII."""
  tree = ast.parse(GAUGE_SOURCE.read_text())
  skip: set[int] = set()
  for node in ast.walk(tree):
    if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and node.body and isinstance(node.body[0], ast.Expr) \
       and isinstance(node.body[0].value, ast.Constant) and isinstance(node.body[0].value.value, str):
      skip.add(id(node.body[0].value))
    if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id in SHADER_SOURCES for t in node.targets):
      skip.update(id(n) for n in ast.walk(node.value))
  return {n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in skip}


def test_glyph_coverage(device_chars):
  strings = _module_strings()
  assert {"×1000 rpm", "°", "–", "EV", "SPEED", "LIMIT", "---"} <= strings  # the scan finds the drawn texts
  numbers = "0123456789-."  # values are drawn as numbers with a sign and a decimal point
  missing = {c for s in strings | {numbers} for c in s if c not in device_chars}
  assert not missing


# --- layout geometry ---

BORDER = 30  # UI_CONFIG.border_size in hud_renderer.py
BUTTON = 192  # exp button and driver monitoring icon size (UI_CONFIG.button_size, driver_state.BTN_SIZE)


def _circle_rect_distance(cx, cy, x0, y0, x1, y1):
  dx = max(x0 - cx, 0.0, cx - x1)
  dy = max(y0 - cy, 0.0, cy - y1)
  return math.hypot(dx, dy)


def _circles(layout):
  out = []
  for gauge in (layout.speedo, layout.tacho):
    cx, cy = g.place(RECT, gauge[0], gauge[1])
    out.append((cx, cy, gauge[2] * g.MARKER_REACH))
  return out


def _torque_bar_box(scale):
  # selfdrive/ui/mici/onroad/torque_bar.py: arc of radius 1200 s, height up to 56 s, offset up to 26 s above the rect
  # bottom, angle span 12.7 deg, centre 8 s right of the rect centre
  x, y, w, h = RECT
  outer = 1200 * scale + 56 * scale
  half_w = outer * math.sin(math.radians(12.7 / 2))
  cx = x + w / 2 + 8 * scale
  return (cx - half_w, y + h - 26 * scale - 56 * scale, cx + half_w, y + h)


@pytest.mark.parametrize("name", ["C", "B"])
def test_layout_geometry(name):
  layout = g.LAYOUTS[name]
  x, y, w, h = RECT
  circles = _circles(layout)
  for cx, cy, r in circles:
    assert x <= cx - r and cx + r <= x + w and y <= cy - r and cy + r <= y + h  # inside the HUD rect
    exp_button = (x + w - BORDER - BUTTON, y + BORDER, x + w - BORDER, y + BORDER + BUTTON)
    assert _circle_rect_distance(cx, cy, *exp_button) > 0
    if layout.dm_icon is None:
      dm = (x + w - (BORDER + BUTTON / 2), y + h - (BORDER + BUTTON / 2))
    else:
      dm = g.place(RECT, *layout.dm_icon)
    assert math.hypot(cx - dm[0], cy - dm[1]) > r + BUTTON / 2
    assert _circle_rect_distance(cx, cy, *_torque_bar_box(layout.torque_bar_scale)) > 0
  (ax, ay, ar), (bx, by, br) = circles
  assert math.hypot(ax - bx, ay - by) > ar + br  # the two gauges do not touch


def test_keep_out_boxes():
  layout = g.LAYOUTS["C"]
  boxes = g.keep_out_boxes(layout, RECT, with_tacho=True)
  assert len(boxes) == 2 and len(g.keep_out_boxes(layout, RECT, with_tacho=False)) == 1
  x0, y0, x1, y1 = boxes[0]
  assert x1 - x0 == pytest.approx(2 * layout.speedo[2] * g.MARKER_REACH)
  assert boxes[0][0] < RECT[0] + RECT[2] / 2 < boxes[1][0]  # speedometer left, tachometer right


# --- failure containment (round_gauge.py with raylib and the UI modules stubbed) ---

class _Any:
  """Stands in for any raylib object, enum or function: every attribute, call or union gives another _Any."""
  def __init__(self, *args, **kwargs):
    pass

  def __getattr__(self, name):
    return _Any()

  def __call__(self, *args, **kwargs):
    return _Any()

  def __or__(self, other):
    return self

  __ror__ = __or__


class _AnyModule(types.ModuleType):
  def __getattr__(self, name):
    return _Any()


def _module(name, **attrs):
  module = types.ModuleType(name)
  module.__dict__.update(attrs)
  return module


GAUGE_MODULE = "dragonpilot.selfdrive.ui.onroad.round_gauge"
CONTENT = types.SimpleNamespace(x=30.0, y=30.0, width=2100.0, height=1020.0)


@pytest.fixture
def gauges(monkeypatch):
  """round_gauge imported against stubs; returns the module and the list of logged exception messages."""
  ui_state = types.SimpleNamespace(CP=types.SimpleNamespace(brand="honda"), is_metric=False, status=0)
  stubs = {
    "pyray": _AnyModule("pyray"),
    "openpilot.selfdrive.ui.ui_state": _module("ui_state", ui_state=ui_state, UIStatus=types.SimpleNamespace(ENGAGED=1)),
    "openpilot.system.ui.lib.application": _module("application", gui_app=_Any(), FontWeight=_Any(), FONT_SCALE=1.16,
                                                   GL_VERSION="", font_fallback=lambda font: font),
    "openpilot.system.ui.lib.multilang": _module("multilang", tr=lambda s: s),
    "openpilot.system.ui.lib.text_measure": _module("text_measure", measure_text_cached=_Any()),
  }
  for name, module in stubs.items():
    monkeypatch.setitem(sys.modules, name, module)
  monkeypatch.delitem(sys.modules, GAUGE_MODULE, raising=False)
  rg = importlib.import_module(GAUGE_MODULE)
  logged: list[str] = []
  monkeypatch.setattr(rg, "cloudlog", types.SimpleNamespace(exception=lambda msg, *a, **k: logged.append(msg)))
  rg._active_layout = g.LAYOUTS["C"]
  yield rg, logged
  sys.modules.pop(GAUGE_MODULE, None)


def _boom(*args, **kwargs):
  raise RuntimeError("forced by the test")


def _running_hud(rg):
  hud = object.__new__(rg.RoundGaugeHud)  # without the face build (it needs GL)
  hud.layout = g.LAYOUTS["C"]
  return hud


def _assert_off(rg, hud, logged):
  assert rg._active_layout is None
  assert rg.dm_icon_position(CONTENT) is None
  assert rg.lead_text_keep_out(CONTENT) is None
  assert hud.render(CONTENT, None) is False  # the HUD switches to its text readouts on this call
  assert len(logged) == 1  # logged once, also after more calls


def test_running_gauges_answer_other_renderers(gauges):
  rg, logged = gauges
  assert rg.dm_icon_position(CONTENT) == (180.0, 180.0)
  assert rg.lead_text_keep_out(CONTENT) == g.keep_out_boxes(g.LAYOUTS["C"], RECT, with_tacho=True)
  assert not logged


def test_render_failure_turns_the_gauges_off(gauges):
  rg, logged = gauges
  hud = _running_hud(rg)
  hud._draw_speedo = _boom
  assert hud.render(CONTENT, None) is False
  _assert_off(rg, hud, logged)


def test_dm_icon_failure_turns_the_gauges_off(gauges, monkeypatch):
  rg, logged = gauges
  hud = _running_hud(rg)
  monkeypatch.setattr(rg, "place", _boom)
  assert rg.dm_icon_position(CONTENT) is None
  _assert_off(rg, hud, logged)


def test_keep_out_failure_turns_the_gauges_off(gauges, monkeypatch):
  rg, logged = gauges
  hud = _running_hud(rg)
  monkeypatch.setattr(rg, "keep_out_boxes", _boom)
  assert rg.lead_text_keep_out(CONTENT) is None
  _assert_off(rg, hud, logged)
