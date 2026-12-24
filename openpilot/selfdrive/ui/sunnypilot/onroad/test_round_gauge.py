import math
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import raylib_nb as rl

from openpilot.selfdrive.ui.sunnypilot.onroad import hud_renderer, round_gauge, round_gauge_face as face, round_gauge_logic as g
from openpilot.system.ui.lib.application import EXTRA_FONT_CHARS

NAN, INF = math.nan, math.inf
RECT = (30.0, 30.0, 2100.0, 1020.0)  # the onroad view of the comma three within its border
CONTENT = rl.Rectangle(*RECT)
LIMIT_55 = 24.5872  # m/s


class TestRoundGaugeLogic(unittest.TestCase):
  def test_value_angle(self):
    for value, top, angle in ((0, 120, -135), (60, 120, 0), (120, 120, 135), (1e9, 120, 135), (-3, 120, -135),
                              (NAN, 120, -135), (INF, 120, 135), (-INF, 120, -135), (5, 0, -135)):
      assert g.value_angle_deg(value, top) == angle, (value, top)

  def test_fill_angle(self):
    full = g.END_DEG + g.BAND_OVERRUN_DEG  # so the last number is all on the fill
    for value, angle in ((0.0, None), (-1.0, None), (NAN, None), (-INF, None), (30.0, -67.5), (120.0, full), (135.0, full), (INF, full)):
      assert g.fill_angle_deg(value, 120) == angle, value

  def test_over_limit(self):
    for speed, limit, metric, over in (
      (68.0, 65, False, False), (69.6, 65, False, True), (70.0, 65, False, True),
      (67.5, 63, False, True), (67.5, 65, False, False),  # the rule follows the shown number, 68
      (107.0, 100, True, False), (108.0, 100, True, True),
      (90.0, 0, False, False), (NAN, 65, False, False), (INF, 65, False, False),
    ):
      assert g.over_limit(speed, limit, metric) is over, (speed, limit)

  def test_speed_limit_display(self):
    for v, current, metric, shown in ((LIMIT_55, True, False, 55), (LIMIT_55, True, True, 89), (LIMIT_55, False, False, 0),
                                      (0.0, True, False, 0), (-1.0, True, False, 0), (NAN, True, False, 0), (INF, True, False, 0)):
      assert g.speed_limit_display(v, current, metric) == shown, v

  def test_engine_on(self):
    assert [g.engine_on(rpm) for rpm in (0, 49, 50, 1800, NAN, INF)] == [False, False, True, True, False, False]

  def test_layout(self):
    for right_panel, bottom in ((False, 0), (True, 60)):
      x, y, w, h = rect = g.gauge_rect(RECT, right_panel, bottom)
      speedo, tacho = (g.gauge_box(g.place(rect, pos)) for pos in (g.SPEEDO_POS, g.TACHO_POS))
      for x0, y0, x1, y1 in (speedo, tacho):
        assert x <= x0 and y <= y0 and x1 <= x + w and y1 <= y + h
      assert speedo[2] < tacho[0]
      assert g.place(RECT, g.DM_ICON_POS)[1] + 192 / 2 < speedo[1]

  def test_text_keeps_clear(self):
    boxes = [g.gauge_box(g.place(RECT, pos)) for pos in (g.SPEEDO_POS, g.TACHO_POS)]
    for x in range(50, 1900, 50):
      for y in range(50, 1000, 50):
        new_x = g.clear_of_boxes(x, y, 200, 80, boxes, 1080)
        assert all(new_x >= x1 or new_x + 200 <= x0 or y >= y1 or y + 80 <= y0 for x0, y0, x1, y1 in boxes)
    assert g.clear_of_boxes(980, 900, 200, 80, boxes, 1080) == 980

  def test_round_alert_keeps_clear(self):
    r = 257.5
    for right_panel, bottom in ((False, 0), (False, 60), (True, 0), (True, 60)):
      stock = (1610.0 if right_panel else 1690.0, 560.0)
      rect = g.gauge_rect(RECT, right_panel, bottom)
      speedo, tacho = (g.gauge_box(g.place(rect, pos)) for pos in (g.SPEEDO_POS, g.TACHO_POS))
      assert g.circle_clear_of_boxes(*stock, r, RECT[1], [speedo]) == stock  # without a tachometer it stays
      x, y = g.circle_clear_of_boxes(*stock, r, RECT[1], [speedo, tacho])
      for x0, y0, x1, y1 in (speedo, tacho):
        assert math.hypot(x - (x0 + x1) / 2, y - (y0 + y1) / 2) >= r + g.GAUGE_RADIUS
      assert RECT[1] < y - r and x + r < RECT[0] + RECT[2]


class TestRoundGaugeFace(unittest.TestCase):
  def _dial(self):
    return face.Dial(round_gauge.TACHO, 100, dict.fromkeys(round_gauge.TACHO.labels, np.full((9, 7), 255, dtype=np.uint8)))

  def test_fill_only_changes_the_moved_part_but_ends_the_same(self):
    """The shown image is updated where the fill moved. It has to equal one filled at once, whatever came before."""
    rng = np.random.default_rng(1)
    dial = self._dial()
    empty = dial.pixels.copy()
    for i in range(60):
      fill = None if i % 9 == 0 else float(rng.uniform(-135, 140))
      over = float(rng.uniform(-135, 135)) if i % 4 == 0 else None
      dial.set_fill(fill, over)
      fresh = self._dial()
      fresh.set_fill(fill, over)
      np.testing.assert_array_equal(dial.pixels, fresh.pixels)
    dial.set_fill(None)
    np.testing.assert_array_equal(dial.pixels, empty)

  def test_dial_is_opaque_but_for_its_rim(self):
    dial = self._dial()
    dial.set_fill(50.0)
    y, x = np.mgrid[:dial.size, :dial.size] + 0.5 - dial.size / 2
    alpha = dial.pixels >> 24
    assert (alpha[np.hypot(x, y) < 99] == 255).all() and (alpha[np.hypot(x, y) > 101] == 0).all()


class TestRoundGauges(unittest.TestCase):
  def setUp(self):
    self.ui_state = SimpleNamespace(round_gauges=True, started_time=1.0, developer_ui=0)
    self.cloudlog = mock.Mock()
    for name, value in (("ui_state", self.ui_state), ("get_bottom_dev_ui_offset", lambda: 0), ("cloudlog", self.cloudlog)):
      patch = mock.patch.object(round_gauge, name, value)
      patch.start()
      self.addCleanup(patch.stop)
    self.gauges = round_gauge.RoundGauges()
    self.draw_speedo, self.draw_tacho = mock.Mock(), mock.Mock()
    for name, value in (("_draw_speedo", self.draw_speedo), ("_draw_tacho", self.draw_tacho)):
      setattr(self.gauges, name, value)

  def _render(self, **inputs):
    return self.gauges.render(CONTENT, lambda: g.GaugeInputs(speed=30.0, **inputs))

  def _assert_off(self):
    assert self.gauges.dm_icon_position(CONTENT) is None
    assert self.gauges.text_x(100, 800, 200, 80, CONTENT) == 100
    assert self.gauges.alert_circle_center(1690, 560, 257.5, CONTENT) == (1690, 560)

  def test_running(self):
    self._assert_off()
    assert self._render(engine_rpm=0.0)
    assert self.gauges.dm_icon_position(CONTENT) == (180.0, 180.0)
    assert self.gauges.text_x(100, 800, 200, 80, CONTENT) != 100
    assert self.gauges.alert_circle_center(1690, 560, 257.5, CONTENT) != (1690, 560)
    self.draw_tacho.assert_called_once()

  def test_no_tachometer_without_engine_speed(self):
    assert self._render()
    self.draw_tacho.assert_not_called()
    assert self.gauges.text_x(1700, 800, 200, 80, CONTENT) == 1700

  def test_param_off(self):
    assert self._render()
    self.ui_state.round_gauges = False
    assert not self._render()
    self._assert_off()

  def test_failure_turns_them_off_for_the_drive(self):
    assert self._render()
    for fail in (lambda: self._render(), lambda: self.gauges.render(CONTENT, mock.Mock(side_effect=KeyError))):
      self.cloudlog.reset_mock()
      self.draw_speedo.side_effect = RuntimeError
      assert not fail()
      self.draw_speedo.side_effect = None
      for _ in range(3):
        assert not self._render()
        self._assert_off()
      self.cloudlog.exception.assert_called_once()
      self.ui_state.started_time += 1  # the next drive
      assert self._render()

  def test_engine_off_label(self):
    with mock.patch.multiple(round_gauge, _draw_text=mock.DEFAULT, _blit=mock.DEFAULT, gui_app=mock.DEFAULT) as drawn:
      dial = SimpleNamespace(spec=round_gauge.TACHO, size=492, set_fill=mock.Mock(), pixels="lit", dimmed="dimmed")
      with mock.patch.object(self.gauges, "_dial", return_value=dial):
        for rpm, ev, text, image in ((0.0, True, "EV", "dimmed"), (0.0, False, "0.0", "lit"), (NAN, False, "---", "lit"), (2000.0, True, "2.0", "lit"),
                                     (2000.0, False, "2.0", "lit")):
          drawn["_draw_text"].reset_mock()
          round_gauge.RoundGauges._draw_tacho(self.gauges, 0, 0, rpm, None, ev)
          assert drawn["_draw_text"].call_args_list[0].args[1] == text and drawn["_blit"].call_args.args[0] == image, (rpm, ev)

  def test_when_the_tachometer_shows(self):
    hud = SimpleNamespace(speed_renderer=SimpleNamespace(speed=0.0), is_cruise_available=True, is_cruise_set=False, _engine_rpm_drive=None)
    ui = mock.MagicMock(is_metric=False)

    def shown(drive, rpm, brand, platform):
      ui.started_time, ui.CP.brand, ui.CP.carFingerprint = drive, brand, platform
      ui.sm.__getitem__.return_value.deprecated.engineRpm = rpm
      return hud_renderer.HudRendererSP._gauge_inputs(hud).engine_rpm

    with mock.patch.object(hud_renderer, "ui_state", ui), mock.patch.object(hud_renderer, "speed_limit_display", return_value=0):
      # an engine that stops at standstill: from the first engine speed of a drive to its end
      palisade = ("hyundai", "HYUNDAI_PALISADE_2023")
      assert [shown(drive, rpm, *palisade) for drive, rpm in ((1, 0.0), (1, 700.0), (1, 0.0), (2, 0.0), (2, 650.0))] == [None, 700.0, 0.0, None, 650.0]
      assert shown(3, 0.0, "honda", "HONDA_ACCORD") == 0.0  # a hybrid: always
      assert shown(4, 900.0, "hyundai", "HYUNDAI_SONATA") is None

  def test_glyphs(self):
    # not translated, so not in the characters the fonts are loaded with from the translations
    assert set("×°–") <= set(EXTRA_FONT_CHARS)


if __name__ == "__main__":
  unittest.main()
