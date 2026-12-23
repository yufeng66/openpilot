"""
Bar 4 of the stock-like cruise (HyundaiStockLikeAcc 1 or 3), selfdrived's side: the distance button cycles 4 -> 3 -> 2 -> 1 -> 4 where that cruise runs on
the car and 3 -> 2 -> 1 -> 3 everywhere else; LongitudinalPersonality keeps its three values (bar 4 = relaxed); the bar is published as
selfdriveStateSP.distanceBars and kept in the param HyundaiStockLikeAccBar4.
"""
import threading
from collections import defaultdict
from unittest import mock

from opendbc.car.structs import car
from openpilot.cereal import custom, log, messaging
from openpilot.common.params import Params, UnknownKeyName
from openpilot.common.test import OpenpilotTestCase
from openpilot.selfdrive.selfdrived.events import ET
from openpilot.selfdrive.selfdrived.selfdrived import EventName, SelfdriveD, ButtonType
from openpilot.sunnypilot.selfdrive.selfdrived.distance_bar import DistanceBar, PARAM
from opendbc.sunnypilot.car.hyundai.values import HyundaiFlagsSP

Personality = log.LongitudinalPersonality


class MemParams:
  """the part of Params that DistanceBar uses, with a log of the writes"""
  def __init__(self, **kw):
    self.d = dict(kw)
    self.writes = []

  def get_bool(self, key):
    return bool(self.d.get(key, False))

  def put_bool(self, key, val):
    self.d[key] = val
    self.writes.append((key, val))


class TestDistanceBar(OpenpilotTestCase):
  def press_n(self, bar, n, personality):
    out = []
    for _ in range(n):
      personality = bar.press(personality)
      out.append(bar.bars(personality))
    return out, personality

  def test_the_cycle_has_four_bars_where_the_stock_like_cruise_runs(self):
    bar = DistanceBar(MemParams(), True, Personality.relaxed)
    self.assertEqual(bar.bars(Personality.relaxed), 3)
    seen, _ = self.press_n(bar, 8, Personality.relaxed)
    self.assertEqual(seen, [2, 1, 4, 3, 2, 1, 4, 3])

  def test_the_cycle_has_three_bars_elsewhere_as_upstream(self):
    bar = DistanceBar(MemParams(), False, Personality.relaxed)
    seen, _ = self.press_n(bar, 7, Personality.relaxed)
    self.assertEqual(seen, [2, 1, 3, 2, 1, 3, 2])

  def test_the_personality_stays_in_0_to_2_and_bar_4_is_relaxed(self):
    for allowed in (True, False):
      bar = DistanceBar(MemParams(), allowed, Personality.relaxed)
      personality = Personality.relaxed
      for _ in range(40):
        personality = bar.press(personality)
        self.assertIn(personality, (0, 1, 2))
        if bar.bars(personality) == 4:
          self.assertEqual(personality, Personality.relaxed)
          self.assertTrue(allowed)

  def test_bar_4_is_never_on_where_the_cruise_is_not_allowed(self):
    params = MemParams(**{PARAM: True})
    bar = DistanceBar(params, False, Personality.relaxed)  # a stored 4 from an earlier Stock Copy or Stock+Model: sunnypilot's own cruise reads bar 3
    self.assertFalse(bar.on)
    self.assertEqual(bar.bars(Personality.relaxed), 3)
    self.assertEqual(bar.label("relaxed"), "relaxed")

  def test_a_press_in_the_sunnypilot_cruise_clears_an_old_stored_bar_4(self):
    params = MemParams(**{PARAM: True})
    bar = DistanceBar(params, False, Personality.relaxed)
    self.assertEqual(bar.press(Personality.relaxed), Personality.standard)
    self.assertFalse(params.d[PARAM])

  def test_bar_4_survives_a_restart(self):
    params = MemParams()
    bar = DistanceBar(params, True, Personality.relaxed)
    _, personality = self.press_n(bar, 3, Personality.relaxed)  # 3 -> 2 -> 1 -> 4
    self.assertEqual(bar.bars(personality), 4)
    self.assertTrue(params.d[PARAM])
    again = DistanceBar(params, True, personality)  # the personality param holds relaxed (2)
    self.assertEqual(again.bars(personality), 4)

  def test_every_bar_survives_a_restart(self):
    params = MemParams()
    bar = DistanceBar(params, True, Personality.relaxed)
    personality = Personality.relaxed
    for _ in range(8):
      personality = bar.press(personality)
      again = DistanceBar(params, True, personality)
      self.assertEqual(again.bars(personality), bar.bars(personality))

  def test_a_stale_flag_with_another_personality_is_cleared_at_start(self):
    params = MemParams(**{PARAM: True})
    bar = DistanceBar(params, True, Personality.standard)  # the settings page chose "standard" while selfdrived was not running
    self.assertEqual(bar.bars(Personality.standard), 2)
    self.assertFalse(params.d[PARAM])

  def test_the_mode_switched_to_the_sunnypilot_cruise_and_back(self):
    params = MemParams()
    bar = DistanceBar(params, True, Personality.relaxed)
    _, personality = self.press_n(bar, 3, Personality.relaxed)
    self.assertEqual(bar.bars(personality), 4)
    c1 = DistanceBar(params, False, personality)  # restart in sunnypilot's own cruise: bar 3, no crash
    self.assertEqual(c1.bars(personality), 3)
    self.assertEqual(int(personality), 2)
    back = DistanceBar(params, True, personality)  # nothing was pressed in sunnypilot's own cruise: bar 4 is back
    self.assertEqual(back.bars(personality), 4)

  def test_a_personality_chosen_in_the_sunnypilot_cruise_clears_the_stored_flag(self):
    # bar 4, mode switched to sunnypilot's own cruise, standard (or aggressive) and then relaxed again in the settings page, mode switched back:
    # bar 4 must not come back by itself
    for chosen in (Personality.standard, Personality.aggressive):
      params = MemParams(**{PARAM: True})
      c1 = DistanceBar(params, False, Personality.relaxed)
      c1.personality_changed(chosen)
      self.assertFalse(params.d[PARAM], chosen)
      c1.personality_changed(Personality.relaxed)
      back = DistanceBar(params, True, Personality.relaxed)
      self.assertEqual(back.bars(Personality.relaxed), 3, chosen)

  def test_relaxed_chosen_in_the_sunnypilot_cruise_keeps_the_stored_flag(self):
    params = MemParams(**{PARAM: True})
    c1 = DistanceBar(params, False, Personality.relaxed)
    c1.personality_changed(Personality.relaxed)
    self.assertTrue(params.d[PARAM])

  def test_a_personality_chosen_in_the_settings_ends_bar_4(self):
    params = MemParams()
    bar = DistanceBar(params, True, Personality.relaxed)
    self.press_n(bar, 3, Personality.relaxed)
    bar.personality_changed(Personality.relaxed)  # selfdrived's own write comes back through the param: no change
    self.assertEqual(bar.bars(Personality.relaxed), 4)
    bar.personality_changed(Personality.aggressive)
    self.assertEqual(bar.bars(Personality.aggressive), 1)
    self.assertFalse(params.d[PARAM])

  def test_the_alert_names_the_bars_at_bar_4(self):
    params = MemParams()
    bar = DistanceBar(params, True, Personality.relaxed)
    self.assertEqual(bar.label("relaxed"), "relaxed")
    self.press_n(bar, 3, Personality.relaxed)
    self.assertEqual(bar.label("relaxed"), "relaxed (4 bars)")

  def test_bar_4_is_published_only_with_the_personality_relaxed(self):
    """the personality can move (settings page, sunnylink) between the press and the publish: the pair (bar 4, another personality) must not exist"""
    bar = DistanceBar(MemParams(), True, Personality.relaxed)
    self.press_n(bar, 3, Personality.relaxed)
    self.assertTrue(bar.on)
    self.assertEqual(bar.bars(Personality.relaxed), 4)
    for other in (Personality.standard, Personality.aggressive):
      self.assertTrue(bar.on)  # the flag is still on: the params thread has not yet called personality_changed
      self.assertEqual(bar.bars(other), int(other) + 1)
      self.assertEqual(bar.label("standard" if other == Personality.standard else "aggressive"),
                       "standard" if other == Personality.standard else "aggressive")

  def test_the_param_is_registered_as_a_persistent_bool(self):
    params = Params()
    self.assertTrue(params.check_key(PARAM))
    self.assertFalse(params.get_bool(PARAM))
    params.put_bool(PARAM, True)
    self.assertTrue(params.get_bool(PARAM))


class RaisingParams(MemParams):
  """a Params library older than params_keys.h: the new key is unknown"""
  def get_bool(self, key):
    raise UnknownKeyName(key)

  def put_bool(self, key, val):
    raise UnknownKeyName(key)


class TestParamUnknown(OpenpilotTestCase):
  def test_nothing_raises_and_the_flag_is_off_with_an_unknown_key(self):
    for allowed in (True, False):
      with self.subTest(allowed=allowed), mock.patch("openpilot.sunnypilot.selfdrive.selfdrived.distance_bar.cloudlog") as cloudlog:
        bar = DistanceBar(RaisingParams(), allowed, Personality.relaxed)
        self.assertFalse(bar.on)
        self.assertEqual(bar.bars(Personality.relaxed), 3)
        personality = Personality.relaxed
        for _ in range(6):
          personality = bar.press(personality)  # the cycle itself works
          bar.personality_changed(personality)
          bar.label("relaxed")
        self.assertIn(personality, (0, 1, 2))
        self.assertLessEqual(cloudlog.exception.call_count, 1)  # logged once
        self.assertGreaterEqual(cloudlog.exception.call_count, 1 if allowed else 0)

  def test_the_cycle_still_has_four_bars_in_memory_with_an_unknown_key(self):
    with mock.patch("openpilot.sunnypilot.selfdrive.selfdrived.distance_bar.cloudlog"):
      bar = DistanceBar(RaisingParams(), True, Personality.relaxed)
      personality, seen = Personality.relaxed, []
      for _ in range(4):
        personality = bar.press(personality)
        seen.append(bar.bars(personality))
    self.assertEqual(seen, [2, 1, 4, 3])

  def test_the_param_is_not_read_where_bar_4_does_not_exist(self):
    params = mock.MagicMock()
    DistanceBar(params, False, Personality.relaxed)
    params.get_bool.assert_not_called()
    params.put_bool.assert_not_called()


class FakeSM:
  """just enough of SubMaster for SelfdriveD.update_events with nothing happening: real default messages, every service alive"""
  def __init__(self):
    self.data = {}
    self.recv_frame = defaultdict(int)
    self.frame = 0
    self.alive = defaultdict(lambda: True)
    self.valid = defaultdict(lambda: True)
    self.updated = defaultdict(bool)
    self.seen = defaultdict(bool)
    self.logMonoTime = defaultdict(int)

  def __getattr__(self, name):
    if name.startswith('all_'):
      return lambda *a, **k: True
    raise AttributeError(name)

  def __getitem__(self, key):
    if key not in self.data:
      self.data[key] = [] if key == 'pandaStates' else getattr(messaging.new_message(key), key)
    return self.data[key]


def make_selfdrived(stock_like: bool, openpilot_long: bool = True, personality: int = Personality.relaxed, bar4: bool | None = False,
                    brand: str = 'hyundai') -> SelfdriveD:
  params = Params()
  params.put('LongitudinalPersonality', int(personality))
  if bar4 is not None:
    params.put_bool(PARAM, bar4)
  CP = car.CarParams()
  CP.brand = brand
  CP.openpilotLongitudinalControl = openpilot_long
  CP_SP = custom.CarParamsSP.new_message()
  if stock_like:
    CP_SP.flags |= HyundaiFlagsSP.STOCK_LIKE_ACC.value
  sd = SelfdriveD(CP, CP_SP.as_reader())
  sd.sm = FakeSM()
  sd.initialized = True
  return sd


def release_gap_button(sd: SelfdriveD) -> None:
  CS = car.CarState.new_message()
  ev = CS.init('buttonEvents', 1)
  ev[0].type = ButtonType.gapAdjustCruise
  ev[0].pressed = False
  sd.events.clear()
  sd.update_events(CS)


def alert_text(sd: SelfdriveD) -> str:
  """the alert of the personalityChanged event alone (the fake inputs raise other events too)"""
  sd.events.clear()
  sd.events.add(EventName.personalityChanged)
  sd.state_machine.current_alert_types = [ET.WARNING]
  sd.update_alerts(car.CarState.new_message())
  return sd.AM.current_alert.alert_text_1


def published_bars(sd: SelfdriveD):
  CS = car.CarState.new_message()
  sd.pm = mock.MagicMock()
  sd.publish_selfdriveState(CS)
  sent = {c.args[0]: c.args[1] for c in sd.pm.send.call_args_list}
  return sent['selfdriveStateSP'].selfdriveStateSP.distanceBars, sent['selfdriveState'].selfdriveState.personality


class TestSelfdrivedBar4(OpenpilotTestCase):
  def test_the_button_cycles_4_3_2_1_4_and_publishes_the_bar(self):
    sd = make_selfdrived(stock_like=True)
    self.assertEqual(published_bars(sd), (3, Personality.relaxed))
    seen = []
    for _ in range(8):
      release_gap_button(sd)
      self.assertIn(EventName.personalityChanged, sd.events.names)
      seen.append(published_bars(sd))
    self.assertEqual([b for b, _ in seen], [2, 1, 4, 3, 2, 1, 4, 3])
    for bars, pers in seen:  # the personality, which the planner reads, is always one of the three
      self.assertEqual(pers, bars - 1 if bars < 4 else Personality.relaxed)

  def test_the_param_follows_every_press(self):
    sd = make_selfdrived(stock_like=True)
    params = Params()
    for _ in range(8):
      release_gap_button(sd)
      published, _ = published_bars(sd)
      self.assertEqual(params.get('LongitudinalPersonality', return_default=True), sd.personality)
      self.assertEqual(params.get_bool(PARAM), published == 4)

  def test_a_restart_with_bar_4_stored(self):
    sd = make_selfdrived(stock_like=True)
    for _ in range(3):
      release_gap_button(sd)
    self.assertEqual(published_bars(sd)[0], 4)
    again = SelfdriveD(sd.CP, sd.CP_SP)  # a new selfdrived on the same params
    again.sm = FakeSM()
    self.assertEqual(published_bars(again), (4, Personality.relaxed))

  def test_the_sunnypilot_cruise_keeps_the_three_bar_cycle(self):
    sd = make_selfdrived(stock_like=False)
    seen = []
    for _ in range(7):
      release_gap_button(sd)
      seen.append(published_bars(sd)[0])
    self.assertEqual(seen, [2, 1, 3, 2, 1, 3, 2])

  def test_another_brand_keeps_the_three_bar_cycle_whatever_the_flag_bit_says(self):
    sd = make_selfdrived(stock_like=True, brand='toyota')  # the same bit means something else for another brand
    seen = []
    for _ in range(4):
      release_gap_button(sd)
      seen.append(published_bars(sd)[0])
    self.assertEqual(seen, [2, 1, 3, 2])

  def test_the_sunnypilot_cruise_with_bar_4_stored_reads_bar_3(self):
    sd = make_selfdrived(stock_like=False, bar4=True)
    self.assertEqual(published_bars(sd), (3, Personality.relaxed))

  def test_no_long_control_no_cycle(self):
    sd = make_selfdrived(stock_like=True, openpilot_long=False)
    release_gap_button(sd)
    self.assertEqual(published_bars(sd)[0], 3)
    self.assertNotIn(EventName.personalityChanged, sd.events.names)

  def test_the_alert_says_4_bars(self):
    sd = make_selfdrived(stock_like=True)
    for _ in range(3):
      release_gap_button(sd)
    self.assertEqual(alert_text(sd), "Driving Personality: Relaxed (4 Bars)")

  def test_the_alert_names_the_personality_at_bars_1_to_3(self):
    sd = make_selfdrived(stock_like=True)
    release_gap_button(sd)  # bar 2 = standard
    self.assertEqual(alert_text(sd), "Driving Personality: Standard")

  def test_the_settings_page_choosing_a_personality_ends_bar_4(self):
    sd = make_selfdrived(stock_like=True)
    for _ in range(3):
      release_gap_button(sd)
    self.assertEqual(published_bars(sd)[0], 4)
    sd.distance_bar.personality_changed(Personality.standard)
    sd.personality = Personality.standard
    self.assertEqual(published_bars(sd), (2, Personality.standard))
    self.assertFalse(Params().get_bool(PARAM))

  def run_params_thread_once(self, sd):
    evt = threading.Event()
    with mock.patch.object(sd.mads, "read_params"), mock.patch("openpilot.selfdrive.selfdrived.selfdrived.time.sleep", lambda _: evt.set()):
      sd.params_thread(evt)

  def test_the_params_thread_keeps_bar_4_after_selfdriveds_own_write(self):
    sd = make_selfdrived(stock_like=True)
    for _ in range(3):
      release_gap_button(sd)  # 1 -> 4 wrote LongitudinalPersonality = relaxed; the thread reads it back
    self.run_params_thread_once(sd)
    self.assertEqual(published_bars(sd), (4, Personality.relaxed))
    self.assertTrue(Params().get_bool(PARAM))

  def test_the_params_thread_ends_bar_4_when_another_personality_arrives(self):
    sd = make_selfdrived(stock_like=True)
    for _ in range(3):
      release_gap_button(sd)
    Params().put('LongitudinalPersonality', int(Personality.aggressive))  # the settings page or sunnylink
    self.run_params_thread_once(sd)
    self.assertEqual(published_bars(sd), (1, Personality.aggressive))
    self.assertFalse(Params().get_bool(PARAM))

  def test_selfdrived_survives_an_unknown_key(self):
    # a Params library without the new key: selfdrived starts, cycles, publishes and handles a personality change, on a stock-like and on another car
    real_get, real_put = Params.get_bool, Params.put_bool

    def get_bool(self, key, *a, **k):
      if key == PARAM:
        raise UnknownKeyName(key)
      return real_get(self, key, *a, **k)

    def put_bool(self, key, val, *a, **k):
      if key == PARAM:
        raise UnknownKeyName(key)
      return real_put(self, key, val, *a, **k)

    with mock.patch.object(Params, "get_bool", get_bool), mock.patch.object(Params, "put_bool", put_bool), \
         mock.patch("openpilot.sunnypilot.selfdrive.selfdrived.distance_bar.cloudlog"):
      for stock_like in (True, False):
        sd = make_selfdrived(stock_like=stock_like, bar4=None)
        release_gap_button(sd)
        self.assertEqual(published_bars(sd)[0], 2)
        Params().put('LongitudinalPersonality', int(Personality.aggressive))
        self.run_params_thread_once(sd)
        self.assertEqual(published_bars(sd), (1, Personality.aggressive))

  def test_the_params_thread_ends_bar_4_before_the_personality_changes(self):
    # the pair that goes out is never bar 4 with a personality other than relaxed: the flag is cleared first
    sd = make_selfdrived(stock_like=True)
    for _ in range(3):
      release_gap_button(sd)
    seen = []
    real = sd.distance_bar.personality_changed

    def spy(personality):
      real(personality)
      seen.append((sd.personality, published_bars(sd)))

    sd.distance_bar.personality_changed = spy
    Params().put('LongitudinalPersonality', int(Personality.aggressive))
    self.run_params_thread_once(sd)
    self.assertEqual(len(seen), 1)
    self.assertEqual(seen[0], (Personality.relaxed, (3, Personality.relaxed)))  # still the old personality, already without bar 4
