"""
fork (pal23sp): the fourth following-distance bar of the stock-like cruise (Stock Copy and Stock+Model, HyundaiStockLikeAcc 1 and 3), as the car's
own cruise has it.

openpilot's LongitudinalPersonality has three values (aggressive 0, standard 1, relaxed 2) and the planner's MPC raises on any other, so the
enum stays as it is: bar 4 is the personality "relaxed" plus a flag. The bar is bar = personality + 1 (1-3), or 4 while the flag is on.
The flag is the param HyundaiStockLikeAccBar4. It is valid only while LongitudinalPersonality is relaxed: a personality that the driver
chooses in the settings clears it, and a start with a personality other than relaxed clears it.

The distance button cycles 4 -> 3 -> 2 -> 1 -> 4 where the stock-like cruise runs on the car (allowed), and 3 -> 2 -> 1 -> 3 everywhere else, as
before. Where it is not allowed the flag is never on, whatever the param holds (sunnypilot's own cruise and every other car read bar 3 for relaxed).
"""
from openpilot.cereal import log
from openpilot.common.swaglog import cloudlog

PARAM = "HyundaiStockLikeAccBar4"
RELAXED = int(log.LongitudinalPersonality.relaxed)
N_PERSONALITIES = len(log.LongitudinalPersonality.schema.enumerants)  # 3
RELAXED_NAME = next(k for k, v in log.LongitudinalPersonality.schema.enumerants.items() if v == RELAXED)


class DistanceBar:
  """Every read and write of the param is guarded: a Params library older than params_keys.h raises UnknownKeyName for the new key, and selfdrived
  must not die on it (on any car). A failed read is flag off, a failed write is dropped; the first failure is logged."""

  def __init__(self, params, allowed: bool, personality: int):
    self.params = params
    self.allowed = allowed
    self._logged = False
    stored = self._get() if allowed else False  # the param is read only where bar 4 exists
    self.on = bool(allowed and stored and personality == RELAXED)
    if stored and allowed and not self.on:
      self._put(False)  # a stored flag with another personality is stale

  def _get(self) -> bool:
    try:
      return bool(self.params.get_bool(PARAM))
    except Exception:
      self._log("read")
      return False

  def _put(self, val: bool) -> None:
    try:
      self.params.put_bool(PARAM, val)
    except Exception:
      self._log("write")

  def _log(self, what: str) -> None:
    if not self._logged:
      self._logged = True
      cloudlog.exception(f"distance bar: cannot {what} the param {PARAM}, bar 4 is not stored")

  def _clear_stored(self) -> None:
    if self._get():
      self._put(False)

  def bars(self, personality: int) -> int:
    """the bar (1-4) the driver sees and the car is told. Bar 4 only with the personality relaxed, so the pair (bar 4, another personality) cannot be
    published, even when the personality moves between two steps of selfdrived (the button thread and the params thread)."""
    return 4 if (self.on and personality == RELAXED) else personality + 1

  def press(self, personality: int) -> int:
    """the distance button was released: the new personality; the flag and both params are updated"""
    if self.allowed:
      if self.on:  # 4 -> 3
        self.on = False
        personality = RELAXED
      elif personality == 0:  # 1 -> 4
        self.on = True
        personality = RELAXED
      else:
        personality -= 1
      self._put(self.on)
    else:
      personality = (personality - 1) % N_PERSONALITIES
      self._clear_stored()  # the driver moved the bar in sunnypilot's own cruise: a stored bar 4 is old
    return personality

  def personality_changed(self, personality: int) -> None:
    """the personality param changed (the settings page, sunnylink): bar 4 holds only for relaxed. A stored flag is cleared too where bar 4 does not
    exist (sunnypilot's own cruise): it must not come back by itself when the personality is relaxed again and the mode is switched back."""
    if personality != RELAXED:
      self.on = False
      self._clear_stored()

  def label(self, personality_name) -> str:
    """the name of the personality for the personalityChanged alert: it says 4 bars at bar 4"""
    return f"{personality_name} (4 bars)" if (self.on and str(personality_name) == RELAXED_NAME) else str(personality_name)
