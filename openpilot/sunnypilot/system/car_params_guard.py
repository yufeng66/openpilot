"""
fork (pal23sp): stored car parameters that cannot be read are removed at manager start.

The params store (/data/params) survives a fork install, so another fork can leave a CarParamsPersistent or a
CarParamsPrevRoute that this branch cannot parse (seen in 2026-12 after a switch from StarPilot: "ValueError: input length
must be a multiple of eight bytes"). Several processes parse these values with no error handling. The worst case was pandad:
its Rivian check failed before the panda flash on every try, so the panda never connected. card writes the values again
only onroad, and without the panda the device never goes onroad: the state did not heal by itself.

Removing a value that cannot be read loses nothing: no reader could use it, and card writes it again at the next drive.
"""
from openpilot.common.swaglog import cloudlog

NO_TRAVERSAL_LIMIT = 2**64 - 1  # as openpilot.cereal.messaging.log_from_bytes, the readers' call


def _readable(dat, struct, field: str) -> bool:
  try:
    with struct.from_bytes(dat, traversal_limit_in_words=NO_TRAVERSAL_LIMIT) as msg:
      getattr(msg, field)
    return True
  except Exception:
    return False


def remove_unreadable_car_params(params) -> list[str]:
  """Call once at manager start, before any process runs. Never raises. Returns the keys that were removed."""
  removed: list[str] = []
  notes: list[str] = []
  try:
    # lazy: a failing import must not stop the manager
    from opendbc.car.structs import car
    from openpilot.cereal import custom
    stored = {
      "CarParamsPersistent": (car.CarParams, "brand"),
      "CarParamsPrevRoute": (car.CarParams, "brand"),
      "CarParamsSPPersistent": (custom.CarParamsSP, "flags"),
    }
  except Exception as e:
    stored = {}
    notes.append(f"not run: {e!r}")

  for key, (struct, field) in stored.items():
    try:
      dat = params.get(key)
      if dat is None or _readable(dat, struct, field):
        continue
      params.remove(key)
      removed.append(key)
      head = bytes(dat[:16]).hex() if isinstance(dat, (bytes, bytearray)) else type(dat).__name__
      notes.append(f"{key} cannot be read, removed (length {len(dat)}, starts {head})")
    except Exception as e:
      notes.append(f"check of {key} failed: {e!r}")

  try:
    for note in notes:
      cloudlog.error(f"car_params_guard: {note}")
  except Exception:
    pass  # the log failed: the start goes on
  return removed
