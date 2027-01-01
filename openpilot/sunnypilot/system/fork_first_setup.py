"""
fork (pal23sp): the one-time first setup for a user who is new to this fork and drives a Palisade or Telluride with HDA II.

It switches on the settings that the fork is made for. Steering: Self-Tune, Enforce Torque Lateral Control, and the learner by speed with its
matrix-based method. Cruise: full radar tracks and the cruise controller Stock+Model, which drives only with openpilot longitudinal control: the
user turns this on. It runs at the manager start, before the manager stores the defaults and before any other process, never during a drive.
In every doubtful case it sets nothing.

The param ForkFirstSetup is the marker:
  not stored   the first start of a version with this setup
  "wait"       the device is new to the fork, but its stored car is not the Palisade platform (no car yet, or another one): looked at again at
               each manager start
  "done"       over, for ever (any other value reads as done). Stored by hand, it switches the setup off
It has the BACKUP flag: a restored backup of a device that was done brings "done" along with its settings, so they are not set again.
A backup of an earlier fork version has no marker: the restore calls note_restored_backup(), which stores "done".
"""
from typing import Any, NamedTuple

from openpilot.common.swaglog import cloudlog

MARKER = "ForkFirstSetup"
WAIT, DONE = "wait", "done"
PLATFORM = "HYUNDAI_PALISADE_2023"  # the Palisade and the Telluride with HDA II

# Params that only this fork has, with a default: the manager of an earlier fork version has stored them. One file on disk = the fork ran before.
FORK_ONLY_KEYS = ("RadarTracks", "DrawRadarTracks", "SpeedDependentTorqueToggle", "SpeedDependentTorqueMomentToggle", "FrictionReduction",
                  "HyundaiStockLikeAcc", "StockCruiseButtonTiming", "StockCruiseButtons", "HyundaiRadarRadiusSmoothing", "RoundGauges")
# The fork's versions of 2026-07 to 2026-12-16 had no such param. GitRemote still holds the software that ran last: the manager stores it after this.
FORK_REMOTE = "yufeng66/"

# The order matters: the UI clears a learner by speed without the two before it, and Enforce without Self-Tune does not learn.
# If the power fails in between, what is stored so far is a complete setting of its own.
STEERING = ("LiveTorqueParamsToggle", "EnforceTorqueControl", "SpeedDependentTorqueToggle", "SpeedDependentTorqueMomentToggle")
NO_DEFAULT = ("LiveTorqueParamsToggle", "EnforceTorqueControl")  # stored, also as off = the user chose it
# On = the user chose another way to steer (the UI clears Enforce with neural network control; own torque values come back to life with Enforce)
OTHER_STEERING = ("NeuralNetworkLateralControl", "CustomTorqueParams")
# Separate from the steering. Stored and not 0 = the user chose it (0 is also the default that the manager of this version has stored)
# Each of the two on its own. Full radar also changes when openpilot presses RES for the car's own cruise at a standstill
CRUISE = (("RadarTracks", 2), ("HyundaiStockLikeAcc", 3))

READ_KEYS = (*FORK_ONLY_KEYS, *NO_DEFAULT, *OTHER_STEERING, "GitRemote")


class Decision(NamedTuple):
  writes: tuple[tuple[str, Any], ...]  # in this order
  marker: str
  reason: str


def decide(marker: str | None, stored: dict[str, Any], platform: str | None) -> Decision:
  """stored: the values of READ_KEYS, None = not stored. platform: the stored car, None = not known. Pure, no side effects."""
  if marker is None:
    if ran_before := [k for k in FORK_ONLY_KEYS if stored.get(k) is not None]:
      return Decision((), DONE, f"this fork ran here before ({ran_before[0]} is stored)")
    if FORK_REMOTE in str(stored.get("GitRemote") or "").lower():
      return Decision((), DONE, "this fork ran here before (GitRemote)")
  elif marker != WAIT:
    return Decision((), marker, "already done")

  if platform != PLATFORM:  # the only platform that gets past this line
    return Decision((), WAIT, f"waits for {PLATFORM}, the stored car is {platform or 'not known'}")

  writes: list[tuple[str, Any]] = []
  reason = f"new to this fork, {platform}"
  chosen = [k for k in NO_DEFAULT if stored.get(k) is not None] + [k for k in (*STEERING[2:], *OTHER_STEERING) if stored.get(k)]
  if not chosen:  # the four go together or not at all
    writes += [(k, True) for k in STEERING]
  chosen += [k for k, _ in CRUISE if stored.get(k)]
  writes += [(k, v) for k, v in CRUISE if not stored.get(k)]
  if chosen:
    reason += f", the user chose {', '.join(chosen)}"
  return Decision(tuple(writes), DONE, reason)


def _stored_platform(params) -> str | None:
  """The platform of the last drive. None when there is none, it cannot be read, no car was recognized, or the user has selected another car since."""
  CP_bytes = params.get("CarParamsPersistent")
  if CP_bytes is None:
    return None
  try:
    from openpilot.cereal import messaging  # lazy: avoids heavy import at module level
    from opendbc.car.structs import car
    platform = str(messaging.log_from_bytes(CP_bytes, car.CarParams).carFingerprint)
  except Exception:
    cloudlog.exception("fork_first_setup: the stored car cannot be read")
    return None
  bundle = params.get("CarPlatformBundle")
  selected = bundle.get("platform") if isinstance(bundle, dict) else None
  if platform in ("", "MOCK") or (selected and selected != platform):
    return None
  return platform


def run_fork_first_setup(params) -> None:
  """Call at the manager start only. Never raises. After an error the marker stays as it was; if it was not stored yet, the next start finds the
  defaults that this start stores and sets nothing."""
  try:
    marker = params.get(MARKER)
    if marker not in (None, WAIT):
      return
    decision = decide(marker, {k: params.get(k) for k in READ_KEYS}, _stored_platform(params))
    for key, value in decision.writes:
      params.put(key, value, block=True)
    if decision.marker != marker:
      params.put(MARKER, decision.marker, block=True)
    cloudlog.info(f"fork_first_setup: set {[k for k, _ in decision.writes] or 'nothing'}, marker {decision.marker}: {decision.reason}")
  except Exception as e:
    cloudlog.exception(f"Error in the fork's first setup: {e}")


def note_restored_backup(params, backup_keys) -> None:
  """Call after a settings backup was restored, with the names of the params in the backup. A backup that holds a setting of this fork but not the
  marker was made by a fork version before this setup: the fork ran before, so the setup is over and the restored settings stay. A backup of this
  version brings its own marker. A backup of plain sunnypilot holds none of these settings and changes nothing. Never raises."""
  try:
    keys = {str(k).lower() for k in backup_keys}  # the restore ignores the case of a name
    if MARKER.lower() in keys or not any(k.lower() in keys for k in FORK_ONLY_KEYS):
      return
    if params.get(MARKER) != DONE:
      params.put(MARKER, DONE, block=True)
      cloudlog.info("fork_first_setup: marker done, the restored backup holds settings of an earlier fork version")
  except Exception as e:
    cloudlog.exception(f"Error in the fork's first setup after a restore: {e}")
