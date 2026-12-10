"""Tests for speed-binned learning in torqued (vehicle-agnostic).

Uses get_speed_dep_config() to discover configured cars.
All tests are driven by config, not hardcoded fingerprints.
"""
import math

import numpy as np
import unittest

from unittest.mock import MagicMock, patch
from opendbc.car.structs import car
from openpilot.cereal import log
from opendbc.sunnypilot.car.interfaces import get_speed_dep_config
from openpilot.selfdrive.locationd.torqued import (
  TorqueEstimator, TorqueBuckets, VERSION, MIN_FILTER_DECAY,
  STEER_BUCKET_BOUNDS, FRICTION_FACTOR, slope2rot,
)
from openpilot.sunnypilot.selfdrive.locationd.torqued_ext import (
  DEFAULT_SPEED_BIN_BOUNDS as SPEED_BIN_BOUNDS, DEFAULT_SPEED_BIN_CENTERS as SPEED_BIN_CENTERS,
  TorqueEstimatorExt, SpeedBinMoment, SpeedBinMomentBank, MOMENT_SPEED_BIN_CENTERS,
  MOMENT_ESS_CAP, MOMENT_MIN_ESS, MOMENT_MIN_XSTD, MOMENT_CACHE_ROW,
  MOMENT_DENSITY_CEILING, MOMENT_DENSITY_FLOOR, MOMENT_SPEED_KERNEL_H, MOMENT_KERNEL_MIN,
  MOMENT_MIN_IN_BIN_ESS, MOMENT_MIN_LAT_ACCEL_FACTOR,
  MOMENT_DENSITY_CEILING_HI, MOMENT_DENSITY_CEILING_V, moment_density_ceiling, moment_min_in_bin_ess,
  MOMENT_LOW_NODE_ONLY_BELOW, is_low_node,
  MOMENT_MIN_SPEED, LOW_NODE_MIN_LAF_RATIO, LOW_NODE_MAX_LAF_RATIO, LOW_NODE_REF_SPEED, LOW_NODE_MIN_IN_BIN_ESS,
)
from openpilot.common.parameterized import parameterized
from openpilot.sunnypilot.selfdrive.test.approx import approx

# Discover configured cars
SPEED_DEP_CARS = get_speed_dep_config()
SPEED_DEP_FINGERPRINT = next(iter(SPEED_DEP_CARS)) if SPEED_DEP_CARS else None

# Sentinel fingerprint that must not appear in speed_dependent.toml
NON_SPEED_DEP_FINGERPRINT = 'NOT_IN_SPEED_DEP_TOML'
assert NON_SPEED_DEP_FINGERPRINT not in SPEED_DEP_CARS, f"{NON_SPEED_DEP_FINGERPRINT} unexpectedly in speed_dependent.toml"

# Plain unittest.TestCase, not OpenpilotTestCase: every test here mocks Params, so it needs no
# param prefix, and OpenpilotTestCase's fixture shim reads a test's signature - which @patch
# rewrites - so the injected mock arguments would be mistaken for fixtures.
# Both Params locations need mocking: torqued.py (cache) and torqued_ext.py (toggles)
PATCH_PARAMS = 'openpilot.selfdrive.locationd.torqued.Params'
PATCH_EXT_PARAMS = 'openpilot.sunnypilot.selfdrive.locationd.torqued_ext.Params'


def _setup_ext_mock(mock_ext_params_cls, speed_dep_on, enforce_on=None, moment_on=False):
  """Configure the torqued_ext Params mock for toggle state.
  EnforceTorqueControl follows speed_dep_on unless overridden: speed-dep
  requires Enforce since its settings live behind the Enforce-gated panel."""
  if enforce_on is None:
    enforce_on = speed_dep_on
  def _get_bool(param):
    if param == "SpeedDependentTorqueToggle":
      return speed_dep_on
    if param == "EnforceTorqueControl":
      return enforce_on
    if param == "SpeedDependentTorqueMomentToggle":
      return moment_on
    return False
  mock_ext_params_cls.return_value.get_bool.side_effect = _get_bool
  mock_ext_params_cls.return_value.get.return_value = None


def make_mock_CP(fingerprint=None, lat_accel_factor=1.25, friction=0.125):
  if fingerprint is None:
    fingerprint = SPEED_DEP_FINGERPRINT
  CP = MagicMock()
  CP.brand = 'test'
  CP.carFingerprint = fingerprint
  CP.lateralTuning.which.return_value = 'torque'
  CP.lateralTuning.torque.friction = friction
  CP.lateralTuning.torque.latAccelFactor = lat_accel_factor
  return CP


class TestSpeedDepConfig(unittest.TestCase):
  """Config-level tests that don't need a TorqueEstimator."""

  @unittest.skipIf(SPEED_DEP_FINGERPRINT is None, "No cars in speed_dependent.toml")
  def test_speed_dep_config_has_entries(self):
    assert len(SPEED_DEP_CARS) > 0

  def test_version_exists(self):
    assert VERSION >= 1

  def test_speed_bin_bounds_cover_full_range(self):
    all_bounds = [b for bounds in SPEED_BIN_BOUNDS for b in bounds]
    assert min(all_bounds) == 5
    assert max(all_bounds) >= 35

  def test_speed_bin_centers_match_bounds(self):
    for center, (lo, hi) in zip(SPEED_BIN_CENTERS, SPEED_BIN_BOUNDS, strict=True):
      assert center >= lo
      assert center <= hi


@unittest.skipIf(SPEED_DEP_FINGERPRINT is None, "No cars in speed_dependent.toml")
class TestSpeedBinnedLearning(unittest.TestCase):
  """Test speed-binned learning with toggle ON."""

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_speed_bins_initialized(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    for fingerprint in SPEED_DEP_CARS:
      est = TorqueEstimator(make_mock_CP(fingerprint=fingerprint))
      assert est.speed_binned
      # Bins are lazy-initialized on first point
      est._on_torque_point(0.1, 0.3, 10.0)
      assert len(est.speed_bin_points) == len(SPEED_BIN_BOUNDS)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_speed_bin_routing(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    for bin_idx, (lo, hi) in enumerate(SPEED_BIN_BOUNDS):
      est = TorqueEstimator(make_mock_CP())
      vego = (lo + hi) / 2.0
      est._on_torque_point(0.1, 0.3, vego)
      assert len(est.speed_bin_points[bin_idx]) == 1, \
        f"bin {bin_idx} ({lo}-{hi} m/s) should have 1 point at vego={vego}"
      for j in range(len(SPEED_BIN_BOUNDS)):
        if j != bin_idx:
          assert len(est.speed_bin_points[j]) == 0, \
            f"bin {j} should be empty when vego={vego}"

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_cereal_message_fields(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    for fingerprint in SPEED_DEP_CARS:
      est = TorqueEstimator(make_mock_CP(fingerprint=fingerprint))
      # Trigger lazy bin init so _extend_msg populates fields
      est._on_torque_point(0.1, 0.3, 10.0)
      msg = est.get_msg()
      ltp = msg.lateralTorqueParameters
      assert len(ltp.speedBinCenters) == len(SPEED_BIN_CENTERS)
      assert len(ltp.speedBinLatAccelFactors) == len(SPEED_BIN_BOUNDS)
      assert len(ltp.speedBinFrictions) == len(SPEED_BIN_BOUNDS)
      assert len(ltp.speedBinValid) == len(SPEED_BIN_BOUNDS)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_global_fit_unchanged(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    est = TorqueEstimator(make_mock_CP(lat_accel_factor=1.25, friction=0.125))
    msg = est.get_msg()
    ltp = msg.lateralTorqueParameters
    assert ltp.latAccelFactorFiltered == approx(1.25, atol=1e-2)
    assert ltp.frictionCoefficientFiltered == approx(0.125, atol=1e-3)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_global_buckets_still_require_min_vel(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    est = TorqueEstimator(make_mock_CP())
    assert len(est.filtered_points) == 0


class TestToggleGate(unittest.TestCase):
  """Toggle OFF should disable speed-binning even for configured cars."""

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_toggle_off_no_speed_bins(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=False)
    if SPEED_DEP_FINGERPRINT:
      est = TorqueEstimator(make_mock_CP(fingerprint=SPEED_DEP_FINGERPRINT))
      assert not est.speed_binned

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_enforce_off_no_speed_bins(self, mock_params_cls, mock_ext):
    """Speed-dep requires EnforceTorqueControl even with its own toggle on."""
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, enforce_on=False)
    est = TorqueEstimator(make_mock_CP(fingerprint=NON_SPEED_DEP_FINGERPRINT))
    assert not est.speed_binned


class TestBackwardCompatibility(unittest.TestCase):
  """Cars with toggle OFF should be unaffected."""

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_unconfigured_car_no_speed_bins(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=False)
    est = TorqueEstimator(make_mock_CP(fingerprint=NON_SPEED_DEP_FINGERPRINT))
    assert not est.speed_binned

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_unconfigured_car_no_speed_bin_fields(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=False)
    est = TorqueEstimator(make_mock_CP(fingerprint=NON_SPEED_DEP_FINGERPRINT))
    msg = est.get_msg()
    ltp = msg.lateralTorqueParameters
    assert len(ltp.speedBinCenters) == 0
    assert len(ltp.speedBinLatAccelFactors) == 0
    assert len(ltp.speedBinFrictions) == 0
    assert len(ltp.speedBinValid) == 0

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_unconfigured_car_global_params_still_work(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=False)
    est = TorqueEstimator(make_mock_CP(fingerprint=NON_SPEED_DEP_FINGERPRINT, lat_accel_factor=2.0, friction=0.15))
    msg = est.get_msg()
    ltp = msg.lateralTorqueParameters
    assert ltp.latAccelFactorFiltered == approx(2.0, atol=1e-2)
    assert ltp.frictionCoefficientFiltered == approx(0.15, atol=1e-3)
    assert not est.speed_binned

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_unconfigured_car_no_speed_bin_attributes(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=False)
    est = TorqueEstimator(make_mock_CP(fingerprint=NON_SPEED_DEP_FINGERPRINT))
    assert not hasattr(est, 'speed_bin_points')
    assert not hasattr(est, 'speed_bin_filtered')

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_cal_percent_works_for_both(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    fingerprints = [NON_SPEED_DEP_FINGERPRINT]
    if SPEED_DEP_FINGERPRINT:
      fingerprints.append(SPEED_DEP_FINGERPRINT)
    for fp in fingerprints:
      est = TorqueEstimator(make_mock_CP(fingerprint=fp))
      msg = est.get_msg()
      assert msg.lateralTorqueParameters.calPerc == 0


class TestCentersToBoumds(unittest.TestCase):
  """Tests for _centers_to_bounds static method."""

  def test_midpoints_between_centers(self):
    bounds = TorqueEstimatorExt._centers_to_bounds([10.0, 20.0, 30.0])
    assert bounds[0] == (5, 15.0)   # lo=DEFAULT[0][0], hi=midpoint(10,20)
    assert bounds[1] == (15.0, 25.0)
    assert bounds[2] == (25.0, 40)  # hi=DEFAULT[-1][1]

  def test_single_center(self):
    bounds = TorqueEstimatorExt._centers_to_bounds([20.0])
    assert bounds == [(5, 40)]

  def test_edges_use_default_bounds(self):
    bounds = TorqueEstimatorExt._centers_to_bounds([7.0, 35.0])
    assert bounds[0][0] == 5    # DEFAULT_SPEED_BIN_BOUNDS[0][0]
    assert bounds[-1][1] == 40  # DEFAULT_SPEED_BIN_BOUNDS[-1][1]
    assert bounds[0][1] == approx((7.0 + 35.0) / 2)
    assert bounds[1][0] == approx((7.0 + 35.0) / 2)

  def test_contiguous_coverage(self):
    """Each bin's upper bound must equal the next bin's lower bound."""
    centers = [8.0, 15.0, 22.0, 30.0]
    bounds = TorqueEstimatorExt._centers_to_bounds(centers)
    for i in range(len(bounds) - 1):
      assert bounds[i][1] == approx(bounds[i + 1][0])


@unittest.skipIf(SPEED_DEP_FINGERPRINT is None, "No cars in speed_dependent.toml")
class TestCacheRestore(unittest.TestCase):
  """Tests for _restore_ext_cache."""

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_successful_restore_updates_filters(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    est = TorqueEstimator(make_mock_CP())
    est._on_torque_point(0.1, 0.3, 10.0)

    n_bins = len(est.speed_bin_bounds)
    cached_lafs = [float(i + 1) for i in range(n_bins)]
    cached_frictions = [float(i) * 0.01 for i in range(n_bins)]

    cache_ltp = MagicMock()
    cache_ltp.speedBinLatAccelFactors = cached_lafs
    cache_ltp.speedBinFrictions = cached_frictions
    cache_ltp.speedBinPoints = []  # wrong length, skipped

    est._restore_ext_cache(cache_ltp)

    for i in range(n_bins):
      assert est.speed_bin_filtered[i]['latAccelFactor'].x == approx(cached_lafs[i])
      assert est.speed_bin_filtered[i]['frictionCoefficient'].x == approx(cached_frictions[i])

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_mismatched_laf_length_rejected(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    est = TorqueEstimator(make_mock_CP())
    est._on_torque_point(0.1, 0.3, 10.0)

    original_laf = est.speed_bin_filtered[0]['latAccelFactor'].x

    cache_ltp = MagicMock()
    cache_ltp.speedBinLatAccelFactors = [999.0]  # wrong length
    cache_ltp.speedBinFrictions = [999.0]

    est._restore_ext_cache(cache_ltp)

    assert est.speed_bin_filtered[0]['latAccelFactor'].x == approx(original_laf)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_mismatched_friction_length_rejected(self, mock_params_cls, mock_ext):
    """Both LAF and friction must match bin count; if only one matches, nothing is restored."""
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    est = TorqueEstimator(make_mock_CP())
    est._on_torque_point(0.1, 0.3, 10.0)

    n_bins = len(est.speed_bin_bounds)
    original_laf = est.speed_bin_filtered[0]['latAccelFactor'].x

    cache_ltp = MagicMock()
    cache_ltp.speedBinLatAccelFactors = [999.0] * n_bins  # correct length
    cache_ltp.speedBinFrictions = [999.0]  # wrong length

    est._restore_ext_cache(cache_ltp)

    assert est.speed_bin_filtered[0]['latAccelFactor'].x == approx(original_laf)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_missing_points_still_restores_filters(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    est = TorqueEstimator(make_mock_CP())
    est._on_torque_point(0.1, 0.3, 10.0)

    n_bins = len(est.speed_bin_bounds)
    cached_lafs = [3.0 + i * 0.1 for i in range(n_bins)]
    cached_frictions = [0.2 + i * 0.01 for i in range(n_bins)]

    cache_ltp = MagicMock()
    cache_ltp.speedBinLatAccelFactors = cached_lafs
    cache_ltp.speedBinFrictions = cached_frictions
    cache_ltp.speedBinPoints = []  # empty — points not restored, but filters are

    est._restore_ext_cache(cache_ltp)

    for i in range(n_bins):
      assert est.speed_bin_filtered[i]['latAccelFactor'].x == approx(cached_lafs[i])
      assert est.speed_bin_filtered[i]['frictionCoefficient'].x == approx(cached_frictions[i])

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_getattr_decay_fallback(self, mock_params_cls, mock_ext):
    """_restore_ext_cache must work when self.decay is not set (init-time call order)."""
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    est = TorqueEstimator(make_mock_CP())
    est._on_torque_point(0.1, 0.3, 10.0)

    n_bins = len(est.speed_bin_bounds)
    saved_decay = est.decay
    del est.decay

    cache_ltp = MagicMock()
    cache_ltp.speedBinLatAccelFactors = [5.0] * n_bins
    cache_ltp.speedBinFrictions = [0.5] * n_bins
    cache_ltp.speedBinPoints = []

    est._restore_ext_cache(cache_ltp)

    assert est.speed_bin_filtered[0]['latAccelFactor'].x == approx(5.0)
    assert all(d == MIN_FILTER_DECAY for d in est.speed_bin_decays)

    est.decay = saved_decay

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_uses_actual_decay_when_available(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    est = TorqueEstimator(make_mock_CP())
    est._on_torque_point(0.1, 0.3, 10.0)

    n_bins = len(est.speed_bin_bounds)
    est.decay = 200  # set a custom decay value

    cache_ltp = MagicMock()
    cache_ltp.speedBinLatAccelFactors = [5.0] * n_bins
    cache_ltp.speedBinFrictions = [0.5] * n_bins
    cache_ltp.speedBinPoints = []

    est._restore_ext_cache(cache_ltp)

    assert all(d == 200 for d in est.speed_bin_decays)


def _make_cache_bytes(version=None, centers=None, lafs=None, frictions=None, n_bins=None):
  """Serialized log.Event holding a lateralTorqueParameters cache blob."""
  if n_bins is None:
    n_bins = len(SPEED_BIN_CENTERS)
  evt = log.Event.new_message()
  ltp = evt.init('lateralTorqueParameters')
  ltp.version = VERSION if version is None else version
  ltp.speedBinCenters = [float(c) for c in (SPEED_BIN_CENTERS if centers is None else centers)]
  ltp.speedBinLatAccelFactors = [float(v) for v in ([2.0 + 0.1 * i for i in range(n_bins)] if lafs is None else lafs)]
  ltp.speedBinFrictions = [float(v) for v in ([0.2 + 0.01 * i for i in range(n_bins)] if frictions is None else frictions)]
  ltp.speedBinValid = [True] * n_bins
  return evt.to_bytes()


def _make_prev_cp_bytes(fingerprint=NON_SPEED_DEP_FINGERPRINT, lat_accel_factor=1.25, friction=0.125):
  """Serialized CarParams as stored in CarParamsPrevRoute."""
  cp = car.CarParams.new_message()
  cp.carFingerprint = fingerprint
  cp.lateralTuning.init('torque')
  cp.lateralTuning.torque.friction = friction
  cp.lateralTuning.torque.latAccelFactor = lat_accel_factor
  return cp.to_bytes()


class TestCacheRestoreKeyGate(unittest.TestCase):
  """The Params-read restore path must honor the global learner's restore key.
  Uses an unconfigured car (default bins), so these run even with an empty TOML.
  Seed values are the offline 1.25/0.125 from make_mock_CP."""

  def _build_est(self, mock_ext, cache_bytes, cp_bytes):
    _setup_ext_mock(mock_ext, speed_dep_on=True)

    def _ext_get(param, **kwargs):
      if param == "LiveTorqueParameters":
        return cache_bytes
      if param == "CarParamsPrevRoute":
        return cp_bytes
      return None
    mock_ext.return_value.get.side_effect = _ext_get
    return TorqueEstimator(make_mock_CP(fingerprint=NON_SPEED_DEP_FINGERPRINT))

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_restore_accepted_when_key_matches(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    n_bins = len(SPEED_BIN_CENTERS)
    lafs = [3.0 + 0.1 * i for i in range(n_bins)]
    frictions = [0.15 + 0.01 * i for i in range(n_bins)]
    est = self._build_est(mock_ext, _make_cache_bytes(lafs=lafs, frictions=frictions), _make_prev_cp_bytes())
    for i in range(n_bins):
      assert est.speed_bin_filtered[i]['latAccelFactor'].x == approx(lafs[i], atol=1e-4)
      assert est.speed_bin_filtered[i]['frictionCoefficient'].x == approx(frictions[i], atol=1e-4)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_restore_rejected_on_version_mismatch(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    est = self._build_est(mock_ext, _make_cache_bytes(version=VERSION + 1), _make_prev_cp_bytes())
    assert est.speed_bin_filtered[0]['latAccelFactor'].x == approx(1.25)
    assert est.speed_bin_filtered[0]['frictionCoefficient'].x == approx(0.125)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_restore_rejected_on_different_car(self, mock_params_cls, mock_ext):
    """Same default bin centers on every unconfigured car — the key must still reject."""
    mock_params_cls.return_value.get.return_value = None
    est = self._build_est(mock_ext, _make_cache_bytes(), _make_prev_cp_bytes(fingerprint='SOME_OTHER_CAR'))
    assert est.speed_bin_filtered[0]['latAccelFactor'].x == approx(1.25)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_restore_rejected_on_changed_offline_values(self, mock_params_cls, mock_ext):
    """A torque-data update (new offline baseline) must invalidate the bins too."""
    mock_params_cls.return_value.get.return_value = None
    est = self._build_est(mock_ext, _make_cache_bytes(), _make_prev_cp_bytes(friction=0.2))
    assert est.speed_bin_filtered[0]['latAccelFactor'].x == approx(1.25)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_restore_rejected_without_prev_carparams(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    est = self._build_est(mock_ext, _make_cache_bytes(), None)
    assert est.speed_bin_filtered[0]['latAccelFactor'].x == approx(1.25)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_direct_pass_bypasses_key_gate(self, mock_params_cls, mock_ext):
    """Passing cache_ltp directly is the documented test seam: no key check."""
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    est = TorqueEstimator(make_mock_CP(fingerprint=NON_SPEED_DEP_FINGERPRINT))
    n_bins = len(est.speed_bin_bounds)

    cache_ltp = MagicMock()
    cache_ltp.speedBinCenters = list(SPEED_BIN_CENTERS)
    cache_ltp.speedBinLatAccelFactors = [5.0] * n_bins
    cache_ltp.speedBinFrictions = [0.5] * n_bins
    cache_ltp.speedBinPoints = []

    est._restore_ext_cache(cache_ltp)

    assert est.speed_bin_filtered[0]['latAccelFactor'].x == approx(5.0)


@unittest.skipIf(SPEED_DEP_FINGERPRINT is None, "No cars in speed_dependent.toml")
class TestNaNHandling(unittest.TestCase):
  """Tests for bin behavior when SVD fails."""

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_svd_failure_returns_false(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    est = TorqueEstimator(make_mock_CP())
    est._on_torque_point(0.1, 0.3, 10.0)

    target_bin = 1  # (8-12) range
    mock_bucket = MagicMock()
    mock_bucket.is_calculable.return_value = True
    mock_bucket.is_valid.return_value = False
    mock_bucket.get_points.return_value = np.zeros((10, 3))
    est.speed_bin_points[target_bin] = mock_bucket
    est._speed_bin_last_len[target_bin] = -1  # force recalculation

    with patch('numpy.linalg.svd', side_effect=np.linalg.LinAlgError):
      results = est._estimate_params_speed_binned()

    bin_results = dict(results)
    assert bin_results[target_bin] is False

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_valid_bin_svd_failure_resets_bin(self, mock_params_cls, mock_ext):
    """A bin with enough data that produces NaN/error should be reset."""
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    est = TorqueEstimator(make_mock_CP())
    est._on_torque_point(0.1, 0.3, 10.0)

    target_bin = 1
    mock_bucket = MagicMock()
    mock_bucket.is_calculable.return_value = True
    mock_bucket.is_valid.return_value = True  # enough data → triggers reset
    mock_bucket.get_points.return_value = np.zeros((10, 3))
    est.speed_bin_points[target_bin] = mock_bucket
    est._speed_bin_last_len[target_bin] = -1  # force recalculation

    with patch('numpy.linalg.svd', side_effect=np.linalg.LinAlgError):
      est._estimate_params_speed_binned()

    assert est.speed_bin_points[target_bin] is not mock_bucket
    assert isinstance(est.speed_bin_points[target_bin], TorqueBuckets)
    assert est.speed_bin_decays[target_bin] == MIN_FILTER_DECAY

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_non_valid_bin_svd_failure_preserves_bin(self, mock_params_cls, mock_ext):
    """A bin that is calculable but not valid should NOT be reset on SVD failure."""
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    est = TorqueEstimator(make_mock_CP())
    est._on_torque_point(0.1, 0.3, 10.0)

    target_bin = 1
    mock_bucket = MagicMock()
    mock_bucket.is_calculable.return_value = True
    mock_bucket.is_valid.return_value = False  # not enough data → no reset
    mock_bucket.get_points.return_value = np.zeros((10, 3))
    est.speed_bin_points[target_bin] = mock_bucket
    est._speed_bin_last_len[target_bin] = -1  # force recalculation

    with patch('numpy.linalg.svd', side_effect=np.linalg.LinAlgError):
      est._estimate_params_speed_binned()

    assert est.speed_bin_points[target_bin] is mock_bucket  # preserved


@unittest.skipIf(SPEED_DEP_FINGERPRINT is None, "No cars in speed_dependent.toml")
class TestGetMsgWithPoints(unittest.TestCase):
  """get_msg(with_points=True) should populate speedBinPoints."""

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_speed_bin_points_populated(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    est = TorqueEstimator(make_mock_CP())
    est._on_torque_point(0.1, 0.3, 10.0)
    est._on_torque_point(0.2, 0.4, 20.0)

    msg = est.get_msg(with_points=True)
    ltp = msg.lateralTorqueParameters
    assert len(ltp.speedBinPoints) == len(SPEED_BIN_BOUNDS)
    total_points = sum(len(bin_pts) for bin_pts in ltp.speedBinPoints)
    assert total_points >= 2

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_speed_bin_points_empty_without_flag(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    est = TorqueEstimator(make_mock_CP())
    est._on_torque_point(0.1, 0.3, 10.0)

    msg = est.get_msg(with_points=False)
    ltp = msg.lateralTorqueParameters
    assert len(ltp.speedBinPoints) == 0


class TestUnconfiguredCarToggleOn(unittest.TestCase):
  """Unconfigured car with speed-dep ON should use default bins and offline seeds."""

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_default_bins_created(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    est = TorqueEstimator(make_mock_CP(fingerprint=NON_SPEED_DEP_FINGERPRINT))
    assert est.speed_binned
    est._on_torque_point(0.1, 0.3, 10.0)
    assert len(est.speed_bin_bounds) == len(SPEED_BIN_BOUNDS)
    assert est.speed_bin_centers == list(SPEED_BIN_CENTERS)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_seeded_with_offline_values(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    est = TorqueEstimator(make_mock_CP(fingerprint=NON_SPEED_DEP_FINGERPRINT,
                                       lat_accel_factor=2.5, friction=0.18))
    est._on_torque_point(0.1, 0.3, 10.0)
    for i in range(len(SPEED_BIN_BOUNDS)):
      assert est.speed_bin_filtered[i]['latAccelFactor'].x == approx(2.5)
      assert est.speed_bin_filtered[i]['frictionCoefficient'].x == approx(0.18)


class TestOnTorquePointWhenOff(unittest.TestCase):
  """_on_torque_point should be a no-op when speed_binned is False."""

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_no_bins_created_when_off(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=False)
    est = TorqueEstimator(make_mock_CP(fingerprint=NON_SPEED_DEP_FINGERPRINT))
    est._on_torque_point(0.1, 0.3, 10.0)
    assert not hasattr(est, 'speed_bin_points')


@unittest.skipIf(SPEED_DEP_FINGERPRINT is None, "No cars in speed_dependent.toml")
class TestEnsureSpeedBinsIdempotency(unittest.TestCase):
  """_ensure_speed_bins should not re-init on subsequent calls."""

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_second_call_preserves_points(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True)
    est = TorqueEstimator(make_mock_CP())

    est._on_torque_point(0.1, 0.3, 10.0)
    # Bin for 10.0 m/s (8-12 range, index 1) should have 1 point
    assert len(est.speed_bin_points[1]) == 1

    est._on_torque_point(0.2, 0.4, 10.0)
    # Should now have 2 points (not re-initialized)
    assert len(est.speed_bin_points[1]) == 2


# --- Moment-matrix learner (SpeedDependentTorqueMomentToggle) ---
# These use the unconfigured-car path on purpose: speed_dependent.toml carries no
# entries, so the default bins are what actually runs on the device.

def _make_moment_est(fingerprint=NON_SPEED_DEP_FINGERPRINT):
  return TorqueEstimator(make_mock_CP(fingerprint=fingerprint))


def _balanced_points(n_per_bucket=40, slope=3.0, offset=0.0, noise=0.0, seed=0):
  """Points spread evenly over the steer buckets, so inverse-density weights settle
  near 1 and the fit is comparable with an unweighted one."""
  rng = np.random.default_rng(seed)
  xs, ys = [], []
  for lo, hi in STEER_BUCKET_BOUNDS:
    for k in range(n_per_bucket):
      x = lo + (hi - lo) * (k + 0.5) / n_per_bucket
      xs.append(x)
      ys.append(slope * x + offset + (rng.normal(0, noise) if noise else 0.0))
  order = rng.permutation(len(xs))
  return [(xs[i], ys[i]) for i in order]


class TestMomentToggleGate(unittest.TestCase):
  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_off_by_default_uses_point_store(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=False)
    est = _make_moment_est()
    assert est.speed_binned and not est.moment_learner
    assert len(est.speed_bin_points) == len(SPEED_BIN_BOUNDS)
    assert est.moment_bank is None

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_on_uses_moment_store(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
    est = _make_moment_est()
    assert est.moment_learner
    assert est.moment_bank is not None
    assert est.moment_bank.n == len(est.speed_bin_bounds)
    assert est.speed_bin_points == []

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_cannot_arm_without_speed_dep(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=False, enforce_on=True, moment_on=True)
    est = _make_moment_est()
    assert not est.speed_binned
    assert not est.moment_learner


class TestMomentAlgebra(unittest.TestCase):
  """The moment fit must be upstream's TLS, just evaluated on the moments."""

  def test_matches_upstream_svd(self):
    pts = _balanced_points(slope=2.8, offset=0.05, noise=0.03, seed=3)
    A = np.array([[x, 1.0, y] for x, y in pts])

    mom = SpeedBinMoment(STEER_BUCKET_BOUNDS)
    mom.M = A.T @ A                     # uniform weights, bypassing the density term
    mom.S = float(len(A))
    slope, friction = mom.fit(FRICTION_FACTOR)

    _, _, v = np.linalg.svd(A, full_matrices=False)
    exp_slope = float((-v.T[0:2, 2] / v.T[2, 2])[0])
    _, spread = np.matmul(A[:, [0, 2]], slope2rot(exp_slope)).T
    exp_friction = float(np.std(spread) * FRICTION_FACTOR)

    assert slope == approx(exp_slope, rtol=1e-6)
    assert friction == approx(exp_friction, rtol=1e-6)

  def test_recovers_known_slope_through_add(self):
    mom = SpeedBinMoment(STEER_BUCKET_BOUNDS)
    for x, y in _balanced_points(slope=3.1, noise=0.02, seed=5):
      mom.add(x, y, 1.0)
    assert mom.is_valid()
    slope, friction = mom.fit(FRICTION_FACTOR)
    assert slope == approx(3.1, atol=0.05)
    assert 0.0 <= friction < 0.2

  def test_not_identifiable_without_steer_spread(self):
    mom = SpeedBinMoment(STEER_BUCKET_BOUNDS)
    for _ in range(500):
      mom.add(0.05, 0.15, 1.0)          # every sample at the same steer
    assert mom.S >= MOMENT_MIN_ESS
    assert mom.x_std() < MOMENT_MIN_XSTD
    assert not mom.is_valid()

  def test_ess_cap_bounds_a_single_bad_sample(self):
    """The point of the cap: no one observation can move the fit much."""
    mom = SpeedBinMoment(STEER_BUCKET_BOUNDS)
    while mom.S < MOMENT_ESS_CAP:
      for x, y in _balanced_points(slope=3.0, noise=0.02, seed=7):
        mom.add(x, y, 1.0)
    before = mom.fit(FRICTION_FACTOR)[0]
    mom.add(-0.5, 1.0, 1.0)             # worst case inside torqued's accept envelope
    after = mom.fit(FRICTION_FACTOR)[0]
    assert abs(after - before) < 0.05, f"single sample moved slope by {after - before:.4f}"

  def test_density_weight_is_bounded(self):
    mom = SpeedBinMoment(STEER_BUCKET_BOUNDS)
    for _ in range(2000):
      mom.add(0.05, 0.15, 1.0)               # hammer one bucket
    rare = mom._density_weight(-0.45, 1.0)   # a starved bucket
    common = mom._density_weight(0.05, 1.0)
    assert rare <= MOMENT_DENSITY_CEILING
    assert common >= MOMENT_DENSITY_FLOOR
    assert rare > common


class TestMomentKernelRouting(unittest.TestCase):
  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_point_feeds_neighbouring_bins(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
    est = _make_moment_est()
    target = len(est.speed_bin_centers) // 2
    vego = est.speed_bin_centers[target]
    est._on_torque_point(0.1, 0.3, vego)

    weights = est.moment_bank.S
    assert weights[target] > 0
    assert weights[target] == max(weights), "nearest bin must get the most weight"
    assert weights[target + 1] > 0, "neighbour above must be informed too"
    assert weights[0] == 0, "a far bin must not be touched"

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_point_store_untouched_in_moment_mode(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
    est = _make_moment_est()
    est._on_torque_point(0.1, 0.3, 32.0)
    assert est.speed_bin_points == []


class TestMomentMessageAndCache(unittest.TestCase):
  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_cereal_fields_populated(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
    est = _make_moment_est()
    est._on_torque_point(0.1, 0.3, 20.0)
    n = len(est.speed_bin_bounds)
    ltp = est.get_msg().lateralTorqueParameters
    assert len(ltp.speedBinCenters) == n
    assert len(ltp.speedBinLatAccelFactors) == n
    assert len(ltp.speedBinValid) == n

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_cache_rows_are_moment_shaped(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
    est = _make_moment_est()
    for x, y in _balanced_points(n_per_bucket=10, seed=11):
      est._on_torque_point(x, y, 32.0)
    ltp = est.get_msg(with_points=True).lateralTorqueParameters
    assert len(ltp.speedBinPoints) == len(est.speed_bin_bounds)
    for rows in ltp.speedBinPoints:
      assert len(rows) == 1
      assert len(rows[0]) == MOMENT_CACHE_ROW

  def test_cache_roundtrip_preserves_fit(self):
    mom = SpeedBinMoment(STEER_BUCKET_BOUNDS)
    for x, y in _balanced_points(slope=2.9, noise=0.02, seed=13):
      mom.add(x, y, 1.0)
    row = mom.to_cache()

    restored = SpeedBinMoment(STEER_BUCKET_BOUNDS)
    assert restored.load_cache(row)
    assert restored.S == approx(mom.S)
    assert restored.S_in == approx(mom.S_in)
    assert restored.fit(FRICTION_FACTOR)[0] == approx(mom.fit(FRICTION_FACTOR)[0], rtol=1e-9)
    assert np.allclose(restored.dens, mom.dens)

  def test_cache_rejects_wrong_shape_and_garbage(self):
    mom = SpeedBinMoment(STEER_BUCKET_BOUNDS)
    assert not mom.load_cache([0.1, 0.2])                                  # a point row
    assert not mom.load_cache([0.0] * MOMENT_CACHE_ROW)                    # zero weight
    over = [1.0] * MOMENT_CACHE_ROW
    over[6] = MOMENT_ESS_CAP * 2                                           # weight above the cap
    assert not mom.load_cache(over)
    filled = SpeedBinMoment(STEER_BUCKET_BOUNDS)
    for x, y in _balanced_points(n_per_bucket=5, seed=17):
      filled.add(x, y, 1.0)
    row = filled.to_cache()
    row[0] = float('nan')
    assert not mom.load_cache(row)
    inconsistent = filled.to_cache()
    inconsistent[7] = inconsistent[6] * 2                                  # in-bin weight above total
    assert not mom.load_cache(inconsistent)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_restore_ignores_point_cache_in_moment_mode(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
    est = _make_moment_est()
    n = len(est.speed_bin_bounds)

    ltp = MagicMock()
    ltp.speedBinCenters = list(est.speed_bin_centers)   # must match, or restore bails early
    ltp.speedBinLatAccelFactors = [2.5] * n
    ltp.speedBinFrictions = [0.1] * n
    ltp.speedBinPoints = [[[0.1, 0.3], [0.2, 0.4]] for _ in range(n)]   # point-store cache

    est._restore_ext_cache(cache_ltp=ltp)
    assert (est.moment_bank.S == 0.0).all(), "point cache must not feed moments"
    # the 15 mph node: the nodes below it are clamped into their own window
    assert est.speed_bin_filtered[2]['latAccelFactor'].x == approx(2.5)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_restore_ignores_moment_cache_in_point_mode(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=False)
    est = _make_moment_est()
    n = len(est.speed_bin_bounds)

    filled = SpeedBinMoment(STEER_BUCKET_BOUNDS)
    for x, y in _balanced_points(n_per_bucket=5, seed=19):
      filled.add(x, y, 1.0)

    ltp = MagicMock()
    ltp.speedBinCenters = list(est.speed_bin_centers)   # must match, or restore bails early
    ltp.speedBinLatAccelFactors = [2.5] * n
    ltp.speedBinFrictions = [0.1] * n
    ltp.speedBinPoints = [[filled.to_cache()] for _ in range(n)]        # moment cache

    est._restore_ext_cache(cache_ltp=ltp)
    # restore must have run (filters took the cached values) but dropped the rows
    assert est.speed_bin_filtered[0]['latAccelFactor'].x == approx(2.5)
    assert all(len(b) == 0 for b in est.speed_bin_points), "moment cache must not feed point buckets"


class TestMomentSanityClip(unittest.TestCase):
  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_fit_clipped_to_bin_bounds(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
    est = _make_moment_est()
    # narrow the sanity window so a plausible fit is forced to clip
    est.speed_bin_lat_accel_factor_bounds = [(2.0, 2.2)] * len(est.speed_bin_bounds)
    est.speed_bin_friction_bounds = [(0.05, 0.15)] * len(est.speed_bin_bounds)

    for x, y in _balanced_points(slope=3.5, noise=0.01, seed=23):
      est._on_torque_point(x, y, 32.0)
    # the output filter ramps toward the clipped fit; iterate until converged
    for _ in range(400):
      results = est._estimate_params_speed_binned()

    fitted = [i for i, valid in results if valid]
    assert fitted, "feeding at 32 m/s must make that bin fit"
    for i in fitted:
      assert 2.0 <= est.speed_bin_filtered[i]['latAccelFactor'].x <= 2.2
      assert 0.05 <= est.speed_bin_filtered[i]['frictionCoefficient'].x <= 0.15

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_lat_accel_factor_floored_above_zero(self, mock_params_cls, mock_ext):
    """Relaxed sanity gives a 0.0 lower clip bound, but latAccelFactor is a divisor
    in the controller: the moment path must never converge to it."""
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
    est = _make_moment_est()
    n = len(est.speed_bin_bounds)
    est.speed_bin_lat_accel_factor_bounds = [(0.0, 4.0)] * n   # relaxed-shaped window

    # degenerate data: negative slope, so the raw clip target is the 0.0 bound
    for x, y in _balanced_points(slope=-1.0, noise=0.01, seed=37):
      est._on_torque_point(x, y, 32.0)
    for _ in range(400):
      est._estimate_params_speed_binned()

    for i in range(n):
      if est.moment_bank.S[i] > 0.0:
        assert est.speed_bin_filtered[i]['latAccelFactor'].x >= MOMENT_MIN_LAT_ACCEL_FACTOR - 1e-6

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_first_fit_ramps_instead_of_stepping(self, mock_params_cls, mock_ext):
    """One estimate pass must move the applied value only a filter step toward the
    fit, not jump to it — the transition the point path's low-pass also smooths."""
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
    est = _make_moment_est()
    n = len(est.speed_bin_bounds)
    est.speed_bin_lat_accel_factor_bounds = [(1.0, 4.0)] * n
    target = int(np.argmin(np.abs(np.asarray(est.speed_bin_centers) - 32.0)))
    seed = est.speed_bin_filtered[target]['latAccelFactor'].x

    for x, y in _balanced_points(slope=3.5, noise=0.01, seed=41):
      est._on_torque_point(x, y, 32.0)
    est._estimate_params_speed_binned()
    after_one = est.speed_bin_filtered[target]['latAccelFactor'].x
    assert abs(after_one - seed) < 0.2 * abs(3.5 - seed), "single pass must not step to the fit"

    for _ in range(400):
      est._estimate_params_speed_binned()
    assert est.speed_bin_filtered[target]['latAccelFactor'].x == approx(3.5, atol=0.05)


class TestMomentSampleGates(unittest.TestCase):
  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_below_min_speed_points_rejected(self, mock_params_cls, mock_ext):
    """Parking/creep points reach the hook (upstream has no lower speed gate there)
    but must not feed any bin — the point store drops them implicitly."""
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
    est = _make_moment_est()
    assert est.speed_bin_bounds[0][0] == approx(MOMENT_MIN_SPEED)
    for vego in (0.0, 1.0, MOMENT_MIN_SPEED - 0.01):
      est._on_torque_point(0.1, 0.3, vego)
    assert (est.moment_bank.S == 0.0).all()
    est._on_torque_point(0.1, 0.3, est.speed_bin_bounds[0][0])
    assert est.moment_bank.S[0] > 0.0

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_neighbour_only_data_cannot_validate(self, mock_params_cls, mock_ext):
    """A bin's fitted value may be neighbour-informed, but validity needs at least
    some data from the bin's own speed range."""
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
    est = _make_moment_est()
    # feed at one bin's center; a bin two nodes up only sees it through the kernel
    in_idx = next(i for i, (lo, hi) in enumerate(est.speed_bin_bounds) if lo <= 26.0 < hi)
    target = in_idx + 2
    for _ in range(30):
      for x, y in _balanced_points(n_per_bucket=5, slope=3.0, noise=0.02, seed=29):
        est._on_torque_point(x, y, 26.0)
    valid = dict(est._estimate_params_speed_binned())
    assert est.moment_bank.S[target] >= MOMENT_MIN_ESS, "kernel must still feed the neighbour bin"
    assert est.moment_bank.S_in[target] == 0.0
    assert not valid[target]
    assert valid[in_idx]

  def test_small_steer_data_cannot_validate(self):
    """Cruise-only steer (|x| < 0.15) passes the spread check but must fail inner
    steer-bucket coverage — point mode would never validate on it either."""
    mom = SpeedBinMoment(STEER_BUCKET_BOUNDS)
    rng = np.random.default_rng(31)
    for _ in range(500):
      x = float(rng.uniform(-0.15, 0.15))
      mom.add(x, 3.0 * x + float(rng.normal(0, 0.02)), 1.0)
    assert mom.S >= MOMENT_MIN_ESS and mom.S_in >= MOMENT_MIN_IN_BIN_ESS
    assert mom.x_std() >= MOMENT_MIN_XSTD
    assert not mom.is_valid()


class TestMomentDefaultGrid(unittest.TestCase):
  """Moment mode defaults to the uniform 5-mph grid; point mode keeps the coarse
  bins (it would starve on ~1/15 of the data per bin); a TOML speed_bp wins over
  both."""

  def test_grid_is_5mph_lattice(self):
    mph = np.asarray(MOMENT_SPEED_BIN_CENTERS) / 0.44704
    assert len(MOMENT_SPEED_BIN_CENTERS) == 17
    assert np.allclose(mph, np.arange(5, 90, 5), atol=0.01)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_moment_mode_uses_grid(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
    est = _make_moment_est()
    assert est.speed_bin_centers == MOMENT_SPEED_BIN_CENTERS
    # the 5 mph node spans 2.5-7.5 mph: the same midpoint rule as every other node
    assert est.speed_bin_bounds[0][0] == approx(2.5 * 0.44704)
    assert est.speed_bin_bounds[0][1] == approx(7.5 * 0.44704, atol=1e-3)
    assert est.speed_bin_bounds[-1][1] == 40
    for (_, hi), (lo, _) in zip(est.speed_bin_bounds[:-1], est.speed_bin_bounds[1:], strict=True):
      assert hi == approx(lo)
    n = len(est.speed_bin_bounds)
    assert len(est.speed_bin_filtered) == n
    assert len(est.speed_bin_lat_accel_factor_bounds) == n
    assert len(est.speed_bin_friction_bounds) == n

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_point_mode_keeps_coarse_bins(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=False)
    est = _make_moment_est()
    assert est.speed_bin_centers == list(SPEED_BIN_CENTERS)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_toml_speed_bp_wins_over_grid(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
    with patch('opendbc.sunnypilot.car.interfaces.get_speed_dep_config',
               return_value={'TOML_CAR': {'speed_bp': [10.0, 20.0, 30.0]}}):
      est = TorqueEstimator(make_mock_CP(fingerprint='TOML_CAR'))
    assert est.speed_bin_centers == [10.0, 20.0, 30.0]
    assert est.moment_bank.n == 3


def _oracle_feed(moments, centers, bounds, steer, la, vego):
  """The pre-bank production routing, verbatim: per-bin SpeedBinMoment updates
  with the loop-skip kernel cutoff, and below the old 5 m/s edge only the low
  nodes. The bank must reproduce this exactly."""
  if not (bounds[0][0] <= vego < bounds[-1][1]):
    return
  for center, (lo, hi), mom in zip(centers, bounds, moments, strict=True):
    if vego < MOMENT_LOW_NODE_ONLY_BELOW and not is_low_node(center):
      continue
    k = math.exp(-0.5 * ((vego - center) / MOMENT_SPEED_KERNEL_H) ** 2)
    if k >= MOMENT_KERNEL_MIN:
      mom.add(steer, la, k, in_bin=lo <= vego < hi)


class TestDensityCeilingRamp(unittest.TestCase):
  """The inverse-density ceiling ramps with speed so highway bins get the big-move
  leverage the road cannot supply on its own, while city bins keep exactly the
  weighting they have today."""

  def test_anchors_and_clamping(self):
    lo_v, hi_v = MOMENT_DENSITY_CEILING_V
    assert moment_density_ceiling([lo_v])[0] == approx(MOMENT_DENSITY_CEILING)
    assert moment_density_ceiling([hi_v])[0] == approx(MOMENT_DENSITY_CEILING_HI)
    # np.interp clamps, so a TOML grid outside the anchors never extrapolates
    assert moment_density_ceiling([0.0])[0] == approx(MOMENT_DENSITY_CEILING)
    assert moment_density_ceiling([lo_v - 5.0])[0] == approx(MOMENT_DENSITY_CEILING)
    assert moment_density_ceiling([hi_v + 20.0])[0] == approx(MOMENT_DENSITY_CEILING_HI)

  def test_monotone_over_the_default_grid(self):
    c = moment_density_ceiling(MOMENT_SPEED_BIN_CENTERS)
    assert len(c) == len(MOMENT_SPEED_BIN_CENTERS)
    assert np.all(np.diff(c) >= 0.0)
    assert c[0] == approx(MOMENT_DENSITY_CEILING)
    assert c[-1] == approx(MOMENT_DENSITY_CEILING_HI)

  def _feed(self, bank, n_pts=3000, seed=41):
    rng = np.random.default_rng(seed)
    steers = rng.normal(0.0, 0.12, n_pts)      # narrow, the way real steering is
    vegos = rng.uniform(6.0, 39.0, n_pts)
    las = 2.6 * steers + rng.normal(0.0, 0.05, n_pts)
    for s, la, v in zip(steers, las, vegos, strict=True):
      bank.add(float(s), float(la), float(v))
    return bank

  def test_low_anchor_bin_is_untouched_and_the_top_bin_is_not(self):
    """The reason for anchoring the ramp at the bottom: city bins already hit the
    equal-share target, so the change must be provably inert there."""
    centers = list(MOMENT_SPEED_BIN_CENTERS)
    bounds = TorqueEstimatorExt._centers_to_bounds(centers)
    ramped = self._feed(SpeedBinMomentBank(centers, bounds, STEER_BUCKET_BOUNDS))
    flat = self._feed(SpeedBinMomentBank(centers, bounds, STEER_BUCKET_BOUNDS,
                                         density_ceiling=MOMENT_DENSITY_CEILING))
    # a bin's weighting reads only its own dens row and its own ceiling, so the
    # low-anchor bin comes out bit-identical, not merely close
    assert np.array_equal(ramped.M[0], flat.M[0])
    assert np.array_equal(ramped.dens[0], flat.dens[0])
    assert ramped.S[0] == flat.S[0]
    # and the change has to actually bite at the top, or the ramp is pointless
    assert not np.allclose(ramped.M[-1], flat.M[-1])
    # up-weighting starved tail buckets widens the weighted steer spread, which is
    # exactly the leverage the top bin's slope was missing
    assert ramped.x_std()[-1] > flat.x_std()[-1]

  def test_scalar_override_still_supported(self):
    centers = list(MOMENT_SPEED_BIN_CENTERS)
    bounds = TorqueEstimatorExt._centers_to_bounds(centers)
    bank = SpeedBinMomentBank(centers, bounds, STEER_BUCKET_BOUNDS, density_ceiling=9.0)
    assert bank.density_ceiling.shape == (len(centers),)
    assert np.all(bank.density_ceiling == 9.0)
    with self.assertRaises(ValueError):
      SpeedBinMomentBank(centers, bounds, STEER_BUCKET_BOUNDS, density_ceiling=[1.0, 2.0])


class TestSpeedBinMomentCenterCeiling(unittest.TestCase):
  """SpeedBinMoment(center=...) must resolve the same ramped density ceiling the
  production bank uses for that bin, so offline replays weight points exactly
  like the device instead of silently reproducing the flat pre-ramp ceiling."""

  def test_center_resolves_the_ramped_ceiling(self):
    for c in (MOMENT_SPEED_BIN_CENTERS[0], 20.0, MOMENT_SPEED_BIN_CENTERS[-1], 99.0):
      mom = SpeedBinMoment(STEER_BUCKET_BOUNDS, center=c)
      assert mom.density_ceiling == approx(float(moment_density_ceiling(c)))

  def test_center_matches_the_bank_bin_for_bin(self):
    centers = list(MOMENT_SPEED_BIN_CENTERS)
    bounds = TorqueEstimatorExt._centers_to_bounds(centers)
    bank = SpeedBinMomentBank(centers, bounds, STEER_BUCKET_BOUNDS)
    for i, c in enumerate(centers):
      assert SpeedBinMoment(STEER_BUCKET_BOUNDS, center=c).density_ceiling == approx(float(bank.density_ceiling[i]))

  def test_explicit_ceiling_wins_over_center(self):
    mom = SpeedBinMoment(STEER_BUCKET_BOUNDS, density_ceiling=9.0, center=40.0)
    assert mom.density_ceiling == 9.0

  def test_bare_default_stays_flat(self):
    """Cache-row decoding never weights points, so the bare constructor keeps the
    flat pre-ramp ceiling; replays must pass center= (see class docstring)."""
    assert SpeedBinMoment(STEER_BUCKET_BOUNDS).density_ceiling == MOMENT_DENSITY_CEILING


class TestBankMatchesReference(unittest.TestCase):
  """SpeedBinMomentBank must reproduce the per-bin SpeedBinMoment loop: same
  state, same fits, same validity, over a mixed random stream that includes
  out-of-range speeds and steers and ESS-cap saturation."""

  def _run_pair(self, centers, ess_cap, n_pts=4000, seed=101):
    centers = list(centers)
    # the moment grid with its own 2.5 mph edge, so the low-node-only routing below 5 m/s is exercised
    bounds = TorqueEstimatorExt._centers_to_bounds(centers, MOMENT_MIN_SPEED if centers == MOMENT_SPEED_BIN_CENTERS else None)
    # center= resolves each bin's ramped ceiling — the construction any
    # device-parity replay should copy
    moments = [SpeedBinMoment(STEER_BUCKET_BOUNDS, ess_cap=ess_cap, center=c)
               for c in centers]
    bank = SpeedBinMomentBank(centers, bounds, STEER_BUCKET_BOUNDS, ess_cap=ess_cap)
    rng = np.random.default_rng(seed)
    steers = rng.uniform(-0.6, 0.6, n_pts)     # some outside the tracked steer range
    vegos = rng.uniform(2.0, 42.0, n_pts)      # some below/above the bin range
    las = 2.6 * steers + rng.normal(0.0, 0.1, n_pts)
    for s, la, v in zip(steers, las, vegos, strict=True):
      _oracle_feed(moments, centers, bounds, float(s), float(la), float(v))
      bank.add(float(s), float(la), float(v))
    return moments, bank

  def _assert_state_parity(self, moments, bank):
    for i, mom in enumerate(moments):
      assert np.allclose(bank.M[i], mom.M, rtol=1e-9, atol=1e-12), f"M mismatch bin {i}"
      assert bank.S[i] == approx(mom.S, rtol=1e-9, atol=1e-12)
      assert bank.S_in[i] == approx(mom.S_in, rtol=1e-9, atol=1e-12)
      assert np.allclose(bank.dens[i], mom.dens, rtol=1e-9, atol=1e-12), f"dens mismatch bin {i}"

  @parameterized.expand([SPEED_BIN_CENTERS, MOMENT_SPEED_BIN_CENTERS])
  def test_state_and_fit_parity(self, centers):
    moments, bank = self._run_pair(centers, MOMENT_ESS_CAP)
    self._assert_state_parity(moments, bank)
    slopes, frictions, ok = bank.fit(FRICTION_FACTOR)
    valid = bank.is_valid()
    xs = bank.x_std()
    for i, mom in enumerate(moments):
      ref = mom.fit(FRICTION_FACTOR) if mom.S > 0.0 else None
      assert bool(ok[i]) == (ref is not None), f"fit-ok mismatch bin {i}"
      if ref is not None:
        assert slopes[i] == approx(ref[0], rtol=1e-9, atol=1e-9)
        assert frictions[i] == approx(ref[1], rtol=1e-9, atol=1e-9)
      assert bool(valid[i]) == mom.is_valid(), f"validity mismatch bin {i}"
      assert xs[i] == approx(mom.x_std(), rtol=1e-9, atol=1e-12)

  def test_parity_through_cap_saturation(self):
    # a tiny cap exercises the forgetting rescale on nearly every point
    moments, bank = self._run_pair(MOMENT_SPEED_BIN_CENTERS, ess_cap=50.0, n_pts=1500, seed=7)
    assert (bank.S >= 49.0).any(), "cap must actually be reached for this test to bite"
    self._assert_state_parity(moments, bank)

  def test_cache_rows_interchangeable(self):
    moments, bank = self._run_pair(SPEED_BIN_CENTERS, MOMENT_ESS_CAP, n_pts=1500, seed=13)
    bounds = TorqueEstimatorExt._centers_to_bounds(list(SPEED_BIN_CENTERS))
    bank2 = SpeedBinMomentBank(SPEED_BIN_CENTERS, bounds, STEER_BUCKET_BOUNDS)
    for i, mom in enumerate(moments):
      if bank.S[i] <= 0.0:
        continue
      restored = SpeedBinMoment(STEER_BUCKET_BOUNDS)
      assert restored.load_cache(bank.to_cache(i))
      assert restored.fit(FRICTION_FACTOR)[0] == approx(mom.fit(FRICTION_FACTOR)[0], rtol=1e-9)
      assert bank2.load_cache(i, mom.to_cache())
      assert bank2.S[i] == approx(mom.S)
    assert not bank2.load_cache(0, [0.1, 0.2])                # a point row
    assert not bank2.load_cache(0, [0.0] * MOMENT_CACHE_ROW)  # zero weight

  def test_reset_bin_clears_only_that_row(self):
    moments, bank = self._run_pair(SPEED_BIN_CENTERS, MOMENT_ESS_CAP, n_pts=800, seed=17)
    before = bank.S.copy()
    bank.reset_bin(2)
    assert bank.S[2] == 0.0 and bank.S_in[2] == 0.0
    assert not bank.M[2].any() and not bank.dens[2].any()
    others = [i for i in range(bank.n) if i != 2]
    assert np.allclose(bank.S[others], before[others])


# --- 5 and 10 mph nodes (2026-12 road trial) ---

OLD_MOMENT_CENTERS = [round(mph * 0.44704, 3) for mph in range(15, 90, 5)]   # the moment grid before the low nodes


def _old_grid_bank(seed=53, n_pts=6000):
  """A bank on the 15-node grid with its 5 m/s lower edge, as the earlier build ran it."""
  bank = SpeedBinMomentBank(OLD_MOMENT_CENTERS, TorqueEstimatorExt._centers_to_bounds(OLD_MOMENT_CENTERS),
                            STEER_BUCKET_BOUNDS)
  rng = np.random.default_rng(seed)
  for _ in range(n_pts):
    s = float(rng.uniform(-0.5, 0.5))
    bank.add(s, 2.4 * s + float(rng.normal(0.0, 0.05)), float(rng.uniform(5.0, 40.0)))
  return bank


def _old_grid_cache_bytes(bank, centers=None):
  """Serialized cache as the 15-node build wrote it (LiveTorqueParameters)."""
  centers = OLD_MOMENT_CENTERS if centers is None else centers
  evt = log.Event.new_message()
  ltp = evt.init('lateralTorqueParameters')
  ltp.version = VERSION
  ltp.speedBinCenters = [float(c) for c in centers]
  ltp.speedBinLatAccelFactors = [1.8 + 0.07 * i for i in range(len(centers))]
  ltp.speedBinFrictions = [0.16 - 0.005 * i for i in range(len(centers))]
  ltp.speedBinValid = [bool(v) for v in bank.is_valid()][:len(centers)]
  ltp.speedBinPoints = [[bank.to_cache(i)] for i in range(len(centers))]
  return evt.to_bytes()


def _est_from_cache(mock_ext, cache_bytes, moment_on=True):
  """Estimator restored through the device path (Params read + restore key gate)."""
  _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=moment_on)

  def _ext_get(param, **kwargs):
    if param == "LiveTorqueParameters":
      return cache_bytes
    if param == "CarParamsPrevRoute":
      return _make_prev_cp_bytes()
    return None
  mock_ext.return_value.get.side_effect = _ext_get
  return TorqueEstimator(make_mock_CP(fingerprint=NON_SPEED_DEP_FINGERPRINT))


class TestLowNodeGrid(unittest.TestCase):
  """Adding the 5/10 mph nodes and the 2.5 mph edge must leave the 15-85 mph nodes
  as they were (design C), and the point store as it was (design B)."""

  def test_density_ceiling_anchors_kept_at_15_and_85_mph(self):
    assert MOMENT_DENSITY_CEILING_V == (OLD_MOMENT_CENTERS[0], OLD_MOMENT_CENTERS[-1])
    c = moment_density_ceiling(MOMENT_SPEED_BIN_CENTERS)
    assert c[0] == MOMENT_DENSITY_CEILING and c[1] == MOMENT_DENSITY_CEILING
    old = np.interp(OLD_MOMENT_CENTERS, (OLD_MOMENT_CENTERS[0], OLD_MOMENT_CENTERS[-1]),
                    (MOMENT_DENSITY_CEILING, MOMENT_DENSITY_CEILING_HI))
    assert np.array_equal(c[2:], old)

  def test_present_nodes_learn_the_same_above_12_5_mph(self):
    """On data the old grid also accepted into the same node ranges, the 15-85 mph
    nodes of the new grid end in the state the old grid's nodes end in."""
    old = SpeedBinMomentBank(OLD_MOMENT_CENTERS, TorqueEstimatorExt._centers_to_bounds(OLD_MOMENT_CENTERS),
                             STEER_BUCKET_BOUNDS)
    new = SpeedBinMomentBank(MOMENT_SPEED_BIN_CENTERS,
                             TorqueEstimatorExt._centers_to_bounds(MOMENT_SPEED_BIN_CENTERS, MOMENT_MIN_SPEED),
                             STEER_BUCKET_BOUNDS)
    assert new.bounds[2][0] == approx(12.5 * 0.44704, atol=1e-3)
    rng = np.random.default_rng(61)
    for _ in range(4000):
      s, v = float(rng.uniform(-0.5, 0.5)), float(rng.uniform(new.bounds[2][0], 40.0))
      la = 2.5 * s + float(rng.normal(0.0, 0.05))
      old.add(s, la, v)
      new.add(s, la, v)
    assert np.allclose(new.M[2:], old.M, rtol=1e-12, atol=0.0)
    assert np.allclose(new.S[2:], old.S, rtol=1e-12, atol=0.0)
    assert np.allclose(new.S_in[2:], old.S_in, rtol=1e-12, atol=0.0)
    assert np.allclose(new.dens[2:], old.dens, rtol=1e-12, atol=0.0)
    assert np.array_equal(new.is_valid()[2:], old.is_valid())

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_low_nodes_learn_from_their_own_range(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
    est = _make_moment_est()
    est._on_torque_point(0.1, 0.3, 3.0 * 0.44704)
    assert est.moment_bank.S_in[0] > 0.0 and est.moment_bank.S_in[1] == 0.0
    est._on_torque_point(0.1, 0.3, 9.0 * 0.44704)
    assert est.moment_bank.S_in[1] > 0.0

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_point_mode_keeps_5ms_edge(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=False)
    est = _make_moment_est()
    assert est.speed_bin_bounds[0][0] == 5
    est._on_torque_point(0.1, 0.3, 4.0)
    assert all(len(b) == 0 for b in est.speed_bin_points)
    est._on_torque_point(0.1, 0.3, 5.0)
    assert len(est.speed_bin_points[0]) == 1


class TestLowNodeCacheMigration(unittest.TestCase):
  """A cache of the 15-node grid loads into the 17-node grid (design D)."""

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_old_grid_cache_loads_into_matching_nodes(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    old = _old_grid_bank()
    assert old.is_valid().all(), "fixture must have learned nodes for this test to bite"
    est = _est_from_cache(mock_ext, _old_grid_cache_bytes(old))
    assert est.speed_bin_centers == MOMENT_SPEED_BIN_CENTERS
    bank = est.moment_bank
    for j in range(len(OLD_MOMENT_CENTERS)):
      i = j + 2
      assert est.speed_bin_filtered[i]['latAccelFactor'].x == approx(1.8 + 0.07 * j, atol=1e-5)
      assert est.speed_bin_filtered[i]['frictionCoefficient'].x == approx(0.16 - 0.005 * j, atol=1e-5)
      assert np.allclose(bank.to_cache(i), old.to_cache(j), rtol=1e-6, atol=1e-6), f"row mismatch, node {i}"
    assert np.array_equal(bank.is_valid()[2:], old.is_valid())
    # the added nodes start fresh at the seed (offline 1.25 / 0.125), with no evidence;
    # the restore lifts a seed under the low-node bound to it (0.7 x the cached 1.8)
    for i in (0, 1):
      assert est.speed_bin_filtered[i]['latAccelFactor'].x == approx(max(1.25, LOW_NODE_MIN_LAF_RATIO * 1.8), atol=1e-6)
      assert est.speed_bin_filtered[i]['frictionCoefficient'].x == approx(0.125)
      assert bank.S[i] == 0.0 and not bank.dens[i].any()
    ltp = est.get_msg().lateralTorqueParameters
    assert len(ltp.speedBinCenters) == 17
    assert list(ltp.speedBinValid) == [False, False] + [True] * 15

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_migrated_cache_round_trips_on_the_new_grid(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    est = _est_from_cache(mock_ext, _old_grid_cache_bytes(_old_grid_bank()))
    for x, y in _balanced_points(n_per_bucket=10, slope=1.5, noise=0.02, seed=67):
      est._on_torque_point(x, y, MOMENT_SPEED_BIN_CENTERS[0])
    evt = est.get_msg(with_points=True)
    est2 = _est_from_cache(mock_ext, evt.to_bytes())
    for i in range(17):
      assert np.allclose(est2.moment_bank.to_cache(i), est.moment_bank.to_cache(i), rtol=1e-6, atol=1e-6)
      assert est2.speed_bin_filtered[i]['latAccelFactor'].x == approx(est.speed_bin_filtered[i]['latAccelFactor'].x, atol=1e-5)

  def _assert_nothing_loaded(self, est):
    assert (est.moment_bank.S == 0.0).all() if est.moment_bank is not None else all(len(b) == 0 for b in est.speed_bin_points)
    for f in est.speed_bin_filtered:
      assert f['latAccelFactor'].x == approx(1.25)
      assert f['frictionCoefficient'].x == approx(0.125)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_cache_with_a_center_off_the_grid_restarts(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    centers = list(OLD_MOMENT_CENTERS)
    centers[3] = 13.0   # 29.1 mph, no such node
    self._assert_nothing_loaded(_est_from_cache(mock_ext, _old_grid_cache_bytes(_old_grid_bank(), centers)))

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_cache_with_a_repeated_center_restarts(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    centers = list(OLD_MOMENT_CENTERS)
    centers[4] = centers[3]
    self._assert_nothing_loaded(_est_from_cache(mock_ext, _old_grid_cache_bytes(_old_grid_bank(), centers)))

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_point_mode_keeps_the_strict_rule(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    sub = list(SPEED_BIN_CENTERS[:4])   # a subset of the point grid
    est = _est_from_cache(mock_ext, _old_grid_cache_bytes(_old_grid_bank(), sub), moment_on=False)
    self._assert_nothing_loaded(est)

  def test_node_map_rules(self):
    est = MagicMock()
    est.speed_bin_centers = list(MOMENT_SPEED_BIN_CENTERS)
    est.moment_learner = True
    node_map = TorqueEstimatorExt._cache_node_map
    assert node_map(est, list(MOMENT_SPEED_BIN_CENTERS)) == list(range(17))
    assert node_map(est, OLD_MOMENT_CENTERS) == list(range(2, 17))
    assert node_map(est, [c + 0.009 for c in OLD_MOMENT_CENTERS]) == list(range(2, 17))
    assert node_map(est, [c + 0.02 for c in OLD_MOMENT_CENTERS]) is None
    assert node_map(est, list(reversed(OLD_MOMENT_CENTERS))) is None
    assert node_map(est, []) is None
    est.moment_learner = False
    assert node_map(est, OLD_MOMENT_CENTERS) is None


class TestLowNodeLafBound(unittest.TestCase):
  """Nodes below 15 mph apply a latAccelFactor within [LOW_NODE_MIN_LAF_RATIO,
  LOW_NODE_MAX_LAF_RATIO] x the 15 mph node's applied value, and a friction no
  higher than that node's (design E and the review of 2026-12-09)."""

  REF_LAF = 2.0

  def _est_fed_low(self, mock_ext, slope, noise=0.01):
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
    est = _make_moment_est()
    # enough in-range weight to pass the low-node readiness gate (~1 per balanced point)
    for k in range(int(1.5 * LOW_NODE_MIN_IN_BIN_ESS / 80) + 1):
      for x, y in _balanced_points(n_per_bucket=10, slope=slope, noise=noise, seed=71 + k):
        est._on_torque_point(x, y, MOMENT_SPEED_BIN_CENTERS[0])
        est._on_torque_point(x, y, MOMENT_SPEED_BIN_CENTERS[1])
    # hold the reference: the 15 mph node keeps its applied value while it has no evidence
    ref = MOMENT_SPEED_BIN_CENTERS.index(LOW_NODE_REF_SPEED)
    assert ref == 2
    est.moment_bank.reset_bin(ref)
    est.speed_bin_filtered[ref]['latAccelFactor'].x = self.REF_LAF
    return est

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_low_fit_is_held_at_the_ratio(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    est = self._est_fed_low(mock_ext, slope=1.0)
    for _ in range(400):
      valid = dict(est._estimate_params_moment())
    assert est.moment_bank.is_valid()[:2].all(), "the low nodes must learn for this test to bite"
    # the 15 mph node has no evidence here, so they are not published as valid
    assert not any(valid[i] for i in (0, 1, 2))
    floor = LOW_NODE_MIN_LAF_RATIO * self.REF_LAF
    for i in (0, 1):
      assert est.speed_bin_filtered[i]['latAccelFactor'].x == approx(floor, atol=1e-3)
    # the data is all below 5 m/s, so the 20 mph node never saw it and keeps its seed
    assert est.moment_bank.S[3] == 0.0
    assert est.speed_bin_filtered[3]['latAccelFactor'].x == approx(1.25)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_fit_above_the_bound_is_untouched(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    est = self._est_fed_low(mock_ext, slope=1.6)
    for _ in range(400):
      est._estimate_params_moment()
    for i in (0, 1):
      assert est.speed_bin_filtered[i]['latAccelFactor'].x == approx(1.6, atol=0.05)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_bound_never_exceeds_the_upper_limit(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    est = self._est_fed_low(mock_ext, slope=1.0)
    est.speed_bin_lat_accel_factor_bounds = [(0.0, 1.2)] * len(est.speed_bin_bounds)   # upper limit below 0.7 x 2.0
    for _ in range(400):
      est._estimate_params_moment()
      for i in (0, 1):
        assert est.speed_bin_filtered[i]['latAccelFactor'].x <= 1.25 + 1e-9   # never past the seed / upper limit
    for i in (0, 1):
      assert est.speed_bin_filtered[i]['latAccelFactor'].x == approx(1.2, atol=1e-3)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_filter_takes_the_clipped_fit(self, mock_params_cls, mock_ext):
    """One pass from inside the window: the filter moves toward the bound, not toward
    the raw fit (the end-of-pass clamp alone would let it move further)."""
    mock_params_cls.return_value.get.return_value = None
    est = self._est_fed_low(mock_ext, slope=1.0)
    f = est.speed_bin_filtered[0]['latAccelFactor']
    f.x = 1.55   # inside [1.4, 1.625]: the bound and the sanity window's top
    est._estimate_params_moment()
    floor = LOW_NODE_MIN_LAF_RATIO * self.REF_LAF
    assert f.x == approx((1.0 - f.alpha) * 1.55 + f.alpha * floor)
    assert f.x > floor + 0.05

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_high_low_fit_is_held_at_the_upper_ratio(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    est = self._est_fed_low(mock_ext, slope=3.0)
    est.speed_bin_lat_accel_factor_bounds = [(0.0, 5.0)] * 17   # wide, as with the relaxed toggle
    for _ in range(400):
      est._estimate_params_moment()
    assert (est.moment_bank.fit(FRICTION_FACTOR)[0][:2] > 2.9).all(), "the fit must be above the bound to bite"
    for i in (0, 1):
      assert est.speed_bin_filtered[i]['latAccelFactor'].x == approx(LOW_NODE_MAX_LAF_RATIO * self.REF_LAF)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_low_friction_never_above_the_15mph_node(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    est = self._est_fed_low(mock_ext, slope=1.6, noise=0.15)
    est.speed_bin_filtered[2]['frictionCoefficient'].x = 0.07
    for _ in range(400):
      est._estimate_params_moment()
    assert (est.moment_bank.fit(FRICTION_FACTOR)[1][:2] > 0.08).all(), "the fit must be above the bound to bite"
    for i in (0, 1):
      assert est.speed_bin_filtered[i]['frictionCoefficient'].x == approx(0.07)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_low_friction_has_no_new_lower_bound(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    est = self._est_fed_low(mock_ext, slope=1.6)
    est.speed_bin_filtered[2]['frictionCoefficient'].x = 0.18
    for _ in range(400):
      est._estimate_params_moment()
    fric_lo = est.speed_bin_friction_bounds[0][0]
    assert (est.moment_bank.fit(FRICTION_FACTOR)[1][:2] < fric_lo).all()
    for i in (0, 1):
      assert est.speed_bin_filtered[i]['frictionCoefficient'].x == approx(fric_lo)   # the sanity window, not 0.18

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_bounds_hold_after_every_pass_with_a_moving_reference(self, mock_params_cls, mock_ext):
    """The 15 mph node's applied values step up and down while it also learns, so
    its filter moves inside every pass; the published low-node values stay inside
    the bounds of that same pass, with no lag."""
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
    est = _make_moment_est()
    est.speed_bin_lat_accel_factor_bounds = [(0.0, 5.0)] * 17
    est.speed_bin_friction_bounds = [(0.0, 0.5)] * 17
    c = MOMENT_SPEED_BIN_CENTERS
    for k in range(int(1.5 * LOW_NODE_MIN_IN_BIN_ESS / 80) + 1):
      for x, y in _balanced_points(n_per_bucket=10, slope=0.8, noise=0.1, seed=301 + k):
        est._on_torque_point(x, y, c[0])
      for x, y in _balanced_points(n_per_bucket=10, slope=3.5, noise=0.01, seed=401 + k):
        est._on_torque_point(x, y, c[1])
    for k in range(4):
      for x, y in _balanced_points(n_per_bucket=10, slope=2.6, noise=0.02, seed=501 + k):
        est._on_torque_point(x, y, c[2])
    n_checked = 0
    for ref_laf, ref_fric in ((1.6, 0.12), (3.0, 0.03), (1.3, 0.2), (2.4, 0.05), (1.9, 0.1)):
      est.speed_bin_filtered[2]['latAccelFactor'].x = ref_laf
      est.speed_bin_filtered[2]['frictionCoefficient'].x = ref_fric
      for _ in range(30):
        ltp = est.get_msg().lateralTorqueParameters
        lafs, frics = list(ltp.speedBinLatAccelFactors), list(ltp.speedBinFrictions)
        for i in (0, 1):
          assert LOW_NODE_MIN_LAF_RATIO * lafs[2] - 1e-6 <= lafs[i] <= LOW_NODE_MAX_LAF_RATIO * lafs[2] + 1e-6, (ref_laf, i)
          assert frics[i] <= frics[2] + 1e-7, (ref_fric, i)
        n_checked += ltp.speedBinValid[0] and ltp.speedBinValid[1]
    assert n_checked > 100, "the low nodes must be published as valid for this test to bite"

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_limits_follow_the_15mph_node(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
    est = _make_moment_est()
    est.speed_bin_filtered[2]['latAccelFactor'].x = 1.8
    est.speed_bin_filtered[2]['frictionCoefficient'].x = 0.15
    limits = est._low_node_limits()
    assert sorted(limits) == [0, 1]
    for i in (0, 1):
      assert list(limits[i]) == approx([LOW_NODE_MIN_LAF_RATIO * 1.8, LOW_NODE_MAX_LAF_RATIO * 1.8, 0.15])
    est.speed_bin_filtered[2]['latAccelFactor'].x = float('nan')
    est.speed_bin_filtered[2]['frictionCoefficient'].x = float('inf')
    assert est._low_node_limits() == dict.fromkeys((0, 1), (-math.inf, math.inf, math.inf))

  def test_windows_never_invert(self):
    narrow = TorqueEstimatorExt._narrow
    assert narrow(0.5, 1.2, 1.4, 2.0) == (1.2, 1.2)     # bound above the window: its top
    assert narrow(1.5, 3.0, 0.7, 1.0) == (1.5, 1.5)     # bound below the window: its bottom
    assert narrow(0.5, 5.0, 1.4, 2.0) == (1.4, 2.0)
    assert narrow(0.0625, 0.1875, -math.inf, 0.05) == (0.0625, 0.0625)
    assert narrow(0.0, 1.0, -math.inf, math.inf) == (0.0, 1.0)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_no_bound_without_a_15mph_node(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=False)
    est = _make_moment_est()   # point-mode default grid: 6.5 m/s is 14.5 mph, not a 15 mph node
    assert est._low_node_limits() == {}

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_point_store_clip_takes_the_bound(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=False)
    with patch('opendbc.sunnypilot.car.interfaces.get_speed_dep_config',
               return_value={'TOML_CAR': {'speed_bp': [5.5, LOW_NODE_REF_SPEED, 10.0]}}):
      est = TorqueEstimator(make_mock_CP(fingerprint='TOML_CAR'))
    est.speed_bin_lat_accel_factor_bounds = [(0.0, 5.0)] * 3
    est.speed_bin_filtered[1]['latAccelFactor'].x = self.REF_LAF
    xs = np.linspace(-0.4, 0.4, 41)
    pts = np.column_stack([xs, np.ones_like(xs), 1.0 * xs])   # slope 1.0
    for i in (0, 2):
      bucket = MagicMock()
      bucket.is_calculable.return_value = True
      bucket.is_valid.return_value = True
      bucket.get_points.return_value = pts
      est.speed_bin_points[i] = bucket
      est._speed_bin_last_len[i] = -1
      est.speed_bin_filtered[i]['latAccelFactor'] = MagicMock()
    est._estimate_params_speed_binned()
    below = est.speed_bin_filtered[0]['latAccelFactor'].update.call_args[0][0]
    above = est.speed_bin_filtered[2]['latAccelFactor'].update.call_args[0][0]
    assert below == approx(LOW_NODE_MIN_LAF_RATIO * self.REF_LAF)
    assert above == approx(1.0, atol=1e-6)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_point_store_takes_the_upper_bounds_and_the_end_clamp(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=False)
    with patch('opendbc.sunnypilot.car.interfaces.get_speed_dep_config',
               return_value={'TOML_CAR': {'speed_bp': [5.5, LOW_NODE_REF_SPEED, 10.0]}}):
      est = TorqueEstimator(make_mock_CP(fingerprint='TOML_CAR'))
    est.speed_bin_lat_accel_factor_bounds = [(0.0, 5.0)] * 3
    est.speed_bin_friction_bounds = [(0.0, 1.0)] * 3
    est.speed_bin_filtered[1]['latAccelFactor'].x = self.REF_LAF
    est.speed_bin_filtered[1]['frictionCoefficient'].x = 0.05
    xs = np.linspace(-0.4, 0.4, 41)
    pts = np.column_stack([xs, np.ones_like(xs), 3.0 * xs + np.where(np.arange(41) % 2, 0.1, -0.1)])   # slope 3.0, spread
    bucket = MagicMock()
    bucket.is_calculable.return_value = True
    bucket.is_valid.return_value = True
    bucket.get_points.return_value = pts
    est.speed_bin_points[0] = bucket
    est._speed_bin_last_len[0] = -1
    est.speed_bin_filtered[0]['latAccelFactor'].x = 4.0      # state far outside: the end clamp brings it in
    est.speed_bin_filtered[0]['frictionCoefficient'].x = 0.5
    valid = dict(est._estimate_params_speed_binned())
    assert est.speed_bin_filtered[0]['latAccelFactor'].x == approx(LOW_NODE_MAX_LAF_RATIO * self.REF_LAF)
    assert est.speed_bin_filtered[0]['frictionCoefficient'].x == approx(0.05)
    assert not valid[0], "the 15 mph node has no points, so the node below it is not published as valid"


class TestLowNodeReadiness(unittest.TestCase):
  """Nodes below 15 mph need LOW_NODE_MIN_IN_BIN_ESS of in-range weight before they
  are applied; the 15-85 mph nodes keep MOMENT_MIN_IN_BIN_ESS."""

  def test_gate_by_node(self):
    assert LOW_NODE_MIN_IN_BIN_ESS > MOMENT_MIN_IN_BIN_ESS
    g = moment_min_in_bin_ess(MOMENT_SPEED_BIN_CENTERS)
    assert list(g[:2]) == [LOW_NODE_MIN_IN_BIN_ESS] * 2
    assert list(g[2:]) == [MOMENT_MIN_IN_BIN_ESS] * 15
    bank = SpeedBinMomentBank(MOMENT_SPEED_BIN_CENTERS,
                              TorqueEstimatorExt._centers_to_bounds(MOMENT_SPEED_BIN_CENTERS, MOMENT_MIN_SPEED),
                              STEER_BUCKET_BOUNDS)
    assert np.array_equal(bank.min_in_bin_ess, g)
    assert SpeedBinMoment(STEER_BUCKET_BOUNDS, center=MOMENT_SPEED_BIN_CENTERS[1]).min_in_bin_ess == LOW_NODE_MIN_IN_BIN_ESS
    assert SpeedBinMoment(STEER_BUCKET_BOUNDS, center=LOW_NODE_REF_SPEED).min_in_bin_ess == MOMENT_MIN_IN_BIN_ESS
    assert SpeedBinMoment(STEER_BUCKET_BOUNDS).min_in_bin_ess == MOMENT_MIN_IN_BIN_ESS

  def _feed_until(self, bank, mom, node, target_s_in, seed):
    rng = np.random.default_rng(seed)
    v = MOMENT_SPEED_BIN_CENTERS[node]
    for _ in range(1000):   # bounded, so a routing fault fails the test instead of hanging it
      if bank.S_in[node] >= target_s_in:
        break
      for x, y in _balanced_points(n_per_bucket=5, slope=1.5, noise=0.02, seed=int(rng.integers(1 << 30))):
        bank.add(x, y, v)
        mom.add(x, y, 1.0, in_bin=True)

  def test_low_node_held_invalid_below_the_gate(self):
    """Same data at 5 mph and at 15 mph: the 15 mph node is ready on it, the 5 mph
    node only once its in-range weight reaches the low-node gate."""
    centers = MOMENT_SPEED_BIN_CENTERS
    bounds = TorqueEstimatorExt._centers_to_bounds(centers, MOMENT_MIN_SPEED)
    low = SpeedBinMomentBank(centers, bounds, STEER_BUCKET_BOUNDS)
    mid = SpeedBinMomentBank(centers, bounds, STEER_BUCKET_BOUNDS)
    mom_low = SpeedBinMoment(STEER_BUCKET_BOUNDS, center=centers[0])
    mom_mid = SpeedBinMoment(STEER_BUCKET_BOUNDS, center=centers[2])
    self._feed_until(low, mom_low, 0, 0.5 * LOW_NODE_MIN_IN_BIN_ESS, seed=81)
    self._feed_until(mid, mom_mid, 2, 0.5 * LOW_NODE_MIN_IN_BIN_ESS, seed=81)
    assert low.S[0] >= MOMENT_MIN_ESS and low.x_std()[0] >= MOMENT_MIN_XSTD
    assert not low.is_valid()[0] and not mom_low.is_valid()
    assert mid.is_valid()[2] and mom_mid.is_valid()
    self._feed_until(low, mom_low, 0, LOW_NODE_MIN_IN_BIN_ESS, seed=83)
    assert low.is_valid()[0] and mom_low.is_valid()


class TestLowNodeRestoreBound(unittest.TestCase):
  """A restored low-node latAccelFactor under 0.70 x the restored 15 mph value is
  lifted to the bound; values above it, and the other nodes, load as cached."""

  def _restore(self, mock_ext, lafs, hi=None, frics=None):
    _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
    est = _make_moment_est()
    if hi is not None:
      est.speed_bin_lat_accel_factor_bounds = [(0.0, hi)] * 17
    ltp = MagicMock()
    ltp.speedBinCenters = list(MOMENT_SPEED_BIN_CENTERS)
    ltp.speedBinLatAccelFactors = lafs
    ltp.speedBinFrictions = [0.15] * 17 if frics is None else frics
    ltp.speedBinPoints = []
    est._restore_ext_cache(cache_ltp=ltp)
    self.frics = [f['frictionCoefficient'].x for f in est.speed_bin_filtered]
    return [f['latAccelFactor'].x for f in est.speed_bin_filtered]

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_high_values_held_at_the_upper_bounds(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    got = self._restore(mock_ext, [2.5, 1.7, 1.8] + [2.0] * 14, hi=5.0, frics=[0.18, 0.1, 0.15] + [0.12] * 14)
    assert got[:3] == approx([LOW_NODE_MAX_LAF_RATIO * 1.8, 1.7, 1.8])
    assert self.frics[:3] == approx([0.15, 0.1, 0.15])
    assert self.frics[3:] == approx([0.12] * 14)

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_low_values_lifted_to_the_bound(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    lafs = [1.0, 1.5, 1.8] + [2.0] * 14
    got = self._restore(mock_ext, lafs)
    assert got[0] == approx(LOW_NODE_MIN_LAF_RATIO * 1.8)
    assert got[1] == approx(1.5)
    assert got[2:] == approx(lafs[2:])

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_lift_never_passes_the_upper_limit(self, mock_params_cls, mock_ext):
    mock_params_cls.return_value.get.return_value = None
    got = self._restore(mock_ext, [0.6, 0.6, 2.0] + [2.0] * 14, hi=1.2)
    assert got[0] == approx(1.2) and got[1] == approx(1.2)


_FULL_CACHE = []


def _full_grid_cache_bytes():
  """Cache of a 17-node estimator with every node learned (built once)."""
  if not _FULL_CACHE:
    with patch(PATCH_EXT_PARAMS) as mock_ext, patch(PATCH_PARAMS) as mock_params_cls:
      mock_params_cls.return_value.get.return_value = None
      _setup_ext_mock(mock_ext, speed_dep_on=True, moment_on=True)
      est = _make_moment_est()
      for i, c in enumerate(MOMENT_SPEED_BIN_CENTERS):
        reps = int(1.5 * LOW_NODE_MIN_IN_BIN_ESS / 80) + 1 if i < 2 else 2
        for k in range(reps):
          for x, y in _balanced_points(n_per_bucket=10, slope=1.0 + 0.02 * i, noise=0.02, seed=601 + 50 * i + k):
            est._on_torque_point(x, y, c)
      for _ in range(100):
        evt = est.get_msg(with_points=True)
      assert all(evt.lateralTorqueParameters.speedBinValid)
      _FULL_CACHE.append(evt.to_bytes())
  return _FULL_CACHE[0]


def _edit_cache(cache_bytes, edit):
  """The cache with edit(dict of the per-node lists) applied."""
  with log.Event.from_bytes(cache_bytes) as evt:
    b = evt.as_builder()
  ltp = b.lateralTorqueParameters
  d = {'c': list(ltp.speedBinCenters), 'laf': list(ltp.speedBinLatAccelFactors), 'fr': list(ltp.speedBinFrictions),
       'v': list(ltp.speedBinValid), 'rows': [[list(r) for r in rows] for rows in ltp.speedBinPoints]}
  edit(d)
  ltp.speedBinCenters, ltp.speedBinLatAccelFactors, ltp.speedBinFrictions = d['c'], d['laf'], d['fr']
  ltp.speedBinValid, ltp.speedBinPoints = d['v'], d['rows']
  return b.to_bytes()


class TestRestoreNonFinite(unittest.TestCase):
  """A cached node whose latAccelFactor or friction is not finite keeps its seed
  and does not load its row; the published values stay finite."""

  @parameterized.expand([
    (0, 'laf', float('nan')), (0, 'fr', float('inf')), (1, 'laf', -float('inf')),
    (5, 'laf', float('nan')), (5, 'fr', float('nan')), (9, 'fr', float('inf')),
    (2, 'laf', float('inf')),
  ])
  def test_node_keeps_its_seed(self, node, field, value):
    full = _full_grid_cache_bytes()
    with patch(PATCH_EXT_PARAMS) as mock_ext, patch(PATCH_PARAMS) as mock_params_cls:
      mock_params_cls.return_value.get.return_value = None
      est = _est_from_cache(mock_ext, _edit_cache(full, lambda d: d[field].__setitem__(node, value)))
      self._check(est, node)

  def _check(self, est, node):
    bank = est.moment_bank
    assert bank.S[node] == 0.0, "the row of a non-finite node must not load"
    assert (bank.S[np.arange(17) != node] > 0).all(), "the other rows load"
    for _ in range(20):
      ltp = est.get_msg().lateralTorqueParameters
    assert np.isfinite(list(ltp.speedBinLatAccelFactors)).all() and np.isfinite(list(ltp.speedBinFrictions)).all()
    valid = list(ltp.speedBinValid)
    assert not valid[node]
    # without the 15 mph node the nodes below it are not published as valid either
    assert valid == [i != node and not (node == 2 and i < 2) for i in range(17)]
    if node >= 2:
      assert est.speed_bin_filtered[node]['latAccelFactor'].x == approx(1.25)
      assert est.speed_bin_filtered[node]['frictionCoefficient'].x == approx(0.125)


class TestLowNodeSubsetCache(unittest.TestCase):

  @patch(PATCH_EXT_PARAMS)
  @patch(PATCH_PARAMS)
  def test_cache_with_a_subset_of_todays_nodes_loads(self, mock_params_cls, mock_ext):
    """By design: every cached node is one of today's nodes, so each loads into its
    node and the others start at the seed."""
    mock_params_cls.return_value.get.return_value = None
    keep = [0, 2, 5, 9, 16]
    full = _full_grid_cache_bytes()

    def subset(d):
      for k in d:
        d[k] = [d[k][i] for i in keep]
    est = _est_from_cache(mock_ext, _edit_cache(full, subset))
    with log.Event.from_bytes(full) as evt:
      cached = evt.lateralTorqueParameters
      rows = [list(cached.speedBinPoints[i][0]) for i in range(17)]
      lafs = list(cached.speedBinLatAccelFactors)
    for i in range(17):
      if i in keep:
        assert np.allclose(est.moment_bank.to_cache(i), rows[i], rtol=1e-6, atol=1e-6)
        assert est.speed_bin_filtered[i]['latAccelFactor'].x == approx(lafs[i], atol=1e-5)
      else:
        assert est.moment_bank.S[i] == 0.0
        # the seed; below 15 mph held at most at the restored 15 mph value
        seed = min(1.25, LOW_NODE_MAX_LAF_RATIO * lafs[2]) if i < 2 else 1.25
        assert est.speed_bin_filtered[i]['latAccelFactor'].x == approx(seed, atol=1e-6)
    assert list(est.moment_bank.is_valid()) == [i in keep for i in range(17)]


class TestLowSpeedPointsFeedLowNodesOnly(unittest.TestCase):
  """Points below the old 5 m/s edge feed only the 5/10 mph nodes; the 15-85 mph
  nodes keep exactly the bank state the old 15-node grid gives them (change C2)."""

  @staticmethod
  def _banks():
    old = SpeedBinMomentBank(OLD_MOMENT_CENTERS, TorqueEstimatorExt._centers_to_bounds(OLD_MOMENT_CENTERS),
                             STEER_BUCKET_BOUNDS)
    new = SpeedBinMomentBank(MOMENT_SPEED_BIN_CENTERS,
                             TorqueEstimatorExt._centers_to_bounds(MOMENT_SPEED_BIN_CENTERS, MOMENT_MIN_SPEED),
                             STEER_BUCKET_BOUNDS)
    return old, new

  def _feed(self, banks, skip_band=None, seed=91, ess_cap_hit=False):
    rng = np.random.default_rng(seed)
    v = np.concatenate([rng.uniform(1.0, MOMENT_LOW_NODE_ONLY_BELOW, 3000), rng.uniform(MOMENT_LOW_NODE_ONLY_BELOW, 40.0, 6000)])
    v = v[rng.permutation(len(v))]
    if skip_band is not None:
      v = v[(v < skip_band[0]) | (v >= skip_band[1])]
    for vv in v:
      s = float(rng.uniform(-0.5, 0.5))
      la = (1.4 if vv < 5.0 else 2.5) * s + float(rng.normal(0.0, 0.05))
      for bank in banks:
        bank.add(s, la, float(vv))

  def test_old_nodes_bit_identical_to_the_old_grid(self):
    old, new = self._banks()
    self._feed((old, new))
    # exact, not to a tolerance: the rows of the 15-85 mph nodes see the same operations
    assert np.array_equal(new.M[2:], old.M)
    assert np.array_equal(new.S[2:], old.S)
    assert np.array_equal(new.dens[2:], old.dens)
    assert np.array_equal(new.S_in[3:], old.S_in[1:])
    # the 15 mph node's own range now starts at 12.5 mph (midpoint to the 10 mph node), not at
    # 5 m/s (11.2 mph): its in-range weight misses the 11.2-12.5 mph points, nothing else
    assert new.S_in[2] < old.S_in[0]
    assert np.array_equal(new.is_valid()[2:], old.is_valid())

  def test_old_nodes_identical_including_in_range_weight_without_11_to_12_5_mph(self):
    old, new = self._banks()
    self._feed((old, new), skip_band=(MOMENT_LOW_NODE_ONLY_BELOW, new.bounds[2][0]))
    assert np.array_equal(new.M[2:], old.M) and np.array_equal(new.S[2:], old.S)
    assert np.array_equal(new.S_in[2:], old.S_in) and np.array_equal(new.dens[2:], old.dens)

  def test_old_nodes_identical_through_the_capacity_rescale(self):
    old = SpeedBinMomentBank(OLD_MOMENT_CENTERS, TorqueEstimatorExt._centers_to_bounds(OLD_MOMENT_CENTERS),
                             STEER_BUCKET_BOUNDS, ess_cap=50.0)
    new = SpeedBinMomentBank(MOMENT_SPEED_BIN_CENTERS,
                             TorqueEstimatorExt._centers_to_bounds(MOMENT_SPEED_BIN_CENTERS, MOMENT_MIN_SPEED),
                             STEER_BUCKET_BOUNDS, ess_cap=50.0)
    self._feed((old, new), seed=93)
    assert (old.S >= 49.0).all(), "the cap must be reached for this test to bite"
    assert np.array_equal(new.M[2:], old.M) and np.array_equal(new.dens[2:], old.dens)

  def test_low_nodes_take_points_below_and_above_5ms(self):
    _, new = self._banks()
    assert list(new.low_node) == [True, True] + [False] * 15
    new.add(0.1, 0.2, 4.0)
    assert new.S[0] > 0.0 and new.S[1] > 0.0
    assert (new.S[2:] == 0.0).all() and not new.dens[2:].any()
    s0, s1 = new.S[0], new.S[1]
    new.add(0.1, 0.2, 6.0)    # above the old edge: every node in kernel reach, the low ones included
    assert new.S[0] > s0 and new.S[1] > s1 and new.S[2] > 0.0
    assert is_low_node(MOMENT_SPEED_BIN_CENTERS[1]) and not is_low_node(LOW_NODE_REF_SPEED)
