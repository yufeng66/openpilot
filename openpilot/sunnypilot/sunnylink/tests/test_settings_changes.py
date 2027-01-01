"""
Copyright (c) 2021-, Haibin Wen, sunnypilot, and a number of other contributors.

This file is part of sunnypilot and is licensed under the MIT License.
See the LICENSE.md file in the root directory for more details.

Per-bug regression tests for the Raylib-vs-schema parity audit. Each test
isolates one of the gating bugs that the design-overhaul branch fixes so a
future regression is loud and obvious. These tests are intentionally narrow
and additive — they do not replace the broader test_settings_schema.py.
"""
from __future__ import annotations

import importlib
import json
import os
from typing import Any

from openpilot.common.parameterized import parameterized

from openpilot.sunnypilot.selfdrive.controls.lib.speed_dep_helpers import FRICTION_REDUCTION_MAX_STEPS
from openpilot.sunnypilot.sunnylink.tools.generate_settings_schema import (
  DEFINITION_PATH,
  TORQUE_VERSIONS_PATH,
  _build_torque_options,
  _load_torque_versions,
  generate_schema,
)
from openpilot.common.test import OpenpilotTestCase


SCHEMA_VALIDATOR_PATH = os.path.join(os.path.dirname(DEFINITION_PATH), "settings_ui.schema.json")


def _walk_items(schema: dict[str, Any]):
  """Yield every item dict from the schema."""
  def _yield(item: dict[str, Any]):
    yield item
    for sub in item.get("sub_items", []):
      yield from _yield(sub)

  for panel in schema.get("panels", []):
    for section in panel.get("sections", []):
      for item in section.get("items", []):
        yield from _yield(item)
      for sp in section.get("sub_panels", []):
        for item in sp.get("items", []):
          yield from _yield(item)
    for item in panel.get("items", []):
      yield from _yield(item)
    for sp in panel.get("sub_panels", []):
      for item in sp.get("items", []):
        yield from _yield(item)
  for brand in schema.get("vehicle_settings", {}).values():
    items = brand.get("items", []) if isinstance(brand, dict) else brand
    for item in items:
      yield from _yield(item)


def _find_item(schema: dict[str, Any], key: str) -> dict[str, Any] | None:
  for item in _walk_items(schema):
    if item.get("key") == key:
      return item
  return None


def _find_section(schema: dict[str, Any], panel_id: str, section_id: str) -> dict[str, Any] | None:
  for panel in schema.get("panels", []):
    if panel.get("id") != panel_id:
      continue
    for section in panel.get("sections", []):
      if section.get("id") == section_id:
        return section
  return None


def _flatten_rule_types(rules: list[dict[str, Any]] | None) -> set[str]:
  out: set[str] = set()

  def _walk(rule: dict[str, Any]) -> None:
    out.add(rule.get("type", ""))
    if rule.get("type") == "not" and "condition" in rule:
      _walk(rule["condition"])
    elif rule.get("type") in ("any", "all"):
      for c in rule.get("conditions", []):
        _walk(c)

  for rule in rules or []:
    _walk(rule)
  return out


def _references_capability_field(rules: list[dict[str, Any]] | None, field: str) -> bool:
  found = False

  def _walk(rule: dict[str, Any]) -> None:
    nonlocal found
    if rule.get("type") == "capability" and rule.get("field") == field:
      found = True
    elif rule.get("type") == "not" and "condition" in rule:
      _walk(rule["condition"])
    elif rule.get("type") in ("any", "all"):
      for c in rule.get("conditions", []):
        _walk(c)

  for rule in rules or []:
    _walk(rule)
  return found


def schema():
  return generate_schema()


class TestMadsBrandGates(OpenpilotTestCase):
  def test_mads_main_cruise_has_brand_gate(self, schema):
    """MadsMainCruiseAllowed must gate on brand and tesla_has_vehicle_bus."""
    item = _find_item(schema, "MadsMainCruiseAllowed")
    assert item is not None
    assert _references_capability_field(item.get("enablement"), "brand")
    assert _references_capability_field(item.get("enablement"), "tesla_has_vehicle_bus")

  def test_mads_unified_engagement_has_brand_gate(self, schema):
    """MadsUnifiedEngagementMode must mirror MadsMainCruiseAllowed brand-gate."""
    item = _find_item(schema, "MadsUnifiedEngagementMode")
    assert item is not None
    assert _references_capability_field(item.get("enablement"), "brand")
    assert _references_capability_field(item.get("enablement"), "tesla_has_vehicle_bus")


class TestTestManeuversSection(OpenpilotTestCase):
  def test_lateral_maneuver_mode_in_test_maneuvers(self, schema):
    section = _find_section(schema, "developer", "test_maneuvers")
    assert section is not None, "developer.test_maneuvers section missing"
    keys = {item["key"] for item in section.get("items", [])}
    assert "LateralManeuverMode" in keys
    assert "LongitudinalManeuverMode" in keys

  def test_test_maneuvers_section_requires_attestation(self, schema):
    section = _find_section(schema, "developer", "test_maneuvers")
    assert section is not None
    assert section.get("attestation_required") is True

  def test_test_maneuvers_section_visibility_gate(self, schema):
    section = _find_section(schema, "developer", "test_maneuvers")
    assert section is not None
    visibility = section.get("visibility")
    assert visibility, "test_maneuvers must have visibility gate"
    vis_refs = json.dumps(visibility)
    assert "is_development" in vis_refs
    assert "is_sp_release" in vis_refs
    enablement = section.get("enablement") or []
    enable_refs = json.dumps(enablement)
    assert "ShowAdvancedControls" in enable_refs, \
      "test_maneuvers must gate ShowAdvancedControls via enablement"


class TestValidator(OpenpilotTestCase):
  def test_validator_accepts_real_json(self):
    """settings_ui.json validates against settings_ui.schema.json."""
    try:
      jsonschema = importlib.import_module("jsonschema")
    except ImportError:
      self.skipTest("jsonschema not installed")
    with open(DEFINITION_PATH) as f:
      data = json.load(f)
    with open(SCHEMA_VALIDATOR_PATH) as f:
      validator = json.load(f)
    jsonschema.validate(instance=data, schema=validator)


class TestTorqueOptionGeneration(OpenpilotTestCase):
  def test_torque_versions_match_generated_options(self, schema):
    versions = _load_torque_versions()
    assert versions, "latcontrol_torque_versions.json must have at least one version"
    expected = _build_torque_options(versions)
    item = _find_item(schema, "TorqueControlTune")
    assert item is not None, "TorqueControlTune item must be present"
    assert item.get("options") == expected

  def test_torque_versions_path_resolves(self):
    assert os.path.exists(TORQUE_VERSIONS_PATH), (
      f"latcontrol_torque_versions.json not found at {TORQUE_VERSIONS_PATH}"
    )


class TestReleaseBranchGates(OpenpilotTestCase):
  @parameterized.expand([
    "EnableGithubRunner",
    "QuickBootToggle",
  ], names=["key"])
  def test_sp_dev_items_gate_on_is_sp_release(self, schema, key):
    """sunnypilot dev items must hide on sunnypilot release branches (is_sp_release gate)."""
    item = _find_item(schema, key)
    assert item is not None, f"{key} not found in schema"
    rules = (item.get("visibility") or []) + (item.get("enablement") or [])
    assert _references_capability_field(rules, "is_sp_release"), f"{key} missing is_sp_release gate"


class TestSpuriousOffroadGatesDropped(OpenpilotTestCase):
  def test_disengage_on_accelerator_has_no_offroad_only(self, schema):
    item = _find_item(schema, "DisengageOnAccelerator")
    assert item is not None
    assert "offroad_only" not in _flatten_rule_types(item.get("enablement"))


class TestSpeedDepTorqueItems(OpenpilotTestCase):
  """The fork's speed-dependent torque items must stay in the schema with the
  same parent gating that ui_state._enforce_constraints() applies on-device."""

  def _param_gates(self, rules):
    gates = set()

    def _walk(rule):
      if rule.get("type") == "param":
        gates.add(rule.get("key"))
      elif rule.get("type") == "not":
        _walk(rule.get("condition", {}))
      elif rule.get("type") in ("any", "all"):
        for c in rule.get("conditions", []):
          _walk(c)

    for rule in rules or []:
      _walk(rule)
    return gates

  def test_speed_dep_toggle_gates_on_self_tune(self, schema):
    item = _find_item(schema, "SpeedDependentTorqueToggle")
    assert item is not None, "SpeedDependentTorqueToggle not found"
    assert "offroad_only" in _flatten_rule_types(item.get("enablement"))
    assert "LiveTorqueParamsToggle" in self._param_gates(item.get("enablement"))

  def test_moment_toggle_gates_on_speed_dep(self, schema):
    item = _find_item(schema, "SpeedDependentTorqueMomentToggle")
    assert item is not None, "SpeedDependentTorqueMomentToggle not found"
    assert "offroad_only" in _flatten_rule_types(item.get("enablement"))
    assert "SpeedDependentTorqueToggle" in self._param_gates(item.get("enablement"))

  def test_friction_reduction_stays_onroad_adjustable(self, schema):
    """Friction Reduction is meant to be felt out while driving — no offroad gate."""
    item = _find_item(schema, "FrictionReduction")
    assert item is not None, "FrictionReduction not found"
    assert "offroad_only" not in _flatten_rule_types(item.get("enablement"))
    assert "SpeedDependentTorqueToggle" in self._param_gates(item.get("enablement"))
    assert [o["value"] for o in item.get("options", [])] == list(range(FRICTION_REDUCTION_MAX_STEPS + 1))
    assert [o["label"] for o in item["options"]][1::5] == ["-0.005", "-0.030", "-0.055", "-0.080"]


class TestForkFeatureItems(OpenpilotTestCase):
  """The other settings of the on-device Fork Features panel, with the gates of that panel."""

  @parameterized.expand([
    ("cruise", "fork_features_cruise", ["HyundaiStockLikeAcc", "HyundaiStockAccCopyGo", "HyundaiStockAccCurveSlowdown", "ChillMode", "RadarTracks",
                                        "StockCruiseButtonTiming", "StockCruiseButtons", "HyundaiSendFcaIdle", "HyundaiSendCameraMotion"]),
    ("visuals", "fork_features_visuals", ["DrawRadarTracks", "RoundGauges"]),
  ], names=["panel_id", "section_id", "keys"])
  def test_items_in_section(self, schema, panel_id, section_id, keys):
    section = _find_section(schema, panel_id, section_id)
    assert section is not None, f"{panel_id}.{section_id} section missing"
    assert section.get("title") == "Fork Features"
    assert [item["key"] for item in section.get("items", [])] == keys

  def test_cruise_controller_modes(self, schema):
    """The param has no mode 2: the values must be 0, 1 and 3, as in the device panels."""
    item = _find_item(schema, "HyundaiStockLikeAcc")
    assert item is not None, "HyundaiStockLikeAcc not found"
    assert [(o["value"], o["label"]) for o in item["options"]] == [(0, "sunnypilot"), (1, "Stock Copy"), (3, "Stock+Model")]

  def test_cruise_controller_gates(self, schema):
    """It selects how the car is driven: offroad only, with openpilot longitudinal and the full radar, on a blended Hyundai."""
    item = _find_item(schema, "HyundaiStockLikeAcc")
    assert item is not None, "HyundaiStockLikeAcc not found"
    assert item["enablement"] == [
      {"type": "offroad_only"},
      {"type": "capability", "field": "has_longitudinal_control", "equals": True},
      {"type": "param", "key": "RadarTracks", "equals": 2},
    ]
    assert item["visibility"] == [
      {"type": "capability", "field": "brand", "equals": "hyundai"},
      {"type": "capability", "field": "hyundai_alpha_long_available", "equals": True},
      {"type": "capability", "field": "hyundai_can_canfd_blended", "equals": True},
    ]

  @parameterized.expand(["HyundaiStockAccCopyGo", "HyundaiStockAccCurveSlowdown"], names=["key"])
  def test_stock_model_switch_gates(self, schema, key):
    """The switches of Stock+Model: shown and locked as the selector, and locked unless the selector reads Stock+Model."""
    item, selector = _find_item(schema, key), _find_item(schema, "HyundaiStockLikeAcc")
    assert item is not None and selector is not None, f"{key} or HyundaiStockLikeAcc not found"
    assert item["widget"] == "toggle"
    assert item["enablement"] == selector["enablement"] + [{"type": "param", "key": "HyundaiStockLikeAcc", "equals": 3}]
    assert item["visibility"] == selector["visibility"]

  def test_chill_mode_gates(self, schema):
    """Read at the drive start, with openpilot longitudinal; locked while the selector reads Stock Copy or Stock+Model."""
    item = _find_item(schema, "ChillMode")
    assert item is not None, "ChillMode not found"
    assert item["enablement"] == [
      {"type": "offroad_only"},
      {"type": "capability", "field": "has_longitudinal_control", "equals": True},
      {"type": "not", "condition": {"type": "any", "conditions": [{"type": "param", "key": "HyundaiStockLikeAcc", "equals": 1},
                                                                 {"type": "param", "key": "HyundaiStockLikeAcc", "equals": 3}]}},
    ]
    assert "visibility" not in item

  def test_other_gates(self, schema):
    """StockCruiseButtons and the two break alarm switches are read at the drive start; the round gauges exist only on the big screen."""
    for key in ("StockCruiseButtons", "HyundaiSendFcaIdle", "HyundaiSendCameraMotion"):
      item = _find_item(schema, key)
      assert item is not None, f"{key} not found"
      assert "offroad_only" in _flatten_rule_types(item.get("enablement")), key
    gauges = _find_item(schema, "RoundGauges")
    assert gauges is not None
    assert _references_capability_field(gauges.get("visibility"), "device_type")


class TestNotEngagedReplacement(OpenpilotTestCase):
  @parameterized.expand([
    "AlphaLongitudinalEnabled",
    "ToyotaEnforceStockLongitudinal",
    "ToyotaStopAndGoHack",
    "ToyotaEnhancedBsm",
    "ToyotaTSS2Smooth",
  ], names=["key"])
  def test_offroad_only_replaced_with_not_engaged(self, schema, key):
    """These items should use not_engaged, not offroad_only."""
    item = _find_item(schema, key)
    assert item is not None, f"{key} not found"
    rule_types = _flatten_rule_types(item.get("enablement"))
    assert "offroad_only" not in rule_types, f"{key} still uses offroad_only"
    assert "not_engaged" in rule_types, f"{key} missing not_engaged"
