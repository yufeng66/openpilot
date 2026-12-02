"""Accord on the angle-loop EPS firmware: the extra steering look-ahead by speed (lat_delay.py)."""
import math
from types import SimpleNamespace

import pytest

from opendbc.car import gen_empty_fingerprint, structs
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.lat_delay import get_lat_delay_extra, lat_delay_extra, lat_delay_with_extra
from opendbc.car.honda.values import CAR, CarControllerParams, HondaFlags

P = CarControllerParams
REF, BP, V = P.ANGLE_LOOP_LAT_DELAY_EXTRA_REF, P.ANGLE_LOOP_LAT_DELAY_EXTRA_BP, P.ANGLE_LOOP_LAT_DELAY_EXTRA_V
FLAG = int(HondaFlags.EPS_ANGLE_LOOP_FW)
TABLE = get_lat_delay_extra(SimpleNamespace(brand="honda", flags=FLAG))
DELAYS = (0.0, 0.1, 0.2, 0.3, 0.349, 0.35, 0.351, 0.386, 0.4, 0.5, 0.6)
SPEEDS = [k * 0.25 for k in range(101)]  # 0-25 m/s


def cp(brand, flags):
  return SimpleNamespace(brand=brand, flags=flags)


def test_table_shape():
  assert TABLE == (REF, BP, V)
  assert REF == 0.35
  assert BP == [5.0, 9.0, 12.5, 14.5, 16.5, 18.5, 20.5]
  assert V == [0.0, 0.20, 0.20, 0.15, 0.10, 0.05, 0.0]
  assert len(BP) == len(V)
  assert all(b1 > b0 for b0, b1 in zip(BP, BP[1:], strict=False))
  assert V[0] == 0.0 and V[-1] == 0.0
  assert all(0.0 <= v <= 0.25 for v in V)


# ---------------- the gate ----------------

@pytest.mark.parametrize("brand, flags, active", [
  ("honda", FLAG, True),
  ("honda", FLAG | int(HondaFlags.BOSCH), True),
  ("honda", 0, False),
  ("honda", int(HondaFlags.BOSCH), False),
  ("honda", FLAG - 1, False),  # every lower bit set, not this one
  ("honda", FLAG << 1, False),
  ("toyota", FLAG, False),     # the same bit means something else in another brand
  ("hyundai", FLAG, False),
  ("tesla", FLAG, False),
  ("mock", FLAG, False),
  ("", FLAG, False),
])
def test_gate(brand, flags, active):
  assert get_lat_delay_extra(cp(brand, flags)) == (TABLE if active else None)


def _params(candidate, eps_fw):
  # as test_accord_angle_loop.params: the real interface fingerprints the EPS firmware and sets the flag
  fingerprint = gen_empty_fingerprint()
  fingerprint[1][0x1A3] = 8
  fw = [structs.CarParams.CarFw(ecu="eps", address=0x18DA30F1, subAddress=0, fwVersion=v, brand="honda") for v in eps_fw]
  return CarInterface.get_params(candidate, fingerprint, fw, False, False, 0, False)


@pytest.mark.parametrize("candidate, eps_fw, active", [
  (CAR.HONDA_ACCORD, [b"39990-TVA,A16C\x00\x00"], True),   # 6x angle-loop firmware
  (CAR.HONDA_ACCORD, [b"39990-TVA,A34D\x00\x00"], True),
  (CAR.HONDA_ACCORD, [b"39990-TVA-A160\x00\x00"], False),  # stock EPS firmware
  (CAR.HONDA_ACCORD, [b"39990-TVA,A160\x00\x00"], False),  # 2x torque-map firmware
  (CAR.HONDA_ACCORD, [], False),
  (CAR.HONDA_CIVIC_BOSCH, [], False),                       # other Hondas
  (CAR.HONDA_CRV_5G, [], False),
])
def test_gate_with_real_car_params(candidate, eps_fw, active):
  CP = _params(candidate, eps_fw)
  assert CP.brand == "honda"
  assert bool(CP.flags & FLAG) == active
  assert get_lat_delay_extra(CP) == (TABLE if active else None)


# ---------------- the table lookup ----------------

def test_no_table_is_zero():
  for v in (-1.0, 0.0, 5.0, 12.5, 30.0, math.nan, math.inf):
    assert lat_delay_extra(v, None) == 0.0


@pytest.mark.parametrize("i", range(len(BP)))
def test_nodes(i):
  assert lat_delay_extra(BP[i], TABLE) == V[i]


@pytest.mark.parametrize("v_ego, expected", [
  (7.0, 0.10),     # halfway 5 -> 9
  (10.0, 0.20),    # flat 9 -> 12.5
  (13.5, 0.175),
  (15.0, 0.1375),
  (17.5, 0.075),
  (19.5, 0.025),
  (20.0, 0.0125),
])
def test_between_nodes(v_ego, expected):
  assert lat_delay_extra(v_ego, TABLE) == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("v_ego", [0.0, 1.0, 4.999, 20.5, 20.501, 25.0, 40.0, 1e9])
def test_zero_outside(v_ego):
  assert lat_delay_extra(v_ego, TABLE) == 0.0


@pytest.mark.parametrize("v_ego", [-0.1, -20.0, -math.inf, math.nan, math.inf])
def test_bad_speed_is_speed_zero(v_ego):
  assert lat_delay_extra(v_ego, TABLE) == lat_delay_extra(0.0, TABLE) == 0.0


def test_lookup_bounds_and_continuity():
  prev = None
  for k in range(2600):
    y = lat_delay_extra(k * 0.01, TABLE)
    assert isinstance(y, float)
    assert 0.0 <= y <= max(V)
    if prev is not None:
      # slope at most 0.2 s per 4 m/s: no step when the speed crosses a node
      assert abs(y - prev) <= 0.05 * 0.01 + 1e-12
    prev = y


@pytest.mark.parametrize("values, top", [
  ([-0.1, 0.3, 0.0], 0.3),
  ([-0.1, -0.3, -0.2], 0.0),  # all negative: always 0
])
def test_lookup_bounds_with_other_tables(values, top):
  table = (REF, [0.0, 10.0, 20.0], values)
  for k in range(300):
    assert 0.0 <= lat_delay_extra(k * 0.1, table) <= top
  assert lat_delay_extra(10.0, table) == top


# ---------------- the floor rule ----------------

@pytest.mark.parametrize("lat_delay", DELAYS)
@pytest.mark.parametrize("v_ego", [0.0, 2.0, 4.999, 5.0, 20.5, 25.0, 40.0, -1.0, math.nan])
def test_identity_where_extra_is_zero(lat_delay, v_ego):
  assert lat_delay_extra(v_ego, TABLE) == 0.0
  assert lat_delay_with_extra(lat_delay, v_ego, TABLE) is lat_delay


@pytest.mark.parametrize("lat_delay", DELAYS)
@pytest.mark.parametrize("v_ego", [0.0, 10.0, 15.0, 30.0])
def test_identity_without_table(lat_delay, v_ego):
  assert lat_delay_with_extra(lat_delay, v_ego, None) is lat_delay


@pytest.mark.parametrize("v_ego", SPEEDS)
def test_rule(v_ego):
  extra = lat_delay_extra(v_ego, TABLE)
  for ld in DELAYS:
    out = lat_delay_with_extra(ld, v_ego, TABLE)
    if extra == 0.0:
      assert out is ld
    elif ld >= REF:
      assert out == max(ld, REF + extra)
    else:
      assert out == ld + extra
    assert ld <= out <= ld + extra + 1e-15


@pytest.mark.parametrize("v_ego", SPEEDS)
def test_monotone_and_continuous_in_the_delay(v_ego):
  extra = lat_delay_extra(v_ego, TABLE)
  lds = [k * 0.001 for k in range(801)]  # 0-0.8 s, across REF
  outs = [lat_delay_with_extra(ld, v_ego, TABLE) for ld in lds]
  for a, b in zip(outs, outs[1:], strict=False):
    assert b >= a                       # never decreasing in the learned delay
    assert b - a <= 0.001 + 1e-12       # no step, also at ld = REF
  assert abs(lat_delay_with_extra(REF - 1e-9, v_ego, TABLE) - lat_delay_with_extra(REF, v_ego, TABLE)) <= 1e-8
  assert lat_delay_with_extra(REF, v_ego, TABLE) == REF + extra


@pytest.mark.parametrize("ld", DELAYS)
def test_continuous_across_the_table_ends(ld):
  for end in (BP[0], BP[-1]):
    for dv in (1e-6, -1e-6):
      assert abs(lat_delay_with_extra(ld, end + dv, TABLE) - ld) <= 1e-6
    assert lat_delay_with_extra(ld, end, TABLE) is ld


@pytest.mark.parametrize("v_ego, expected", [
  (9.0, 0.55), (10.0, 0.55), (12.5, 0.55),
  (14.5, 0.50),
  (16.5, 0.45),
  (18.5, 0.40),
  (20.5, 0.386), (25.0, 0.386), (35.0, 0.386),
  (4.999, 0.386), (2.0, 0.386), (0.0, 0.386),
])
def test_worked_examples_at_todays_learned_delay(v_ego, expected):
  assert lat_delay_with_extra(0.386, v_ego, TABLE) == pytest.approx(expected, abs=1e-12)


def test_learned_delay_wins_when_larger():
  # 0.386 at 19 m/s: extra 0.0375, floor 0.3875 -> the floor; 0.40 at 19 m/s -> the learned delay
  assert lat_delay_with_extra(0.386, 19.0, TABLE) == pytest.approx(0.3875, abs=1e-12)
  assert lat_delay_with_extra(0.40, 19.0, TABLE) == 0.40
  assert lat_delay_with_extra(0.60, 10.0, TABLE) == 0.60


@pytest.mark.parametrize("ld", [math.nan, math.inf, -math.inf])
def test_non_finite_delay_comes_back_unchanged(ld):
  assert lat_delay_with_extra(ld, 10.0, TABLE) is ld


def test_negative_delay_is_plain_addition():
  assert lat_delay_with_extra(-0.1, 10.0, TABLE) == pytest.approx(0.1, abs=1e-12)


def test_imports_without_numpy():
  import ast
  import opendbc.car.honda.lat_delay as mod
  tree = ast.parse(open(mod.__file__).read())
  names = {a.name.split('.')[0] for n in ast.walk(tree) if isinstance(n, (ast.Import, ast.ImportFrom)) for a in n.names}
  mods = {n.module.split('.')[0] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
  assert 'numpy' not in names | mods
