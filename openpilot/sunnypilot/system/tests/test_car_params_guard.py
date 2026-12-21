"""
fork (pal23sp): stored car parameters that cannot be read (left in the params store by another fork) must not stop the start.
- car_params_guard.remove_unreadable_car_params removes them at manager start and never raises;
- the Rivian check of pandad (rivian_long_flasher._is_rivian) treats them as "not a Rivian" and never raises.
"""
import inspect
import unittest
from unittest import mock

from opendbc.car.structs import car
from openpilot.cereal import custom
from openpilot.common.params import Params
from openpilot.common.test import OpenpilotTestCase
from openpilot.sunnypilot.system.car_params_guard import _readable, remove_unreadable_car_params
from openpilot.system.manager import manager


def cp_bytes(brand: str = "hyundai") -> bytes:
  return car.CarParams.new_message(brand=brand, carFingerprint="HYUNDAI_PALISADE_2023").to_bytes()


def cp_sp_bytes() -> bytes:
  return custom.CarParamsSP.new_message(flags=5).to_bytes()


class FakeParams:
  def __init__(self, values=None, fail_get=(), fail_remove=()):
    self.values = dict(values or {})
    self.fail_get, self.fail_remove = set(fail_get), set(fail_remove)
    self.removed = []

  def get(self, key):
    if key in self.fail_get:
      raise RuntimeError("get failed")
    return self.values.get(key)

  def remove(self, key):
    if key in self.fail_remove:
      raise RuntimeError("remove failed")
    self.removed.append(key)
    self.values.pop(key, None)


class TestReadable(unittest.TestCase):
  def test_a_stored_message_is_readable(self):
    self.assertTrue(_readable(cp_bytes(), car.CarParams, "brand"))
    self.assertTrue(_readable(cp_sp_bytes(), custom.CarParamsSP, "flags"))

  def test_the_reported_error_is_a_length_that_is_not_a_multiple_of_eight(self):
    bad = cp_bytes() + b"\x00"
    with self.assertRaisesRegex(ValueError, "multiple of eight"):
      with car.CarParams.from_bytes(bad):
        pass
    self.assertFalse(_readable(bad, car.CarParams, "brand"))

  def test_other_unreadable_values(self):
    good = cp_bytes()
    for bad in (b"", b"x", good[:-8], good[:8], b"\xff" * 64, b'{"brand": "hyundai"}', "text", 5):
      self.assertFalse(_readable(bad, car.CarParams, "brand"), bad)


class TestRemoveUnreadableCarParams(unittest.TestCase):
  def test_readable_and_missing_values_stay(self):
    p = FakeParams({"CarParamsPersistent": cp_bytes(), "CarParamsSPPersistent": cp_sp_bytes()})
    self.assertEqual(remove_unreadable_car_params(p), [])
    self.assertEqual(p.removed, [])
    self.assertEqual(sorted(p.values), ["CarParamsPersistent", "CarParamsSPPersistent"])

  def test_unreadable_values_are_removed_and_the_others_stay(self):
    good = cp_bytes()
    p = FakeParams({"CarParamsPersistent": good + b"\x00", "CarParamsPrevRoute": good, "CarParamsSPPersistent": b"\x01\x02\x03"})
    with mock.patch("openpilot.sunnypilot.system.car_params_guard.cloudlog") as log:
      self.assertEqual(remove_unreadable_car_params(p), ["CarParamsPersistent", "CarParamsSPPersistent"])
    self.assertEqual(p.values, {"CarParamsPrevRoute": good})
    self.assertEqual(log.error.call_count, 2)
    self.assertIn(f"CarParamsPersistent cannot be read, removed (length {len(good) + 1}", log.error.call_args_list[0].args[0])

  def test_a_failing_import_is_logged_and_removes_nothing(self):
    p = FakeParams({"CarParamsPersistent": b"x"})
    with mock.patch.dict("sys.modules", {"opendbc.car.structs": None}), mock.patch("openpilot.sunnypilot.system.car_params_guard.cloudlog") as log:
      self.assertEqual(remove_unreadable_car_params(p), [])
    self.assertEqual(p.values, {"CarParamsPersistent": b"x"})
    self.assertIn("not run", log.error.call_args_list[0].args[0])

  def test_both_values_of_the_report_are_removed(self):
    p = FakeParams({"CarParamsPersistent": b"\x00" * 13, "CarParamsPrevRoute": b"\x00" * 13})
    self.assertEqual(remove_unreadable_car_params(p), ["CarParamsPersistent", "CarParamsPrevRoute"])
    self.assertEqual(p.values, {})

  def test_it_never_raises(self):
    bad = {"CarParamsPersistent": b"x", "CarParamsPrevRoute": b"x", "CarParamsSPPersistent": b"x"}
    p = FakeParams(bad, fail_get={"CarParamsPersistent"}, fail_remove={"CarParamsPrevRoute"})
    self.assertEqual(remove_unreadable_car_params(p), ["CarParamsSPPersistent"])  # the other keys are still checked
    self.assertEqual(remove_unreadable_car_params(None), [])
    with mock.patch("openpilot.sunnypilot.system.car_params_guard.cloudlog.error", side_effect=RuntimeError("log failed")):
      self.assertEqual(len(remove_unreadable_car_params(FakeParams(bad))), 3)  # a failing log does not stop the removal

  def test_the_manager_calls_it_before_the_migration_and_before_any_process(self):
    src = inspect.getsource(manager.manager_init)
    self.assertIn("remove_unreadable_car_params(params)", src)
    self.assertLess(src.index("remove_unreadable_car_params(params)"), src.index("run_migration(params)"))


class TestWithTheParamsStore(OpenpilotTestCase):
  def test_the_real_store(self):
    params = Params()
    good = cp_bytes()
    params.put("CarParamsPersistent", good + b"\x00", block=True)
    params.put("CarParamsPrevRoute", good, block=True)
    self.assertEqual(remove_unreadable_car_params(params), ["CarParamsPersistent"])
    self.assertIsNone(params.get("CarParamsPersistent"))
    self.assertEqual(params.get("CarParamsPrevRoute"), good)


class TestRivianCheck(unittest.TestCase):
  def is_rivian(self, values) -> bool:
    from openpilot.sunnypilot.selfdrive.pandad import rivian_long_flasher
    with mock.patch.object(rivian_long_flasher, "Params", lambda: FakeParams(values)), \
         mock.patch.object(rivian_long_flasher, "cloudlog"):
      return rivian_long_flasher._is_rivian()

  def test_unreadable_stored_values_are_not_a_rivian_and_do_not_raise(self):
    for values in ({"CarParamsPersistent": cp_bytes() + b"\x00"}, {"CarParamsPersistent": b"\x00" * 13}, {"CarParamsPersistent": "text"},
                   {"CarPlatformBundle": "rivian"}, {"CarPlatformBundle": ["rivian"]}):
      self.assertFalse(self.is_rivian(values), values)

  def test_the_check_is_unchanged_for_readable_values(self):
    self.assertFalse(self.is_rivian({}))
    self.assertFalse(self.is_rivian({"CarParamsPersistent": cp_bytes("hyundai")}))
    self.assertTrue(self.is_rivian({"CarParamsPersistent": cp_bytes("rivian")}))
    self.assertTrue(self.is_rivian({"CarPlatformBundle": {"brand": "rivian"}}))
    self.assertTrue(self.is_rivian({"CarPlatformBundle": {"brand": "rivian"}, "CarParamsPersistent": b"x"}))
    self.assertFalse(self.is_rivian({"CarPlatformBundle": {"brand": "hyundai"}, "CarParamsPersistent": b"x"}))
