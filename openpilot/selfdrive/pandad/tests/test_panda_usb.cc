// The USB transport of the comma three's internal panda, against a fake libusb
#include <libusb-1.0/libusb.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <vector>

#include "common/tests/native_test.h"
#include "common/timing.h"
#include "common/util.h"
#include "openpilot/cereal/messaging/messaging.h"
#include "selfdrive/pandad/pandad.h"

void pandad_run(Panda *panda);
extern ExitHandler do_exit;

namespace {
struct Device {
  uint16_t vid;
  uint16_t pid;
  const char *serial;
  bool accessible = true;
};
std::vector<Device> devices;
std::vector<libusb_device *> device_list;
int open_handles, contexts, claimed;

std::atomic<int> control_error, control_errors_left, bulk_error, control_calls;
std::atomic<int> gone_after;  // number of control transfers until the device is gone, -1 for never
int accept_bytes;  // how much the panda takes per write, before it NAKs
std::vector<uint8_t> written;
std::vector<int> control_requests;

void reset() {
  devices = {{0x3801, 0xddcc, "first"}, {0xbbaa, 0xddcc, "second"}, {0x3801, 0xddee, "bootstub"}, {0x1234, 0xddcc, "other"}};
  device_list.clear();
  for (size_t i = 0; i < devices.size(); i++) device_list.push_back(reinterpret_cast<libusb_device *>(i + 1));
  control_error = control_errors_left = bulk_error = control_calls = 0;
  gone_after = -1;
  accept_bytes = 1 << 20;
  written.clear();
  control_requests.clear();
}

Device &get_device(void *p) { return devices.at(reinterpret_cast<uintptr_t>(p) - 1); }
}  // namespace

extern "C" {
int libusb_init(libusb_context **ctx) { contexts++; *ctx = reinterpret_cast<libusb_context *>(1); return 0; }
void libusb_exit(libusb_context *) { contexts--; }
ssize_t libusb_get_device_list(libusb_context *, libusb_device ***list) { *list = device_list.data(); return devices.size(); }
void libusb_free_device_list(libusb_device **, int) {}
int libusb_get_device_descriptor(libusb_device *device, libusb_device_descriptor *desc) {
  *desc = {};
  desc->idVendor = get_device(device).vid;
  desc->idProduct = get_device(device).pid;
  return 0;
}
int libusb_open(libusb_device *device, libusb_device_handle **handle) {
  if (!get_device(device).accessible) return LIBUSB_ERROR_ACCESS;
  open_handles++;
  *handle = reinterpret_cast<libusb_device_handle *>(device);
  return 0;
}
void libusb_close(libusb_device_handle *) { open_handles--; }
int libusb_get_string_descriptor_ascii(libusb_device_handle *handle, uint8_t, unsigned char *data, int length) {
  const char *serial = get_device(handle).serial;
  int len = std::min<int>(length, strlen(serial));
  memcpy(data, serial, len);
  return len;
}
int libusb_kernel_driver_active(libusb_device_handle *, int) { return 0; }
int libusb_detach_kernel_driver(libusb_device_handle *, int) { return 0; }
int libusb_set_configuration(libusb_device_handle *, int) { return 0; }
int libusb_claim_interface(libusb_device_handle *, int) { claimed++; return 0; }
int libusb_release_interface(libusb_device_handle *, int) { claimed--; return 0; }
const char *libusb_error_name(int) { return "fake error"; }

int libusb_control_transfer(libusb_device_handle *, uint8_t, uint8_t request, uint16_t, uint16_t, unsigned char *data, uint16_t length, unsigned int) {
  int calls = ++control_calls;
  if (gone_after >= 0 && calls > gone_after) return LIBUSB_ERROR_NO_DEVICE;
  if (control_error != 0 && control_errors_left-- > 0) return control_error;
  if (request == 0xc0) control_requests.push_back(request);
  if (request == 0xb6) return 0;  // no logs
  if (data != nullptr) memset(data, 0, length);
  return length;
}
int libusb_bulk_transfer(libusb_device_handle *, unsigned char endpoint, unsigned char *data, int length, int *transferred, unsigned int) {
  *transferred = 0;
  if (gone_after >= 0 && control_calls > gone_after) return LIBUSB_ERROR_NO_DEVICE;
  if (bulk_error != 0) return bulk_error;
  if (endpoint & 0x80) return 0;
  *transferred = std::min(length, accept_bytes);
  written.insert(written.end(), data, data + *transferred);
  return *transferred == length ? 0 : LIBUSB_ERROR_TIMEOUT;
}
}

struct UsbPanda : public Panda {
  UsbPanda() { handle = std::make_unique<PandaUsbHandle>("second"); }
};

static void test_connect() {
  reset();
  devices[0].accessible = false;
  REQUIRE(PandaUsbHandle::list() == std::vector<std::string>{"second"});  // no bootstub, no other device
  {
    PandaUsbHandle handle("");
    CHECK(handle.hw_serial == "second");
    CHECK(handle.connected);
  }
  bool failed = false;
  try { PandaUsbHandle handle("bootstub"); } catch (const std::exception &) { failed = true; }
  CHECK(failed);
  CHECK(open_handles == 0 && contexts == 0 && claimed == 0);
}

static void test_transfers() {
  reset();
  PandaUsbHandle handle("second");
  uint8_t data[256];
  for (int i = 0; i < 256; i++) data[i] = i;

  // a control transfer that fails for a while is repeated
  control_error = LIBUSB_ERROR_IO;
  control_errors_left = 5;
  CHECK(handle.control_write(0xdc, 1, 2) == 0);
  CHECK(control_calls == 6 && handle.connected);

  // the panda takes part of the write at a time. nothing is lost or sent twice
  accept_bytes = 64;
  CHECK(handle.bulk_write(3, data, sizeof(data)) == sizeof(data));
  CHECK(written.size() == sizeof(data) && memcmp(written.data(), data, sizeof(data)) == 0);

  // CAN TX queues stay full: give up in time, but that's not a lost panda
  accept_bytes = 0;
  double start = millis_since_boot();
  CHECK(handle.bulk_write(3, data, sizeof(data)) < 0);
  CHECK(millis_since_boot() - start < 500);
  CHECK(handle.connected);
}

static void test_can_send_resync() {
  reset();
  UsbPanda panda;
  MessageBuilder msg;
  auto can = msg.initEvent().initSendcan(1);
  can[0].setAddress(0xe4);
  can[0].setDat(kj::arrayPtr((const uint8_t *)"\1\2\3\4\5", 5));
  accept_bytes = 0;
  panda.can_send(can.asReader());
  CHECK(control_requests.size() == 1 && control_requests[0] == 0xc0);
}

static void test_keeps_failing() {
  // not gone, but no transfer works anymore
  reset();
  PandaUsbHandle handle("second");
  control_error = LIBUSB_ERROR_PIPE;
  control_errors_left = 1 << 30;
  double start = millis_since_boot();
  CHECK(handle.control_write(0xf3, 1, 0) < 0);
  CHECK(!handle.connected);
  CHECK(millis_since_boot() - start < 3000);
}

static void test_disconnect_ends_pandad() {
  reset();
  UsbPanda panda;
  gone_after = 200;
  do_exit = false;
  double start = millis_since_boot();
  pandad_run(&panda);  // returns by itself
  CHECK(millis_since_boot() - start < 10000);
  CHECK(!panda.connected());
  CHECK(control_calls > 200);
}

static void test_power_reading() {
  health_t health = {};
  health.voltage_pkt = 200;
  health.current_pkt = 7;
  auto check = [&](bool use_sensor, int voltage, int current, uint32_t expected_voltage, uint32_t expected_current) {
    PowerReading power = choose_power_reading(use_sensor, voltage, current, health);
    CHECK(power.voltage == expected_voltage && power.current == expected_current);
  };
  check(false, 12600, 500, 200, 7);  // the panda's own values
  check(true, 12600, 500, 12600, 500);
  check(true, 11500, 500, 11500, 500);  // a real low voltage is reported
  check(true, 0, 0, 12000, 0);  // failed
}

int main() {
  return run_native_test([] {
    test_power_reading();
    test_connect();
    test_transfers();
    test_can_send_resync();
    test_keeps_failing();
    test_disconnect_ends_pandad();
  });
}
