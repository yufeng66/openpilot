// How the USB transport of the comma three's internal panda gives up, against a fake libusb
#include <libusb-1.0/libusb.h>

#include <unistd.h>

#include <cstring>

#include "common/tests/native_test.h"
#include "common/timing.h"
#include "selfdrive/pandad/panda_comms.h"

namespace {
libusb_device *device_list[] = {reinterpret_cast<libusb_device *>(1)};
const char SERIAL[] = "serial";

int error, errors_left, calls;  // the next errors_left transfers fail with error

int transfer(unsigned int timeout) {
  calls++;
  if (errors_left == 0) return 0;
  errors_left--;
  if (error == LIBUSB_ERROR_TIMEOUT) usleep(timeout * 1000);
  return error;
}
}  // namespace

extern "C" {
int libusb_init(libusb_context **ctx) { *ctx = reinterpret_cast<libusb_context *>(1); return 0; }
void libusb_exit(libusb_context *) {}
int libusb_set_option(libusb_context *, enum libusb_option, ...) { return 0; }
ssize_t libusb_get_device_list(libusb_context *, libusb_device ***list) { *list = device_list; return 1; }
void libusb_free_device_list(libusb_device **, int) {}
int libusb_get_device_descriptor(libusb_device *, libusb_device_descriptor *desc) {
  *desc = {};
  desc->idVendor = 0x3801;
  desc->idProduct = 0xddcc;
  return 0;
}
int libusb_open(libusb_device *, libusb_device_handle **handle) { *handle = reinterpret_cast<libusb_device_handle *>(1); return 0; }
void libusb_close(libusb_device_handle *) {}
int libusb_get_string_descriptor_ascii(libusb_device_handle *, uint8_t, unsigned char *data, int) {
  memcpy(data, SERIAL, strlen(SERIAL));
  return strlen(SERIAL);
}
int libusb_kernel_driver_active(libusb_device_handle *, int) { return 0; }
int libusb_detach_kernel_driver(libusb_device_handle *, int) { return 0; }
int libusb_set_configuration(libusb_device_handle *, int) { return 0; }
int libusb_claim_interface(libusb_device_handle *, int) { return 0; }
int libusb_release_interface(libusb_device_handle *, int) { return 0; }
const char *libusb_strerror(int) { return "fake error"; }

int libusb_control_transfer(libusb_device_handle *, uint8_t, uint8_t, uint16_t, uint16_t, unsigned char *, uint16_t length, unsigned int timeout) {
  int err = transfer(timeout);
  return (err == 0) ? length : err;
}
int libusb_bulk_transfer(libusb_device_handle *, unsigned char, unsigned char *, int length, int *transferred, unsigned int timeout) {
  int err = transfer(timeout);
  *transferred = (err == 0) ? length : 0;
  return err;
}
}

const char *const NAMES[] = {"control_write", "control_read", "bulk_write", "bulk_read"};
const int FOREVER = -1;

struct Result {
  bool connected;
  int ret;
  int calls;
  double ms;
};

static Result run(int func, int err, int count) {
  PandaUsbHandle handle(SERIAL);
  uint8_t data[64] = {};
  error = err;
  errors_left = count;
  calls = 0;

  alarm(10);  // the call has to return
  double start = millis_since_boot();
  int ret = 0;
  if (func == 0) ret = handle.control_write(0xf3, 1, 0);
  if (func == 1) ret = handle.control_read(0xd2, 0, 0, data, sizeof(data));
  if (func == 2) ret = handle.bulk_write(3, data, sizeof(data));
  if (func == 3) ret = handle.bulk_read(0x81, data, sizeof(data));
  Result r = {handle.connected, ret, calls, millis_since_boot() - start};
  alarm(0);

  std::cout << NAMES[func] << ", error " << err << (count == FOREVER ? " forever" : " x" + std::to_string(count))
            << ": connected " << r.connected << ", returned " << r.ret << ", " << r.calls << " transfers, " << r.ms << " ms" << std::endl;
  return r;
}

static void test_gives_up() {
  for (int func = 0; func < 4; func++) {
    const int length = (func == 0) ? 0 : 64;

    // gone: no retry
    Result r = run(func, LIBUSB_ERROR_NO_DEVICE, FOREVER);
    CHECK(!r.connected && r.calls == 1);

    // one failure is not a lost panda
    r = run(func, LIBUSB_ERROR_IO, 1);
    CHECK(r.connected && r.calls == 2 && r.ret == length);

    // not gone, but no transfer works anymore
    for (int err : {LIBUSB_ERROR_IO, LIBUSB_ERROR_PIPE, LIBUSB_ERROR_OVERFLOW}) {
      r = run(func, err, FOREVER);
      CHECK(!r.connected && r.ms >= 1000 && r.ms < 1300);
    }
  }
}

static void test_timeouts() {
  for (int func : {0, 1}) {
    Result r = run(func, LIBUSB_ERROR_TIMEOUT, 1);
    CHECK(r.connected && r.calls == 2);

    // 1 s after the end of the first 500 ms timeout
    r = run(func, LIBUSB_ERROR_TIMEOUT, FOREVER);
    CHECK(!r.connected && r.ret < 0 && r.ms >= 1500 && r.ms < 2300);
  }

  // full CAN TX queues or nothing to read, not a failure
  for (int func : {2, 3}) {
    Result r = run(func, LIBUSB_ERROR_TIMEOUT, FOREVER);
    CHECK(r.connected && r.calls == 1 && r.ret == 0);
  }
}

int main() {
  return run_native_test([] {
    test_gives_up();
    test_timeouts();
  });
}
