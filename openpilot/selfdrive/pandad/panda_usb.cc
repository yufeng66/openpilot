#include "selfdrive/pandad/panda_comms.h"

#include <unistd.h>

#include <libusb-1.0/libusb.h>

#include <algorithm>
#include <stdexcept>

#include "common/swaglog.h"
#include "common/timing.h"

namespace {

const unsigned int USB_CONTROL_TIMEOUT = 500;  // ms
// the panda always answers a read, with an empty packet if it has nothing. this only needs to be
// longer than it takes to read a full RX queue
const unsigned int USB_BULK_READ_TIMEOUT = 100;  // ms
const unsigned int USB_BULK_WRITE_TIMEOUT = 100;  // ms, for the whole write
const unsigned int USB_BULK_WRITE_TRY_TIMEOUT = 5;  // ms, short since the other thread waits for the lock
const double USB_MAX_FAILURE_TIME = 1000;  // ms

// only the running app, not the bootstub
bool is_panda(libusb_device *device, libusb_device_descriptor &desc) {
  return libusb_get_device_descriptor(device, &desc) == 0 &&
         (desc.idVendor == 0x3801 || desc.idVendor == 0xbbaa) && desc.idProduct == 0xddcc;
}

std::string get_serial(libusb_device_handle *handle, uint8_t index) {
  unsigned char serial[26] = {0};
  int len = libusb_get_string_descriptor_ascii(handle, index, serial, sizeof(serial));
  return len > 0 ? std::string((char *)serial, len) : "";
}

}  // namespace

PandaUsbHandle::PandaUsbHandle(std::string serial) {
  int err = libusb_init(&ctx);
  if (err != 0) {
    ctx = nullptr;
    throw std::runtime_error("Error connecting to panda: libusb initialization failed");
  }

  // connect by serial
  libusb_device **dev_list = nullptr;
  ssize_t num_devices = libusb_get_device_list(ctx, &dev_list);
  for (ssize_t i = 0; i < num_devices && dev_handle == nullptr; i++) {
    libusb_device_descriptor desc = {};
    libusb_device_handle *handle = nullptr;
    if (!is_panda(dev_list[i], desc) || libusb_open(dev_list[i], &handle) != 0) continue;

    std::string this_serial = get_serial(handle, desc.iSerialNumber);
    if (!this_serial.empty() && (serial.empty() || serial == this_serial)) {
      dev_handle = handle;
      hw_serial = this_serial;
    } else {
      libusb_close(handle);
    }
  }
  if (num_devices >= 0) libusb_free_device_list(dev_list, 1);

  if (dev_handle != nullptr) {
    if (libusb_kernel_driver_active(dev_handle, 0) == 1) {
      libusb_detach_kernel_driver(dev_handle, 0);
    }
    err = libusb_set_configuration(dev_handle, 1);
    if (err == 0) err = libusb_claim_interface(dev_handle, 0);
    claimed = (err == 0);
  }

  if (!claimed) {
    cleanup();
    throw std::runtime_error("Error connecting to panda");
  }
}

PandaUsbHandle::~PandaUsbHandle() {
  std::lock_guard lk(hw_lock);
  cleanup();
}

void PandaUsbHandle::cleanup() {
  connected = false;
  if (dev_handle != nullptr) {
    if (claimed) libusb_release_interface(dev_handle, 0);
    libusb_close(dev_handle);
    dev_handle = nullptr;
    claimed = false;
  }
  if (ctx != nullptr) {
    libusb_exit(ctx);
    ctx = nullptr;
  }
}

std::vector<std::string> PandaUsbHandle::list() {
  std::vector<std::string> serials;
  libusb_context *context = nullptr;
  if (libusb_init(&context) != 0) {
    LOGE("libusb initialization error");
    return serials;
  }

  libusb_device **dev_list = nullptr;
  ssize_t num_devices = libusb_get_device_list(context, &dev_list);
  for (ssize_t i = 0; i < num_devices; i++) {
    libusb_device_descriptor desc = {};
    libusb_device_handle *handle = nullptr;
    if (!is_panda(dev_list[i], desc) || libusb_open(dev_list[i], &handle) != 0) continue;

    std::string serial = get_serial(handle, desc.iSerialNumber);
    if (!serial.empty()) serials.push_back(serial);
    libusb_close(handle);
  }
  if (num_devices >= 0) libusb_free_device_list(dev_list, 1);
  libusb_exit(context);
  return serials;
}

// Gives up on the panda when the device is gone, or when transfers keep failing. pandad then exits,
// and pandad.py resets the panda and starts over.
void PandaUsbHandle::handle_usb_issue(double &failing_since, int err, const char func[]) {
  const double now = millis_since_boot();
  if (failing_since == 0) {
    failing_since = now;
    LOGE("usb error %d \"%s\" in %s", err, libusb_error_name(err), func);
  }

  if (connected && (err == LIBUSB_ERROR_NO_DEVICE || (now - failing_since) >= USB_MAX_FAILURE_TIME)) {
    LOGE("lost connection to panda, usb error %d \"%s\" in %s", err, libusb_error_name(err), func);
    connected = false;
  }
}

// Control transfers set the safety mode and the heartbeat, so they are repeated until they work
int PandaUsbHandle::control_transfer(uint8_t request_type, uint8_t request, uint16_t param1, uint16_t param2,
                                     unsigned char *data, uint16_t length, unsigned int timeout) {
  while (true) {
    {
      std::lock_guard lk(hw_lock);
      if (!connected) return LIBUSB_ERROR_NO_DEVICE;

      int ret = libusb_control_transfer(dev_handle, request_type, request, param1, param2, data, length,
                                        (timeout == 0) ? USB_CONTROL_TIMEOUT : timeout);
      if (ret >= 0) {
        control_failing_since = 0;
        return ret;
      }
      handle_usb_issue(control_failing_since, ret, __func__);
    }
    usleep(1000);  // let the other thread have the lock
  }
}

int PandaUsbHandle::control_write(uint8_t request, uint16_t param1, uint16_t param2, unsigned int timeout) {
  const uint8_t request_type = LIBUSB_ENDPOINT_OUT | LIBUSB_REQUEST_TYPE_VENDOR | LIBUSB_RECIPIENT_DEVICE;
  return control_transfer(request_type, request, param1, param2, nullptr, 0, timeout);
}

int PandaUsbHandle::control_read(uint8_t request, uint16_t param1, uint16_t param2, unsigned char *data, uint16_t length, unsigned int timeout) {
  const uint8_t request_type = LIBUSB_ENDPOINT_IN | LIBUSB_REQUEST_TYPE_VENDOR | LIBUSB_RECIPIENT_DEVICE;
  return control_transfer(request_type, request, param1, param2, data, length, timeout);
}

// Returns the length, or a negative error if not all of it was sent
int PandaUsbHandle::bulk_write(unsigned char endpoint, unsigned char* data, int length, unsigned int timeout) {
  const double deadline = millis_since_boot() + ((timeout == 0) ? USB_BULK_WRITE_TIMEOUT : timeout);
  int pos = 0;
  while (true) {
    int err;
    {
      std::lock_guard lk(hw_lock);
      if (!connected) return LIBUSB_ERROR_NO_DEVICE;

      int transferred = 0;
      err = libusb_bulk_transfer(dev_handle, endpoint, data + pos, length - pos, &transferred, USB_BULK_WRITE_TRY_TIMEOUT);
      pos += std::clamp(transferred, 0, length - pos);

      // the panda doesn't take data while its CAN TX queues are full, that's not a comms failure.
      // go on with the rest, since the panda already has the start
      if (err == 0 || err == LIBUSB_ERROR_TIMEOUT) {
        bulk_write_failing_since = 0;
        if (pos >= length) return length;
      } else {
        handle_usb_issue(bulk_write_failing_since, err, __func__);
      }
    }

    if (millis_since_boot() > deadline) {
      LOGW("usb write failed, %d of %d bytes sent", pos, length);
      return (err == 0) ? LIBUSB_ERROR_IO : err;
    }
    usleep(500);  // let the other thread have the lock
  }
}

int PandaUsbHandle::bulk_read(unsigned char endpoint, unsigned char* data, int length, unsigned int timeout) {
  std::lock_guard lk(hw_lock);
  if (!connected) return LIBUSB_ERROR_NO_DEVICE;

  int transferred = 0;
  int err = libusb_bulk_transfer(dev_handle, endpoint, data, length, &transferred, (timeout == 0) ? USB_BULK_READ_TIMEOUT : timeout);
  if (err == 0 || err == LIBUSB_ERROR_TIMEOUT) {
    // a timeout can still have data
    bulk_read_failing_since = 0;
    return transferred;
  }
  handle_usb_issue(bulk_read_failing_since, err, __func__);
  return err;
}
