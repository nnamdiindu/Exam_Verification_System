"""
Final comprehensive attempt for DigitalPersona U.are.U 2500/4500
Tries all possible data transfer methods
"""

import usb.core
import usb.util
import cv2
import numpy as np
import base64
import json
import hashlib
import time
from datetime import datetime, timezone


class DigitalPersonaFinalAttempt:
    """
    Comprehensive implementation trying all possible methods
    """

    VENDOR_ID = 0x05ba
    PRODUCT_ID = 0x000a

    IMAGE_WIDTH = 252
    IMAGE_HEIGHT = 356
    DPI = 500

    def __init__(self):
        self.scanner_type = "DigitalPersona U.are.U 2500/4500"
        self.is_connected = False
        self.device = None
        self.endpoints = {}

        self.initialize_scanner()

    def initialize_scanner(self):
        """Initialize scanner"""
        print("\n" + "=" * 70)
        print("DIGITALPERSONA - FINAL COMPREHENSIVE ATTEMPT")
        print("=" * 70 + "\n")

        self.device = usb.core.find(idVendor=self.VENDOR_ID, idProduct=self.PRODUCT_ID)

        if not self.device:
            print("❌ Scanner not found")
            return

        print("✅ Scanner found\n")

        try:
            self.device.set_configuration()
            cfg = self.device.get_active_configuration()
            intf = cfg[(0, 0)]

            # Catalog all endpoints
            print("Available endpoints:")
            for ep in intf:
                ep_addr = ep.bEndpointAddress
                ep_type = usb.util.endpoint_type(ep.bmAttributes)
                direction = "IN" if usb.util.endpoint_direction(ep_addr) == usb.util.ENDPOINT_IN else "OUT"

                type_names = {
                    usb.util.ENDPOINT_TYPE_CTRL: "CONTROL",
                    usb.util.ENDPOINT_TYPE_BULK: "BULK",
                    usb.util.ENDPOINT_TYPE_INTR: "INTERRUPT",
                    usb.util.ENDPOINT_TYPE_ISO: "ISOCHRONOUS"
                }

                ep_type_name = type_names.get(ep_type, "UNKNOWN")
                print(f"  {hex(ep_addr)}: {direction} {ep_type_name} (max packet: {ep.wMaxPacketSize})")

                self.endpoints[f"{direction}_{ep_type_name}"] = ep

            self.is_connected = True
            print("\n✅ Scanner initialized\n")

        except Exception as e:
            print(f"❌ Init error: {e}")
            self.is_connected = False

    def method_1_control_transfer_read(self):
        """Method 1: Try reading image via control transfers"""
        print("\n" + "=" * 70)
        print("METHOD 1: CONTROL TRANSFER IMAGE READ")
        print("=" * 70 + "\n")

        print("👆 Place finger on scanner NOW\n")
        input("Press Enter to attempt capture...")

        # Send capture command
        try:
            self.device.ctrl_transfer(0x40, 0x01, 0x0000, 0x0000, [], timeout=1000)
            print("✅ Capture command sent")
        except:
            pass

        time.sleep(0.5)

        # Try reading image data via control transfer
        # Some devices store image in device memory and transfer via control reads

        print("\nAttempting to read image via control transfers...")

        expected_size = self.IMAGE_WIDTH * self.IMAGE_HEIGHT
        image_data = bytearray()

        # Control transfers are limited to 64KB typically
        # Need to read in chunks

        chunk_size = 4096  # 4KB chunks
        offset = 0

        # Try different request types
        read_patterns = [
            (0xC0, 0x01),  # Vendor read, request 1
            (0xC0, 0x02),  # Vendor read, request 2
            (0xC0, 0x04),  # Vendor read, request 4
            (0xC0, 0x08),  # Vendor read, request 8
        ]

        for bmRequestType, bRequest in read_patterns:
            print(f"\nTrying bmRequestType={hex(bmRequestType)}, bRequest={hex(bRequest)}...")

            image_data = bytearray()
            offset = 0

            while offset < expected_size:
                try:
                    # Try to read chunk with offset
                    chunk = self.device.ctrl_transfer(
                        bmRequestType=bmRequestType,
                        bRequest=bRequest,
                        wValue=offset & 0xFFFF,  # Lower 16 bits of offset
                        wIndex=(offset >> 16) & 0xFFFF,  # Upper 16 bits
                        data_or_wLength=min(chunk_size, expected_size - offset),
                        timeout=2000
                    )

                    if chunk and len(chunk) > 0:
                        image_data.extend(bytes(chunk))
                        offset += len(chunk)

                        progress = (len(image_data) / expected_size) * 100
                        print(f"\r  Progress: {progress:.1f}% [{len(image_data)}/{expected_size}]", end='', flush=True)
                    else:
                        break

                except Exception as e:
                    if len(image_data) > 0:
                        print(f"\n  Stopped at {len(image_data)} bytes")
                    break

            if len(image_data) > 1000:  # Got significant data
                print(f"\n✅ Got {len(image_data)} bytes with this method!")
                return bytes(image_data)

        print("\n❌ No data via control transfers")
        return None

    def method_2_isochronous_transfer(self):
        """Method 2: Try isochronous transfer (for streaming devices)"""
        print("\n" + "=" * 70)
        print("METHOD 2: ISOCHRONOUS TRANSFER")
        print("=" * 70 + "\n")

        # Check if ISO endpoint exists
        if "IN_ISOCHRONOUS" not in self.endpoints:
            print("❌ No isochronous endpoint available")
            return None

        print("👆 Place finger on scanner NOW\n")
        input("Press Enter to attempt capture...")

        iso_ep = self.endpoints["IN_ISOCHRONOUS"]

        # Send capture trigger
        try:
            self.device.ctrl_transfer(0x40, 0x01, 0x0000, 0x0000, [], timeout=1000)
        except:
            pass

        print("\nReading from isochronous endpoint...")

        image_data = bytearray()
        expected_size = self.IMAGE_WIDTH * self.IMAGE_HEIGHT

        for attempt in range(100):
            try:
                chunk = self.device.read(
                    iso_ep.bEndpointAddress,
                    iso_ep.wMaxPacketSize,
                    timeout=1000
                )

                if chunk and len(chunk) > 0:
                    image_data.extend(bytes(chunk))
                    progress = min(100, (len(image_data) / expected_size) * 100)
                    print(f"\rProgress: {progress:.1f}% [{len(image_data)}/{expected_size}]", end='', flush=True)

                    if len(image_data) >= expected_size:
                        break

            except usb.core.USBTimeoutError:
                if len(image_data) > 0:
                    break
                continue
            except Exception as e:
                print(f"\nError: {e}")
                break

        if len(image_data) > 1000:
            print(f"\n✅ Got {len(image_data)} bytes!")
            return bytes(image_data[:expected_size])

        print(f"\n❌ Only got {len(image_data)} bytes")
        return None

    def method_3_alternate_interface(self):
        """Method 3: Try alternate interface settings"""
        print("\n" + "=" * 70)
        print("METHOD 3: ALTERNATE INTERFACE SETTINGS")
        print("=" * 70 + "\n")

        cfg = self.device.get_active_configuration()

        # List all interfaces and alternates
        print("Available interface settings:")
        for intf in cfg:
            for setting in intf:
                print(f"  Interface {intf.bInterfaceNumber}, Alternate {setting.bAlternateSetting}")
                print(f"    Endpoints: {setting.bNumEndpoints}")

        # Try each alternate setting
        print("\nTrying alternate settings...")

        for intf in cfg:
            for setting in intf:
                alt_setting = setting.bAlternateSetting

                if alt_setting == 0:
                    continue  # Skip default

                print(f"\nTrying alternate setting {alt_setting}...")

                try:
                    # Set alternate
                    usb.util.set_interface_altsetting(self.device, intf.bInterfaceNumber, alt_setting)
                    print(f"  ✅ Set to alternate {alt_setting}")

                    # Try capture
                    self.device.ctrl_transfer(0x40, 0x01, 0x0000, 0x0000, [], timeout=1000)
                    time.sleep(0.5)

                    # Try bulk read
                    if "IN_BULK" in self.endpoints:
                        ep = self.endpoints["IN_BULK"]

                        image_data = bytearray()
                        for _ in range(10):
                            try:
                                chunk = self.device.read(ep.bEndpointAddress, ep.wMaxPacketSize, timeout=1000)
                                if chunk:
                                    image_data.extend(bytes(chunk))
                                    print(f"  Got {len(chunk)} bytes...")
                            except usb.core.USBTimeoutError:
                                break

                        if len(image_data) > 1000:
                            print(f"  ✅ Got {len(image_data)} bytes with alternate setting!")
                            return bytes(image_data)

                    # Reset to default
                    usb.util.set_interface_altsetting(self.device, intf.bInterfaceNumber, 0)

                except Exception as e:
                    print(f"  ❌ Error: {e}")
                    # Try to reset
                    try:
                        usb.util.set_interface_altsetting(self.device, intf.bInterfaceNumber, 0)
                    except:
                        pass

        print("\n❌ No data with alternate settings")
        return None

    def method_4_device_reset_capture(self):
        """Method 4: Reset device and immediate capture"""
        print("\n" + "=" * 70)
        print("METHOD 4: DEVICE RESET + CAPTURE")
        print("=" * 70 + "\n")

        print("👆 Place finger on scanner NOW\n")
        input("Press Enter to attempt...")

        try:
            # Reset command (0x0C from protocol analyzer)
            self.device.ctrl_transfer(0x40, 0x0C, 0x0000, 0x0000, [], timeout=1000)
            print("✅ Reset sent")
            time.sleep(0.5)

            # Init sequence
            self.device.ctrl_transfer(0x40, 0x00, 0x0000, 0x0000, [], timeout=1000)
            print("✅ Init sent")
            time.sleep(0.1)

            # Capture
            self.device.ctrl_transfer(0x40, 0x01, 0x0001, 0x0000, [], timeout=1000)
            print("✅ Capture with parameter sent")
            time.sleep(0.5)

            # Try bulk read
            if "IN_BULK" in self.endpoints:
                ep = self.endpoints["IN_BULK"]
                image_data = bytearray()

                print("Reading bulk data...")
                for attempt in range(200):
                    try:
                        chunk = self.device.read(ep.bEndpointAddress, ep.wMaxPacketSize, timeout=500)
                        if chunk:
                            image_data.extend(bytes(chunk))
                            print(f"\rGot {len(image_data)} bytes...", end='', flush=True)
                    except usb.core.USBTimeoutError:
                        if len(image_data) > 0:
                            break
                        if attempt < 10:
                            continue
                        else:
                            break

                if len(image_data) > 1000:
                    print(f"\n✅ Got {len(image_data)} bytes!")
                    return bytes(image_data)

        except Exception as e:
            print(f"❌ Error: {e}")

        print("\n❌ No data from reset+capture")
        return None

    def run_all_methods(self):
        """Try all methods"""
        if not self.is_connected:
            print("❌ Scanner not initialized")
            return None

        methods = [
            ("Control Transfer Read", self.method_1_control_transfer_read),
            ("Isochronous Transfer", self.method_2_isochronous_transfer),
            ("Alternate Interface", self.method_3_alternate_interface),
            ("Device Reset + Capture", self.method_4_device_reset_capture),
        ]

        for method_name, method_func in methods:
            print(f"\n{'=' * 70}")
            print(f"Trying: {method_name}")
            print(f"{'=' * 70}")

            try:
                data = method_func()

                if data and len(data) > 1000:
                    print(f"\n✅✅✅ SUCCESS WITH {method_name.upper()}! ✅✅✅")
                    print(f"Captured {len(data)} bytes")

                    # Try to process as image
                    try:
                        self._try_process_image(data)
                    except Exception as e:
                        print(f"Image processing error: {e}")

                    return data

            except Exception as e:
                print(f"❌ Method failed: {e}")
                import traceback
                traceback.print_exc()

        print("\n" + "=" * 70)
        print("❌ ALL METHODS FAILED")
        print("=" * 70)
        print("\nConclusion:")
        print("Your DigitalPersona U.are.U 2500/4500 requires the official SDK.")
        print("The device uses a proprietary protocol not documented publicly.")
        print("\nOptions:")
        print("1. Purchase DigitalPersona SDK license")
        print("2. Use a different fingerprint scanner with open protocols")
        print("3. Use the official DigitalPersona software for enrollment/verification")
        return None

    def _try_process_image(self, raw_data):
        """Try to process captured data as image"""
        expected_size = self.IMAGE_WIDTH * self.IMAGE_HEIGHT

        if len(raw_data) < expected_size:
            # Pad
            raw_data += b'\x00' * (expected_size - len(raw_data))

        raw_data = raw_data[:expected_size]

        # Convert to image
        image_array = np.frombuffer(raw_data, dtype=np.uint8)
        image_array = image_array.reshape((self.IMAGE_HEIGHT, self.IMAGE_WIDTH))

        # Check if looks like fingerprint
        if np.max(image_array) < 10:
            print("⚠️  Image appears blank")
            return

        # Save
        filename = f"fingerprint_captured_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
        cv2.imwrite(filename, image_array)
        print(f"✅ Image saved: {filename}")


if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("DIGITALPERSONA - COMPREHENSIVE CAPTURE ATTEMPT")
    print("=" * 70)
    print("\nThis will try EVERY possible method to capture fingerprints.")
    print("You'll be prompted to place your finger for each method.\n")

    input("Press Enter to begin...")

    scanner = DigitalPersonaFinalAttempt()

    if scanner.is_connected:
        result = scanner.run_all_methods()

        if not result:
            print("\n" + "=" * 70)
            print("FINAL RECOMMENDATION")
            print("=" * 70)
            print("\nUnfortunately, your scanner cannot be accessed without the SDK.")
            print("\nAlternatives:")
            print("1. Use a camera-based fingerprint system (OpenCV)")
            print("2. Switch to an optical fingerprint sensor (ZKTeco, Futronic)")
            print("3. Purchase the DigitalPersona SDK")
    else:
        print("Scanner initialization failed")