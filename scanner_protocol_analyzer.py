import usb.core
import usb.util
import time


class ScannerProtocolAnalyzer:
    """Analyze and test different USB communication patterns"""

    VENDOR_ID = 0x05ba
    PRODUCT_ID = 0x000a  # Your scanner

    def __init__(self):
        self.device = None
        self.endpoint_in = None
        self.endpoint_out = None
        self.initialize()

    def initialize(self):
        """Initialize device"""
        print("\n" + "=" * 70)
        print("DIGITALPERSONA PROTOCOL ANALYZER")
        print("=" * 70 + "\n")

        self.device = usb.core.find(idVendor=self.VENDOR_ID, idProduct=self.PRODUCT_ID)

        if not self.device:
            print("❌ Scanner not found")
            return False

        print("✅ Scanner found")

        try:
            self.device.set_configuration()
            cfg = self.device.get_active_configuration()
            intf = cfg[(0, 0)]

            # Find endpoints
            for ep in intf:
                if usb.util.endpoint_direction(ep.bEndpointAddress) == usb.util.ENDPOINT_IN:
                    if usb.util.endpoint_type(ep.bmAttributes) == usb.util.ENDPOINT_TYPE_BULK:
                        self.endpoint_in = ep
                        print(f"✅ IN endpoint: {hex(ep.bEndpointAddress)}")

                elif usb.util.endpoint_direction(ep.bEndpointAddress) == usb.util.ENDPOINT_OUT:
                    if usb.util.endpoint_type(ep.bmAttributes) == usb.util.ENDPOINT_TYPE_BULK:
                        self.endpoint_out = ep
                        print(f"✅ OUT endpoint: {hex(ep.bEndpointAddress)}")

            return True

        except Exception as e:
            print(f"❌ Init error: {e}")
            return False

    def test_control_transfers(self):
        """Test various control transfer patterns"""
        print("\n" + "=" * 70)
        print("TEST 1: CONTROL TRANSFERS")
        print("=" * 70 + "\n")

        # Common control transfer patterns for fingerprint scanners
        test_patterns = [
            # (bmRequestType, bRequest, wValue, wIndex, data_or_length)

            # Vendor-specific requests (Host to Device)
            (0x40, 0x00, 0x0000, 0x0000, None),  # Simple init
            (0x40, 0x01, 0x0000, 0x0000, None),  # Start capture
            (0x40, 0x02, 0x0000, 0x0000, None),  # Get status
            (0x40, 0x0C, 0x0000, 0x0000, None),  # Reset
            (0x40, 0x12, 0x0000, 0x0000, None),  # LED control

            # Vendor-specific requests (Device to Host - read)
            (0xC0, 0x00, 0x0000, 0x0000, 64),  # Read status
            (0xC0, 0x01, 0x0000, 0x0000, 64),  # Read info
            (0xC0, 0x04, 0x0000, 0x0000, 64),  # Read config

            # Standard requests
            (0x80, 0x06, 0x0100, 0x0000, 18),  # Get device descriptor
            (0x80, 0x06, 0x0300, 0x0000, 255),  # Get string descriptor
        ]

        working_commands = []

        for i, (bmRequestType, bRequest, wValue, wIndex, data_or_length) in enumerate(test_patterns, 1):
            try:
                direction = "OUT" if bmRequestType & 0x80 == 0 else "IN"

                print(f"[{i:02d}] bmRequestType={hex(bmRequestType)} bRequest={hex(bRequest)} "
                      f"wValue={hex(wValue)} wIndex={hex(wIndex)} {direction}", end='')

                if direction == "IN":
                    result = self.device.ctrl_transfer(
                        bmRequestType, bRequest, wValue, wIndex, data_or_length, timeout=1000
                    )
                    if result and len(result) > 0:
                        print(f" ✅ Got {len(result)} bytes: {result[:20].hex()}")
                        working_commands.append((bmRequestType, bRequest, wValue, wIndex, result))
                    else:
                        print(" ⚠️  No data")
                else:
                    result = self.device.ctrl_transfer(
                        bmRequestType, bRequest, wValue, wIndex, [], timeout=1000
                    )
                    print(f" ✅ Success")
                    working_commands.append((bmRequestType, bRequest, wValue, wIndex, None))

            except usb.core.USBError as e:
                error_str = str(e).lower()
                if "pipe" in error_str:
                    print(" ❌ Pipe error (not supported)")
                elif "timeout" in error_str:
                    print(" ⏱️  Timeout")
                else:
                    print(f" ❌ {e}")
            except Exception as e:
                print(f" ❌ {e}")

        return working_commands

    def test_interrupt_endpoints(self):
        """Check for interrupt endpoints"""
        print("\n" + "=" * 70)
        print("TEST 2: INTERRUPT ENDPOINTS")
        print("=" * 70 + "\n")

        cfg = self.device.get_active_configuration()
        intf = cfg[(0, 0)]

        interrupt_eps = []
        for ep in intf:
            if usb.util.endpoint_type(ep.bmAttributes) == usb.util.ENDPOINT_TYPE_INTR:
                direction = "IN" if usb.util.endpoint_direction(ep.bEndpointAddress) == usb.util.ENDPOINT_IN else "OUT"
                print(f"Found interrupt {direction} endpoint: {hex(ep.bEndpointAddress)}")
                interrupt_eps.append(ep)

                if direction == "IN":
                    # Try to read from interrupt endpoint
                    try:
                        print("  Trying to read... ", end='')
                        data = self.device.read(ep.bEndpointAddress, ep.wMaxPacketSize, timeout=2000)
                        print(f"✅ Got {len(data)} bytes: {data.hex()}")
                    except usb.core.USBTimeoutError:
                        print("⏱️  Timeout (normal if no event)")
                    except Exception as e:
                        print(f"❌ {e}")

        if not interrupt_eps:
            print("No interrupt endpoints found")

        return interrupt_eps

    def test_device_status_polling(self):
        """Try to poll device status to trigger capture mode"""
        print("\n" + "=" * 70)
        print("TEST 3: DEVICE STATUS POLLING")
        print("=" * 70 + "\n")

        print("This test will poll the device for 10 seconds")
        print("👆 PLACE YOUR FINGER ON THE SCANNER NOW!\n")

        input("Press Enter to start polling...")

        start_time = time.time()
        attempt = 0

        while time.time() - start_time < 10:
            attempt += 1

            # Try different status read patterns
            status_patterns = [
                (0xC0, 0x00, 0x0000, 0x0000, 64),  # Status read 1
                (0xC0, 0x01, 0x0000, 0x0000, 64),  # Status read 2
                (0xC0, 0x04, 0x0000, 0x0000, 64),  # Status read 3
            ]

            for bmRequestType, bRequest, wValue, wIndex, length in status_patterns:
                try:
                    result = self.device.ctrl_transfer(
                        bmRequestType, bRequest, wValue, wIndex, length, timeout=100
                    )

                    if result and len(result) > 0:
                        # Check if data changed (finger detected)
                        print(f"\r[{attempt:03d}] Status: {result[:16].hex()}", end='', flush=True)

                        # If we see non-zero data, finger might be detected
                        if any(b != 0 for b in result[:16]):
                            print("\n\n✅ DEVICE RESPONDED! Data:", result.hex())

                            # Try to read bulk data now
                            print("\nAttempting bulk read...")
                            try:
                                bulk_data = self.device.read(
                                    self.endpoint_in.bEndpointAddress,
                                    self.endpoint_in.wMaxPacketSize,
                                    timeout=2000
                                )
                                print(f"✅ Got bulk data: {len(bulk_data)} bytes!")
                                return bulk_data
                            except Exception as e:
                                print(f"Bulk read failed: {e}")

                except usb.core.USBError:
                    pass
                except Exception as e:
                    print(f"\nError: {e}")

            time.sleep(0.1)

        print("\n\n⏱️  Polling timeout - no finger detected")
        return None

    def test_raw_bulk_read(self):
        """Try raw bulk reading without any initialization"""
        print("\n" + "=" * 70)
        print("TEST 4: RAW BULK READ")
        print("=" * 70 + "\n")

        print("👆 PLACE FINGER ON SCANNER NOW!\n")
        input("Press Enter to start reading...")

        print("\nAttempting continuous bulk read for 10 seconds...")

        start_time = time.time()
        attempt = 0
        total_bytes = 0

        while time.time() - start_time < 10:
            attempt += 1
            try:
                data = self.device.read(
                    self.endpoint_in.bEndpointAddress,
                    self.endpoint_in.wMaxPacketSize,
                    timeout=500
                )

                if data and len(data) > 0:
                    total_bytes += len(data)
                    print(f"\n✅ [{attempt}] Got {len(data)} bytes! Total: {total_bytes}")
                    print(f"   First 32 bytes: {bytes(data[:32]).hex()}")

            except usb.core.USBTimeoutError:
                print(f"\r[{attempt}] Waiting... ({total_bytes} bytes so far)", end='', flush=True)
            except Exception as e:
                print(f"\nError: {e}")
                break

        print(f"\n\nTotal bytes received: {total_bytes}")
        return total_bytes

    def run_all_tests(self):
        """Run all protocol tests"""
        if not self.device:
            print("Device not initialized")
            return

        print("\n" + "=" * 70)
        print("RUNNING ALL PROTOCOL TESTS")
        print("=" * 70)

        # Test 1: Control transfers
        working_commands = self.test_control_transfers()

        if working_commands:
            print(f"\n✅ Found {len(working_commands)} working control commands")

        # Test 2: Interrupt endpoints
        interrupt_eps = self.test_interrupt_endpoints()

        # Test 3: Status polling
        status_result = self.test_device_status_polling()

        # Test 4: Raw bulk read
        bytes_read = self.test_raw_bulk_read()

        # Summary
        print("\n" + "=" * 70)
        print("TEST SUMMARY")
        print("=" * 70)
        print(f"Working control commands: {len(working_commands)}")
        print(f"Interrupt endpoints: {len(interrupt_eps)}")
        print(f"Status polling: {'Success' if status_result else 'No response'}")
        print(f"Raw bulk read: {bytes_read} bytes")

        print("\n" + "=" * 70)
        print("RECOMMENDATIONS")
        print("=" * 70)

        if bytes_read > 0:
            print("✅ Device CAN send data via bulk transfer!")
            print("   The scanner is responding, we just need the right trigger.")
        elif status_result:
            print("✅ Device responds to status polling!")
            print("   Use control transfers to detect finger and trigger capture.")
        elif working_commands:
            print("⚠️  Device responds to control transfers.")
            print("   Try combining control commands before bulk read.")
        else:
            print("❌ Device not responding to any commands.")
            print("   May need official SDK or different driver.")

        print("=" * 70 + "\n")


if __name__ == "__main__":
    analyzer = ScannerProtocolAnalyzer()

    if analyzer.device:
        print("\nThis will run 4 tests to figure out how to capture fingerprints.")
        print("You'll be prompted to place your finger at specific times.")

        input("\nPress Enter to start tests...")

        analyzer.run_all_tests()

        print("\n✅ Analysis complete!")
        print("\nPlease share ALL the output above so we can create")
        print("a working capture implementation for your scanner.")
    else:
        print("\n❌ Scanner not found. Run test_libusb.py first.")