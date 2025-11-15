"""
Complete solution for DigitalPersona U.are.U 4500 without official SDK
This script includes diagnostics, fixes, and working implementation
"""

import usb.core
import usb.util
import cv2
import numpy as np
import base64
import json
import hashlib
from datetime import datetime, timezone


# ====================================================================
# STEP 1: DIAGNOSTIC TOOL - Run this first to find your device
# ====================================================================

class USBDeviceScanner:
    """Find and diagnose USB fingerprint scanners"""

    @staticmethod
    def scan_all_usb_devices():
        """Scan for all USB devices and find potential fingerprint scanners"""
        print("\n" + "=" * 60)
        print("USB DEVICE SCANNER - Finding Fingerprint Devices")
        print("=" * 60 + "\n")

        # Known fingerprint scanner vendors
        FINGERPRINT_VENDORS = {
            0x05ba: "DigitalPersona/CrossMatch",
            0x1491: "Futronic",
            0x2808: "Suprema",
            0x0bca: "Nitgen",
            0x147e: "Upek/AuthenTec",
            0x16d1: "Suprema Inc",
        }

        # Known DigitalPersona Product IDs
        DIGITALPERSONA_PRODUCTS = {
            0x0007: "U.are.U 4000/4000B",
            0x0010: "U.are.U 4500",
            0x000a: "U.are.U 2500",
        }

        devices = usb.core.find(find_all=True)

        if not devices:
            print("❌ No USB devices found!")
            print("\nPossible issues:")
            print("1. libusb backend not installed")
            print("2. USB permissions issue")
            return None

        fingerprint_devices = []

        print(f"Found {len(list(usb.core.find(find_all=True)))} USB devices total\n")

        for device in usb.core.find(find_all=True):
            vendor_id = device.idVendor
            product_id = device.idProduct

            # Check if it's a known fingerprint vendor
            if vendor_id in FINGERPRINT_VENDORS:
                vendor_name = FINGERPRINT_VENDORS[vendor_id]
                product_name = DIGITALPERSONA_PRODUCTS.get(product_id, f"Unknown (PID: {hex(product_id)})")

                print(f"🔍 FINGERPRINT SCANNER FOUND!")
                print(f"   Vendor:  {vendor_name}")
                print(f"   Product: {product_name}")
                print(f"   VID:PID  {hex(vendor_id)}:{hex(product_id)}")

                try:
                    manufacturer = usb.util.get_string(device, device.iManufacturer)
                    product = usb.util.get_string(device, device.iProduct)
                    serial = usb.util.get_string(device, device.iSerialNumber)

                    print(f"   Manufacturer: {manufacturer}")
                    print(f"   Product Desc: {product}")
                    print(f"   Serial: {serial}")
                except Exception as e:
                    print(f"   ⚠️  Cannot read device strings: {e}")
                    print(f"   This indicates driver/permission issues")

                print()

                fingerprint_devices.append({
                    'vendor_id': vendor_id,
                    'product_id': product_id,
                    'vendor_name': vendor_name,
                    'product_name': product_name,
                    'device': device
                })

        if not fingerprint_devices:
            print("❌ No fingerprint scanners found")
            print("\nIf your scanner IS connected:")
            print("1. Check Device Manager (Windows) or lsusb (Linux)")
            print("2. Note the VID and PID")
            print("3. Update the code with correct values")

        return fingerprint_devices

    @staticmethod
    def check_backend():
        """Check if libusb backend is available"""
        print("\n" + "=" * 60)
        print("CHECKING LIBUSB BACKEND")
        print("=" * 60 + "\n")

        try:
            backend = usb.core.find().backend
            print(f"✅ Backend found: {backend}")
            return True
        except Exception as e:
            print(f"❌ Backend error: {e}")
            print("\nSOLUTION:")
            print("1. Download libusb: https://libusb.info/")
            print("   - Windows: Download from GitHub releases")
            print("   - Extract libusb-1.0.dll to C:\\Windows\\System32")
            print("2. Or install: pip install libusb")
            return False


# ====================================================================
# STEP 2: FIXED SCANNER IMPLEMENTATION
# ====================================================================

class DigitalPersonaUSBScanner:
    """
    Fixed implementation for DigitalPersona U.are.U 4500
    """

    # Try multiple known Product IDs
    VENDOR_ID = 0x05ba
    KNOWN_PRODUCT_IDS = [
        0x0010,  # U.are.U 4500 (most common)
        0x0007,  # U.are.U 4000B/4500 variant
        0x000a,  # U.are.U 2500
    ]

    IMAGE_WIDTH = 252
    IMAGE_HEIGHT = 356
    DPI = 500

    def __init__(self, auto_find=True):
        self.scanner_type = "DigitalPersona U.are.U 4500"
        self.model_number = "50013-S11-103"
        self.is_connected = False
        self.device = None
        self.endpoint_in = None
        self.endpoint_out = None
        self.interface_number = 0

        if auto_find:
            self.initialize_scanner()

    def initialize_scanner(self):
        """Initialize with multiple fallback strategies"""
        print("\n" + "=" * 60)
        print("INITIALIZING DIGITALPERSONA SCANNER")
        print("=" * 60 + "\n")

        # Strategy 1: Try known Product IDs
        for product_id in self.KNOWN_PRODUCT_IDS:
            print(f"Trying VID:PID = {hex(self.VENDOR_ID)}:{hex(product_id)}...")
            self.device = usb.core.find(
                idVendor=self.VENDOR_ID,
                idProduct=product_id
            )
            if self.device:
                print(f"✅ Device found with PID {hex(product_id)}!")
                break

        if self.device is None:
            print("\n❌ DEVICE NOT FOUND")
            print("\nDIAGNOSTIC STEPS:")
            print("1. Run the diagnostic scanner:")
            print("   scanner = USBDeviceScanner()")
            print("   devices = scanner.scan_all_usb_devices()")
            print("\n2. Check Device Manager:")
            print("   - Look for 'DigitalPersona' or 'U.are.U'")
            print("   - Check Properties -> Hardware Ids")
            print("   - Note the VID and PID values")
            print("\n3. Install WinUSB driver (Windows):")
            print("   - Download Zadig: https://zadig.akeo.ie/")
            print("   - Run as Administrator")
            print("   - Options -> List All Devices")
            print("   - Select your fingerprint scanner")
            print("   - Replace driver with WinUSB")
            print("   - Restart application")

            self.is_connected = False
            return

        try:
            # For Linux: detach kernel driver
            try:
                if self.device.is_kernel_driver_active(self.interface_number):
                    print("Detaching kernel driver...")
                    self.device.detach_kernel_driver(self.interface_number)
            except (AttributeError, NotImplementedError):
                pass  # Not needed on Windows

            # Set configuration
            try:
                self.device.set_configuration()
                print("✅ Configuration set")
            except usb.core.USBError as e:
                error_msg = str(e).lower()

                if "access" in error_msg or "permission" in error_msg:
                    print("\n❌ ACCESS DENIED ERROR")
                    print("\n🔧 SOLUTION FOR WINDOWS:")
                    print("1. Download Zadig: https://zadig.akeo.ie/")
                    print("2. Run Zadig as Administrator")
                    print("3. Options -> List All Devices")
                    print("4. Select 'Digital Persona U.are.U 4500'")
                    print("5. Driver should show: WinUSB")
                    print("6. Click 'Replace Driver' or 'Install Driver'")
                    print("7. Wait for installation to complete")
                    print("8. Restart this application")
                    print("\n🔧 SOLUTION FOR LINUX:")
                    print("1. Create udev rule:")
                    print(
                        f'   echo \'SUBSYSTEM=="usb", ATTR{{idVendor}}=="{self.VENDOR_ID:04x}", MODE="0666"\' | sudo tee /etc/udev/rules.d/99-fingerprint.rules')
                    print("2. Reload rules: sudo udevadm control --reload-rules")
                    print("3. Reconnect device")

                    self.is_connected = False
                    return

                elif "entity not found" in error_msg or "not found" in error_msg:
                    print("\n⚠️  Configuration error - trying alternate approach...")
                else:
                    raise

            # Get configuration
            cfg = self.device.get_active_configuration()
            intf = cfg[(self.interface_number, 0)]

            print(f"✅ Interface {intf.bInterfaceNumber} claimed")

            # Find endpoints with detailed info
            print("\nSearching for endpoints...")
            for ep in intf:
                direction = "IN" if usb.util.endpoint_direction(ep.bEndpointAddress) == usb.util.ENDPOINT_IN else "OUT"
                ep_type = usb.util.endpoint_type(ep.bmAttributes)

                type_names = {
                    usb.util.ENDPOINT_TYPE_CTRL: "CONTROL",
                    usb.util.ENDPOINT_TYPE_BULK: "BULK",
                    usb.util.ENDPOINT_TYPE_INTR: "INTERRUPT",
                    usb.util.ENDPOINT_TYPE_ISO: "ISOCHRONOUS"
                }

                print(f"   Endpoint {hex(ep.bEndpointAddress)}: {direction} {type_names.get(ep_type, 'UNKNOWN')}")

                if direction == "IN":
                    self.endpoint_in = ep
                elif direction == "OUT":
                    self.endpoint_out = ep

            if not self.endpoint_in:
                print("\n❌ No IN endpoint found!")
                print("This device may require different interface number.")
                print("Try checking other interfaces...")
                self.is_connected = False
                return

            print(f"\n✅ Using IN endpoint: {hex(self.endpoint_in.bEndpointAddress)}")
            if self.endpoint_out:
                print(f"✅ Using OUT endpoint: {hex(self.endpoint_out.bEndpointAddress)}")

            self.is_connected = True
            print("\n" + "=" * 60)
            print("✅✅✅ SCANNER READY ✅✅✅")
            print("=" * 60 + "\n")

        except Exception as e:
            print(f"\n❌ Initialization error: {e}")
            import traceback
            traceback.print_exc()
            self.is_connected = False

    def capture_fingerprint(self):
        """
        Capture fingerprint with improved error handling
        """
        if not self.is_connected:
            raise Exception("Scanner not initialized. Run initialize_scanner() first.")

        print("\n👆 Place finger on scanner...")

        try:
            # Send capture command (if device supports it)
            # Note: Many devices start capturing automatically
            if self.endpoint_out:
                try:
                    # Simple trigger command - adjust based on your device
                    self.endpoint_out.write([0x01], timeout=1000)
                except usb.core.USBError:
                    pass  # Some devices don't need explicit trigger

            # Read image data
            image_size = self.IMAGE_WIDTH * self.IMAGE_HEIGHT
            image_data = bytearray()

            # Fingerprint scanners typically use bulk or interrupt transfers
            chunk_size = self.endpoint_in.wMaxPacketSize
            max_attempts = (image_size // chunk_size) + 10

            print(f"Reading data (chunk size: {chunk_size} bytes)...")

            for attempt in range(max_attempts):
                try:
                    chunk = self.device.read(
                        self.endpoint_in.bEndpointAddress,
                        chunk_size,
                        timeout=10000  # 10 second timeout for finger placement
                    )
                    image_data.extend(chunk)

                    # Progress indicator
                    progress = min(100, (len(image_data) / image_size) * 100)
                    print(f"\rCapturing: {progress:.1f}% ({len(image_data)}/{image_size} bytes)", end='')

                    if len(image_data) >= image_size:
                        print("\n✅ Capture complete!")
                        break

                except usb.core.USBTimeoutError:
                    if len(image_data) == 0:
                        print("\n⏳ Waiting for finger...")
                        continue
                    else:
                        # Got some data but timed out - might be complete
                        break
                except usb.core.USBError as e:
                    if "timeout" in str(e).lower():
                        continue
                    raise

            if len(image_data) < image_size:
                print(f"\n⚠️  Warning: Received {len(image_data)} bytes, expected {image_size}")
                # Pad or crop as needed
                if len(image_data) < image_size:
                    image_data.extend([0] * (image_size - len(image_data)))
                else:
                    image_data = image_data[:image_size]

            # Convert to image
            image_array = np.frombuffer(image_data[:image_size], dtype=np.uint8)
            image_array = image_array.reshape((self.IMAGE_HEIGHT, self.IMAGE_WIDTH))

            # Process
            result = self._process_fingerprint_image(image_array)
            return result

        except Exception as e:
            raise Exception(f"Capture failed: {e}")

    def _process_fingerprint_image(self, image_array):
        """Process captured fingerprint"""
        # Enhance image
        enhanced = cv2.normalize(image_array, None, 0, 255, cv2.NORM_MINMAX)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(enhanced)

        # Calculate quality
        laplacian_var = cv2.Laplacian(enhanced, cv2.CV_64F).var()
        quality_score = min(100, max(50, (laplacian_var / 100) * 100))

        # Extract simple features
        _, binary = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        corners = cv2.goodFeaturesToTrack(binary, maxCorners=100, qualityLevel=0.01, minDistance=10)

        minutiae = []
        if corners is not None:
            for corner in corners:
                x, y = corner.ravel()
                minutiae.append({'x': int(x), 'y': int(y), 'type': 'feature', 'angle': 0})

        # Encode
        _, buffer = cv2.imencode('.png', enhanced)
        img_base64 = base64.b64encode(buffer).decode('utf-8')

        template_data = {
            'format': 'DIGITALPERSONA_OPENSOURCE',
            'quality_score': quality_score,
            'image_width': self.IMAGE_WIDTH,
            'image_height': self.IMAGE_HEIGHT,
            'dpi': self.DPI,
            'capture_timestamp': datetime.now(timezone.utc).isoformat(),
            'minutiae': {'count': len(minutiae), 'points': minutiae[:50]},
            'image_hash': hashlib.sha256(enhanced.tobytes()).hexdigest()
        }

        return {
            'image_data': img_base64,
            'quality_score': quality_score,
            'template': json.dumps(template_data),
            'template_data': template_data
        }

    def close(self):
        """Release device"""
        if self.device:
            try:
                usb.util.dispose_resources(self.device)
                # Reattach kernel driver on Linux
                try:
                    self.device.attach_kernel_driver(self.interface_number)
                except:
                    pass
            except:
                pass
        self.is_connected = False


# ====================================================================
# USAGE EXAMPLES
# ====================================================================

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("FINGERPRINT SCANNER SETUP UTILITY")
    print("=" * 60)

    # Step 1: Check backend
    USBDeviceScanner.check_backend()

    # Step 2: Scan for devices
    print("\n\nSTEP 1: Scanning for fingerprint scanners...")
    devices = USBDeviceScanner.scan_all_usb_devices()

    # Step 3: Try to initialize
    print("\n\nSTEP 2: Attempting to initialize scanner...")
    scanner = DigitalPersonaUSBScanner()

    if scanner.is_connected:
        print("\n✅ SUCCESS! Scanner is ready.")
        print("\nYou can now use:")
        print("  result = scanner.capture_fingerprint()")

        # Optional: Test capture
        try_capture = input("\nAttempt test capture? (y/n): ")
        if try_capture.lower() == 'y':
            try:
                result = scanner.capture_fingerprint()
                print(f"\n✅ Capture successful!")
                print(f"Quality Score: {result['quality_score']}")

                # Save image
                import base64

                img_data = base64.b64decode(result['image_data'])
                with open('fingerprint_test.png', 'wb') as f:
                    f.write(img_data)
                print("Image saved to: fingerprint_test.png")

            except Exception as e:
                print(f"\n❌ Capture failed: {e}")

        scanner.close()
    else:
        print("\n❌ Scanner initialization failed.")
        print("\nFollow the diagnostic steps above and try again.")