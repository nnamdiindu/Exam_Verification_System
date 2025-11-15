"""
LibUSB Backend Tester - Fixed Version
Run this to verify libusb is working before trying scanner
"""

import sys

print("="*70)
print("LIBUSB BACKEND INSTALLATION TESTER (FIXED)")
print("="*70)

# Test 1: Check if PyUSB is installed
print("\n[1/4] Checking PyUSB installation...")
try:
    import usb.core
    import usb.util
    print("✅ PyUSB is installed")
except ImportError as e:
    print(f"❌ PyUSB not installed: {e}")
    print("   Install with: pip install pyusb")
    sys.exit(1)

# Test 2: Actually try to use the backend (not just check attributes)
print("\n[2/4] Testing libusb backend by enumerating devices...")
backend_working = False

try:
    # This is the REAL test - try to find devices
    devices = list(usb.core.find(find_all=True))

    print("✅ libusb backend is WORKING!")
    print(f"   Successfully enumerated {len(devices)} USB devices")
    backend_working = True

except usb.core.NoBackendError as e:
    print(f"❌ No backend available: {e}")
    print("\nThe libusb DLL is not being found.")

    # Show where Python is looking
    print("\nPython is searching in these locations:")
    import os
    paths = os.environ.get('PATH', '').split(';')
    relevant_paths = [p for p in paths if 'python' in p.lower() or 'windows' in p.lower()]
    for path in relevant_paths[:5]:
        print(f"   - {path}")

    print("\n❌ LIBUSB DLL NOT ACCESSIBLE")
    print("\nSOLUTION - Try this method:")
    print("1. pip uninstall pyusb -y")
    print("2. pip install pyusb")
    print("3. pip install libusb-package")
    print("4. Restart Python and try again")

except Exception as e:
    print(f"❌ Unexpected error: {e}")
    import traceback
    traceback.print_exc()

if not backend_working:
    sys.exit(1)

# Test 3: Show USB devices found
print("\n[3/4] Listing USB devices...")
try:
    devices = list(usb.core.find(find_all=True))

    if not devices:
        print("⚠️  No USB devices found")
        print("   This is unusual. Possible reasons:")
        print("   - USB controllers disabled")
        print("   - Running in VM with no USB passthrough")
        print("   - Permission issues")
    else:
        print(f"✅ Found {len(devices)} USB devices\n")

        # Group by vendor
        vendors = {}
        for dev in devices:
            vid = dev.idVendor
            if vid not in vendors:
                vendors[vid] = []
            vendors[vid].append(dev)

        print("   Devices by vendor:")
        for vid, devs in list(vendors.items())[:10]:  # Show first 10 vendors
            print(f"\n   Vendor ID {vid:04x} ({len(devs)} device(s)):")
            for dev in devs[:3]:  # Show first 3 devices per vendor
                try:
                    mfg = usb.util.get_string(dev, dev.iManufacturer) if dev.iManufacturer else "Unknown"
                except:
                    mfg = "Unknown"
                print(f"      - PID {dev.idProduct:04x}: {mfg}")

        if len(vendors) > 10:
            print(f"\n   ... and {len(vendors) - 10} more vendors")

except Exception as e:
    print(f"❌ Error listing devices: {e}")

# Test 4: Search specifically for DigitalPersona
print("\n[4/4] Searching for DigitalPersona fingerprint scanners...")
try:
    VENDOR_ID = 0x05ba
    KNOWN_PRODUCT_IDS = [0x0010, 0x0007, 0x000a, 0x000c, 0x0014]

    # Search for any DigitalPersona device
    dp_devices = list(usb.core.find(find_all=True, idVendor=VENDOR_ID))

    if not dp_devices:
        print("❌ No DigitalPersona devices found")
        print("\n   Troubleshooting:")
        print("   1. Is the scanner plugged in?")
        print("   2. Check Windows Device Manager:")
        print("      - Look for 'DigitalPersona' or 'U.are.U'")
        print("      - Right-click -> Properties -> Details")
        print("      - Select 'Hardware Ids'")
        print("      - Look for VID_XXXX&PID_XXXX")
        print("\n   3. If you see the device in Device Manager:")
        print("      - You need to install WinUSB driver using Zadig")
        print("      - Download: https://zadig.akeo.ie/")
    else:
        print(f"✅ Found {len(dp_devices)} DigitalPersona device(s)!\n")

        for i, dev in enumerate(dp_devices, 1):
            print(f"   Device {i}:")
            print(f"   - VID:PID = {dev.idVendor:04x}:{dev.idProduct:04x}")
            print(f"   - Bus: {dev.bus}, Address: {dev.address}")

            # Identify product
            product_names = {
                0x0007: "U.are.U 4000/4000B",
                0x0010: "U.are.U 4500",
                0x000a: "U.are.U 2500",
                0x000c: "U.are.U 5100",
                0x0014: "U.are.U 5160"
            }
            product_name = product_names.get(dev.idProduct, "Unknown model")
            print(f"   - Model: {product_name}")

            # Try to read device strings
            try:
                manufacturer = usb.util.get_string(dev, dev.iManufacturer)
                product = usb.util.get_string(dev, dev.iProduct)
                serial = usb.util.get_string(dev, dev.iSerialNumber)

                print(f"   - Manufacturer: {manufacturer}")
                print(f"   - Product: {product}")
                print(f"   - Serial: {serial}")
                print("   ✅ Device strings readable - Good sign!")

            except usb.core.USBError as e:
                error_str = str(e).lower()
                print(f"   ⚠️  Cannot read device strings")

                if "access" in error_str or "permission" in error_str:
                    print("   ❌ ACCESS DENIED - Driver issue detected!")
                    print("\n   SOLUTION: Install WinUSB driver")
                    print("   1. Download Zadig: https://zadig.akeo.ie/")
                    print("   2. Run as Administrator")
                    print("   3. Options -> List All Devices")
                    print("   4. Select your DigitalPersona scanner")
                    print("   5. Target driver: WinUSB")
                    print("   6. Click 'Replace Driver'")
                elif "entity not found" in error_str or "not found" in error_str:
                    print("   ❌ Device descriptor error")
                    print("   This usually means wrong driver is installed")
                else:
                    print(f"   Error: {e}")

            # Try to access configuration
            try:
                cfg = dev.get_active_configuration()
                print(f"   - Configuration: {cfg.bConfigurationValue}")
                print(f"   - Interfaces: {cfg.bNumInterfaces}")
                print("   ✅ Can access device configuration!")

            except usb.core.USBError as e:
                print(f"   ❌ Cannot access configuration: {e}")
                print("   You MUST install WinUSB driver using Zadig")

            print()

except Exception as e:
    print(f"❌ Error during search: {e}")
    import traceback
    traceback.print_exc()

# Final summary
print("\n" + "="*70)
print("TEST SUMMARY")
print("="*70 + "\n")

if backend_working:
    print("✅ libusb backend is WORKING correctly!\n")

    if 'dp_devices' in locals() and dp_devices:
        print("✅ Your DigitalPersona scanner WAS DETECTED!\n")

        # Check if we could read strings
        strings_readable = False
        config_accessible = False

        for dev in dp_devices:
            try:
                usb.util.get_string(dev, dev.iManufacturer)
                strings_readable = True
            except:
                pass

            try:
                dev.get_active_configuration()
                config_accessible = True
            except:
                pass

        if strings_readable and config_accessible:
            print("✅✅✅ SCANNER IS FULLY READY! ✅✅✅")
            print("\nYou can now run your fingerprint scanner code!")
            print("\nNext step: Run fingerprint_scanner.py")
        else:
            print("⚠️  Scanner detected but driver needs to be changed\n")
            print("NEXT STEP: Install WinUSB driver using Zadig")
            print("="*70)
            print("ZADIG INSTRUCTIONS:")
            print("="*70)
            print("1. Download: https://zadig.akeo.ie/")
            print("2. Run Zadig as Administrator")
            print("3. Options -> List All Devices")
            print("4. Find and select your scanner in dropdown")
            print("5. Make sure target driver shows: WinUSB")
            print("6. Click 'Install Driver' or 'Replace Driver'")
            print("7. Wait for 'Driver installed successfully' message")
            print("8. Close Zadig")
            print("9. Run this test again")
            print("="*70)
    else:
        print("❌ DigitalPersona scanner NOT detected\n")
        print("Possible reasons:")
        print("1. Scanner not connected")
        print("2. Scanner has different Vendor ID")
        print("3. Scanner visible in Device Manager but not accessible\n")
        print("ACTION: Check Windows Device Manager")
        print("1. Press Win+X -> Device Manager")
        print("2. Look for your scanner (might be under 'Biometric Devices'")
        print("3. Right-click -> Properties -> Details -> Hardware Ids")
        print("4. Note the VID and PID values")
        print("5. Update the code if they're different from 05ba")
else:
    print("❌ libusb backend is NOT working")
    print("\nThis should have been fixed by the device enumeration test.")
    print("If you see this message, please share full output.")

print("\n" + "="*70 + "\n")