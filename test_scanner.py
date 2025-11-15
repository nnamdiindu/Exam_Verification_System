import usb.core
import usb.backend.libusb1

print("=== USB Backend Test ===\n")

# Check if backend is available
try:
    backend = usb.backend.libusb1.get_backend()
    print(f"✓ libusb backend found: {backend}")
except:
    print("✗ libusb backend NOT found")
    print("\nInstall libusb:")
    print("1. Download Zadig: https://zadig.akeo.ie/")
    print("2. Run as Administrator")
    print("3. Options > List All Devices")
    print("4. Select DigitalPersona device")
    print("5. Install WinUSB driver")
    exit()

print("\n=== Searching for DigitalPersona Scanner ===\n")

# Find ALL USB devices
devices = list(usb.core.find(find_all=True))
print(f"Found {len(devices)} USB devices total\n")

# Look for DigitalPersona
dp_found = False
for device in devices:
    try:
        if device.idVendor == 0x05ba:  # DigitalPersona
            print(f">>> FOUND DIGITALPERSONA DEVICE! <<<")
            print(f"  Vendor ID: 0x{device.idVendor:04x}")
            print(f"  Product ID: 0x{device.idProduct:04x}")
            print(f"  Bus: {device.bus}")
            print(f"  Address: {device.address}")

            try:
                product = usb.util.get_string(device, device.iProduct)
                print(f"  Product: {product}")
            except:
                print(f"  Product: (Unable to read)")

            dp_found = True
    except:
        continue

if not dp_found:
    print("✗ DigitalPersona U.are.U 4500 NOT detected\n")
    print("Troubleshooting:")
    print("1. Check if scanner is plugged in (LED should be on)")
    print("2. Try different USB port")
    print("3. Check Device Manager for the device")
    print("4. Install WinUSB driver using Zadig")
else:
    print("\n✓ Scanner detected successfully!")
    print("Your scanner is ready to use.")