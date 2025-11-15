import platform
import sys

print(f"Python version: {sys.version}")
print(f"Architecture: {platform.architecture()}")
print(f"Python executable: {sys.executable}")

# Check if 64-bit
is_64bit = platform.architecture()[0] == '64bit'
print(f"\nUse: {'MS64' if is_64bit else 'MS32'} folder from libusb")