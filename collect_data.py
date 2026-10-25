
import csv
import time
import serial

PORT = "/dev/cu.usbmodem1101"
BAUD_RATE = 115200
OUTPUT_FILE = "posture_data.csv"

HEADER = [
    "timestamp_ms",
    "ax_upper", "ay_upper", "az_upper",
    "gx_upper", "gy_upper", "gz_upper",
    "ax_lower", "ay_lower", "az_lower",
    "gx_lower", "gy_lower", "gz_lower"
]

duration_seconds = 60  # Record for 60 seconds

print("Connecting to XIAO...")
print("Close Arduino Serial Monitor before running this script.")

with serial.Serial(PORT, BAUD_RATE, timeout=2) as ser:
    time.sleep(2)
    ser.reset_input_buffer()

    start_time = time.time()
    rows_saved = 0

    with open(OUTPUT_FILE, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(HEADER)

        print(f"Recording for {duration_seconds} seconds...")

        try:
            while time.time() - start_time < duration_seconds:
                line = ser.readline().decode(
                    "utf-8", errors="ignore"
                ).strip()

                if not line:
                    continue

                values = line.split(",")

                # Skip header, errors, and incomplete readings
                if len(values) != len(HEADER):
                    continue

                try:
                    [float(value) for value in values]
                except ValueError:
                    continue

                writer.writerow(values)
                rows_saved += 1

                if rows_saved % 50 == 0:
                    print(f"Saved {rows_saved} samples")

        except KeyboardInterrupt:
            print("Recording stopped manually.")

print(f"\nFinished. Saved {rows_saved} samples.")
print(f"File: {OUTPUT_FILE}")
