# ML Posture Detection — Setup and Data Collection

## 1. Project Overview

This project uses two MPU-6050 IMU sensors connected to a Seeed XIAO nRF52840 to collect upper-back and lower-back motion data for posture detection.

The Arduino sketch reads sensor measurements and streams them over USB serial. A separate Python script receives the data and saves it to a CSV file for subsequent analysis and machine learning.

## 2. Requirements

### Hardware

- Seeed XIAO nRF52840 microcontroller
- Two MPU-6050 accelerometer/gyroscope modules
- Jumper wires and any required breadboard
- USB data cable compatible with the XIAO
- Mac/Windows computer
- Airpods (Gen 3 or newer)
- iPhone 

### Software

- Arduino IDE
- Seeed XIAO nRF52840 board support package
- Python 3
- VS Code or another Python editor
- Python package: `pyserial`

## 3. Hardware Configuration

Connect both MPU-6050 modules to the XIAO using the I²C interface.

- Connect both sensors' SDA pins to the XIAO SDA pin.
- Connect both sensors' SCL pins to the XIAO SCL pin.
- Connect both sensors' GND pins to GND.
- Connect both sensors' VCC pins to the appropriate supported supply voltage.
- Configure the sensors to use different I²C addresses.

For the current Arduino sketch:

| Sensor | I²C address | Intended placement |
|---|---|---|
| Upper sensor | `0x68` | Upper back |
| Lower sensor | `0x69` | Lower back |

The AD0 pin determines the address selection on typical MPU-6050 modules. Verify the actual addresses using an I²C scanner before running the program.

## 4. Project Files

Keep the Arduino and Python programs as separate files.

```text
ML_posture_detection/
├── ML_posture_detection.ino
├── collect_data.py
├── airpods_receiver.py
├── recorder_controller.py
├── sync_sensors.py
└── posture_data.csv       # Generated after recording
```

The CSV file is generated automatically when data collection starts. It does not need to exist beforehand.

## 5. Arduino Setup

1. Install Arduino IDE.
2. Install the Seeed XIAO nRF52840 board support package.
3. Connect the XIAO to the computer using a USB data cable.
4. Select the correct board and USB port in Arduino IDE.
5. Open `ML_posture_detection.ino`.
6. Upload the sketch.
7. Confirm that the sketch compiles and uploads successfully.

The sketch should initialize both MPU-6050 sensors and output comma-separated readings at approximately 50 Hz, or one sample every 20 milliseconds.

The expected serial header is:

```text
timestamp_ms,ax_upper,ay_upper,az_upper,gx_upper,gy_upper,gz_upper,ax_lower,ay_lower,az_lower,gx_lower,gy_lower,gz_lower
```

Accelerometer values are expressed in g, and gyroscope values are expressed in degrees per second.

To check the readings, open Serial Monitor and set the baud rate to `115200`. Close Serial Monitor before running the Python collection script.

## 6. Python Environment Setup

### Check Python

Open the VS Code terminal and run:

```bash
python3 --version
```

Python 3 should be installed and available in the terminal.

### Install the required packages 

```bash
python3 -m pip -r requirements.txt 
```

The script uses Python's built-in `csv` and `time` modules, so no additional installation is needed for those modules.

## 7. Configure the Serial Port

Find the XIAO's current serial port in Arduino IDE under **Tools → Port**.

On macOS, the port may look like:

```text
/dev/cu.usbmodem1101
```

The port name can change when the board is reconnected or enters bootloader mode.

Open `collect_data.py` and update the configuration:

```python
PORT = "/dev/cu.usbmodem1101"
BAUD_RATE = 115200
OUTPUT_FILE = "posture_data.csv"
```

Use the actual port shown on your computer.

## 8. Collect Sensor Data

1. Connect the XIAO and both sensors.
2. Confirm that the Arduino sketch is running.
3. Close Arduino Serial Monitor.
4. Open the project folder in VS Code.
5. Open a terminal in the project folder.
6. Run:

```bash
python3 collect_data.py data/{file_name} --port {port_num} --duration {duration}
```

The current script records for 60 seconds by default. To change the recording duration, modify:

```python
duration_seconds = 60
```

Press `Ctrl+C` to stop recording early.

The script prints progress updates and reports the number of saved samples when recording ends.

### Recording with AirPods (head/neck)

`airpods_receiver.py` receives AirPods head motion from the Sensor Logger app over Wi-Fi and starts the brace recording automatically. Run one receiver per recording, named `P{participant}_s{session}_{posture}`:

```bash
python airpods_receiver.py P01_s1_seated_upright
```

The XIAO's serial port is found automatically. Add `--port {port_num}` to choose one yourself.

1. Make sure the phone and computer are on the same Wi-Fi. In Sensor Logger, turn on HTTP push to `http://{computer_ip}:8000/airpods` and enable Headphone motion.
2. Start the receiver, then press **Start** in Sensor Logger. The first AirPods packet starts the Arduino recording.
3. Press **Stop** on the phone, then `Ctrl+C` in the terminal. The receiver stops the Arduino and synchronizes the two recordings.

All three files share the recording name:

```text
data/raw_imu/P01_s1_seated_upright.csv       brace IMUs
data/raw_airpods/P01_s1_seated_upright.csv   AirPods
data/combined/P01_s1_seated_upright.csv      synchronized
```

The receiver refuses names that already exist or postures it doesn't recognize. On Windows, allow Python through the firewall if the receiver never shows incoming packets.

Recordings made before the AirPods (brace only) are kept separately in `data/raw_imu_brace_only/`.

**Check the sync.** Start each recording with a quick forward bow (head and torso together), then run:

```bash
python analysis/sync_check.py P01_s1_seated_upright
```

It saves `results/sync_check/P01_s1_seated_upright.png`, showing the rotation speed of all three sensors on one clock. The bow should spike at the same moment in every panel.

**Analysis.** The scripts in `analysis/` read `data/combined/` by default and use the AirPods columns as extra features. Add `--source brace_only` to `01_data_inspection.py`, `02_preprocessing_data.py` and `03_eda.py` to rerun the older brace-only recordings.

## 9. Output Data

The script generates `posture_data.csv` in the current working directory, unless `OUTPUT_FILE` specifies a different location.

The file contains 13 columns:

| Column group | Contents |
|---|---|
| Timestamp | Elapsed time in milliseconds |
| Upper sensor | Three accelerometer and three gyroscope axes |
| Lower sensor | Three accelerometer and three gyroscope axes |

At 50 Hz, a 60-second recording should contain approximately 3,000 samples, although the actual number may vary.

To check the output location, run:

```bash
pwd
ls -l posture_data.csv
```

To open the current directory in Finder:

```bash
open .
```

## 10. Collect Labeled Posture Data

For initial model development, collect separate recordings for each posture.

| Filename | Activity | Duration |
|---|---|---|
| `good_01.csv` | Upright sitting | 60 seconds |
| `slouch_01.csv` | Slouched sitting | 60 seconds |
| `good_02.csv` | Upright sitting | 60 seconds |
| `slouch_02.csv` | Slouched sitting | 60 seconds |

Change `OUTPUT_FILE` in the Python script before each recording to save separate files.

Keep sensor placement consistent between sessions. Record the posture label and any relevant notes so the data can be labeled during preprocessing.

## 11. Troubleshooting

### Python command not found

Use:

```bash
python3 --version
```

If Python is installed, run scripts with `python3`, not `python`.

### Serial port not found

Check the available ports:

```bash
ls /dev/cu.*
```

Reconnect the XIAO and check again. Select the current port in Arduino IDE and update `PORT` in `collect_data.py`.

### Serial port is busy

Close Arduino Serial Monitor and any other program using the same serial port.

### Arduino upload fails

- Verify the selected board and port.
- Use a USB data cable.
- If necessary, double-press the XIAO RESET button to enter bootloader mode.
- Recheck the available ports and select the port that appears.
- If the port is detected but upload still fails, check the bootloader and DFU configuration.

### Python cannot import serial

Install the package in the Python environment used to run the script:

```bash
python3 -m pip install pyserial
```

### CSV file is empty or has too few rows

- Confirm that the Arduino sketch is running.
- Verify that the serial output uses the expected 13-column format.
- Confirm that the baud rate is `115200`.
- Close Serial Monitor before starting Python.
- Confirm that both sensors are initialized at their expected I²C addresses.

## 12. Important Notes

- The upper back sensor has a pink sticker, the lower back sensor has no sticker. 
- The Arduino sketch runs on the XIAO independently of which computer it was uploaded from.
- The Python script must be available on each computer used for data collection.
- Python and `pyserial` must be installed on each computer that runs the collection script.
- The CSV file is saved on the computer running Python, not on the XIAO.
- The current data collection pipeline records raw sensor measurements; posture classification and machine learning are separate subsequent steps.
