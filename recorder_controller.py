
import subprocess
import sys
from pathlib import Path
from sync_sensors import synchronize 

CURRENT_SESSION = None
ARDUINO_PROCESS = None

# store locations of Arduino recording 
ARDUINO_FILE = None 
STOP_FILE = None 

def start_arduino_recording(filename, port=None):
    global ARDUINO_PROCESS
    ARDUINO_FILE = Path("data/raw_imu") / filename
    ARDUINO_FILE.parent.mkdir(parents=True, exist_ok=True)

    STOP_FILE = Path("data/runtime") / f"{filename}.stop"
    STOP_FILE.parent.mkdir(parents=True, exist_ok=True)

    command = [
        sys.executable, 
        "collect_data.py", 
        str(ARDUINO_FILE), 
        "--duration", "120", # seconds 
        "--stop-file", str(STOP_FILE)
    ]

    if port: 
        command.extend(["--port", port])

    ARDUINO_PROCESS = subprocess.Popen(command)
    print(f"Started Arduino recording: {ARDUINO_FILE}")


def handle_sensor_logger_session(session_id, filename, port=None):
    global CURRENT_SESSION

    if not session_id:
        return

    if CURRENT_SESSION is None: 
        start_arduino_recording(session_id, filename, port)
        CURRENT_SESSION = session_id 

    # prevents two sessions from combining into the same file 
    elif session_id != CURRENT_SESSION: 
        raise ValueError("Different sensor logger session is already active")

def finalize_recording(airpods_file):
    global ARDUINO_PROCESS, ARDUINO_FILE, STOP_FILE

    # nothing to synchronize if the Arduino never started
    if ARDUINO_PROCESS is None:
        print("No Arduino recording was started.")
        return

    print("Finishing recording...")

    # tell collect_data.py to stop collecting data
    STOP_FILE.touch()

    try:
        # wait for collect_data.py to exit and close its CSV
        ARDUINO_PROCESS.wait(timeout=8)

    except subprocess.TimeoutExpired:
        # avoid synchronizing while the Arduino CSV is still open
        print("Arduino recording did not stop in time.")
        print("Synchronization skipped to protect the raw data.")
        return

    finally:
        # remove the stop signal after the recording
        STOP_FILE.unlink(missing_ok=True)

    # check that the Arduino process exited successfully
    if ARDUINO_PROCESS.returncode != 0:
        print("Arduino recording ended with an error.")
        print("Synchronization skipped.")
        return

    # both recording files must exist
    airpods_file = Path(airpods_file)

    if not ARDUINO_FILE.exists() or not airpods_file.exists():
        print("Missing Arduino or AirPods recording.")
        return

    # Processed file uses the same participant/session/posture name
    output_file = Path("data/combined") / airpods_file.name
    output_file.parent.mkdir(parents=True, exist_ok=True)

    if output_file.exists():
        print(f"Processed file already exists: {output_file}")
        return

    # synchronize the two recordings
    try:
        synchronize(
            ARDUINO_FILE,
            airpods_file,
            output_file
        )

        print(f"Combined recording saved: {output_file}")

    except Exception as error:
        print(f"Synchronization failed: {error}")
        print("Original recordings were preserved.")