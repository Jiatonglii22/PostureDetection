import os
import subprocess
import sys
from pathlib import Path

from sync_sensors import synchronize

IMU_DIR = Path("data/raw_imu")
AIRPODS_DIR = Path("data/raw_airpods")
COMBINED_DIR = Path("data/combined")
RUNTIME_DIR = Path("data/runtime")

# safety cap so the Arduino stops on its own if the receiver never signals it
MAX_DURATION_S = 15 * 60

# how long to wait for collect_data.py to close its CSV after the stop signal
STOP_TIMEOUT_S = 8


class Recording:
    """One recording: one iPhone session, one Arduino file, one AirPods file.

    All three output files share the same name, e.g. P01_s1_seated_upright.csv:
        data/raw_imu/<name>.csv       brace IMUs (Arduino)
        data/raw_airpods/<name>.csv   AirPods head motion
        data/combined/<name>.csv      synchronized result
    """

    def __init__(self, name, port=None):
        self.name = name
        self.port = port

        self.imu_file = IMU_DIR / f"{name}.csv"
        self.airpods_file = AIRPODS_DIR / f"{name}.csv"
        self.combined_file = COMBINED_DIR / f"{name}.csv"
        self.stop_file = RUNTIME_DIR / f"{name}.stop"

        self.session_id = None
        self.process = None
        self._warned_arduino_exit = False

    def existing_files(self):
        """Output files that already exist (recording would overwrite them)."""
        return [
            path
            for path in (self.imu_file, self.airpods_file, self.combined_file)
            if path.exists()
        ]

    def accept(self, session_id):
        """Return True if a packet from this iPhone session belongs to this recording.

        The first session seen starts the Arduino. Packets from any other session
        are ignored so two sessions never end up in the same files.
        """
        if not session_id:
            return False

        if self.session_id is None:
            self.session_id = session_id
            self._start_arduino()
            return True

        if session_id != self.session_id:
            return False

        self._check_arduino_alive()
        return True

    def _start_arduino(self):
        for folder in (IMU_DIR, AIRPODS_DIR, RUNTIME_DIR):
            folder.mkdir(parents=True, exist_ok=True)

        # a stop file left over from a crashed run would end the recording instantly
        self.stop_file.unlink(missing_ok=True)

        command = [
            sys.executable,
            "collect_data.py",
            str(self.imu_file),
            "--duration", str(MAX_DURATION_S),
            "--stop-file", str(self.stop_file),
        ]
        if self.port:
            command.extend(["--port", self.port])

        # Run the Arduino recorder in its own process group so Ctrl+C in this
        # terminal only stops the receiver. The receiver then stops the Arduino
        # through the stop file and waits for it to close its CSV cleanly.
        kwargs = {}
        if os.name == "nt":
            kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
        else:
            kwargs["start_new_session"] = True

        self.process = subprocess.Popen(command, **kwargs)
        print(f"Started Arduino recording: {self.imu_file}")

    def _check_arduino_alive(self):
        if self._warned_arduino_exit or self.process is None:
            return
        if self.process.poll() is not None:
            self._warned_arduino_exit = True
            print(
                f"WARNING: Arduino recording exited early (code {self.process.returncode}). "
                "AirPods data is still being saved, but there will be no brace data. "
                "Check the serial port and that the Arduino Serial Monitor is closed."
            )

    def finalize(self):
        """Stop the Arduino, then synchronize both recordings into data/combined/."""
        if self.process is None:
            print("No AirPods data was received, so no recording was started.")
            return

        print("Finishing recording...")

        # tell collect_data.py to stop collecting data
        self.stop_file.touch()
        try:
            self.process.wait(timeout=STOP_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            # don't leave an orphaned process holding the serial port
            self.process.kill()
            self.process.wait()
            print("Arduino recording did not stop in time and was killed.")
            print(f"{self.imu_file} may be incomplete. Synchronization skipped.")
            return
        finally:
            self.stop_file.unlink(missing_ok=True)

        if self.process.returncode != 0:
            print("Arduino recording ended with an error. Synchronization skipped.")
            return

        if not self.imu_file.exists() or not self.airpods_file.exists():
            print("Missing Arduino or AirPods recording. Synchronization skipped.")
            return

        COMBINED_DIR.mkdir(parents=True, exist_ok=True)
        try:
            synchronize(self.imu_file, self.airpods_file, self.combined_file)
        except Exception as error:
            print(f"Synchronization failed: {error}")
            print("Original recordings were preserved.")
