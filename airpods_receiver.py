"""Receive AirPods head motion from the Sensor Logger app and record the brace at the same time.

Run one receiver per recording:

    python airpods_receiver.py P01_s1_seated_upright

The XIAO's serial port is found automatically; pass --port COM10 to choose one.

1. Start this script, then press Start in Sensor Logger on the phone.
   The first AirPods packet starts the Arduino recording automatically.
2. Press Stop on the phone, then Ctrl+C here.
   The receiver stops the Arduino and writes the synchronized file.

Output files (all share the recording name):
    data/raw_imu/P01_s1_seated_upright.csv       brace IMUs
    data/raw_airpods/P01_s1_seated_upright.csv   AirPods
    data/combined/P01_s1_seated_upright.csv      synchronized
"""

import argparse
import csv
import re
import socket
import sys
import time
from contextlib import asynccontextmanager

import uvicorn
from fastapi import FastAPI
from serial.tools import list_ports

from recorder_controller import Recording

POSTURES = [
    "neck_roll", "neck_up_down",
    "seated_forward_lean", "seated_lean_left", "seated_lean_right",
    "seated_reclined", "seated_slouch", "seated_tech_neck",
    "seated_twist", "seated_upright",
    "sit_to_stand",
    "standing_slouch", "standing_tech_neck", "standing_upright",
    "neck_side_to_side",
]

# participant_session_posture, e.g. P01_s1_seated_upright
NAME_PATTERN = re.compile(r"^P\d{2}_s\d+_(?P<posture>[a-z_]+)$")

MEASUREMENT_FIELDS = [
    "pitch", "roll", "yaw",
    "rotationRateX", "rotationRateY", "rotationRateZ",
    "quaternionW", "quaternionX", "quaternionY", "quaternionZ",
    "accelerationX", "accelerationY", "accelerationZ",
    "gravityX", "gravityY", "gravityZ",
]

HEADER = [
    "session_id",
    "message_id",
    "sensor_timestamp_ns",
    "host_received_ns",
    "devicelocation",
] + MEASUREMENT_FIELDS + ["sensor_type"]


def parse_args():
    parser = argparse.ArgumentParser(description="Record AirPods + brace IMU data.")
    parser.add_argument(
        "name",
        help="Recording name in the format P01_s1_seated_upright (.csv optional)",
    )
    parser.add_argument(
        "--port",
        default=None,
        help="Arduino serial port, e.g. COM10 (Windows) or /dev/cu.usbmodem1101 (Mac). "
             "Leave out to find the XIAO automatically.",
    )
    parser.add_argument("--http-port", type=int, default=8000, help="Port Sensor Logger pushes to")
    args = parser.parse_args()

    name = args.name.removesuffix(".csv")
    match = NAME_PATTERN.match(name)
    if not match:
        sys.exit(f"'{name}' does not match the format P01_s1_seated_upright.")
    if match.group("posture") not in POSTURES:
        sys.exit(
            f"Unknown posture '{match.group('posture')}'. Choose one of:\n  "
            + "\n  ".join(POSTURES)
        )
    args.name = name
    return args


# USB vendor ID of Seeed Studio, which makes the XIAO
SEEED_VID = 0x2886


def resolve_arduino_port(requested):
    """Check the requested serial port exists, or find the XIAO automatically.

    Windows/macOS can give the XIAO a new port name after it is unplugged or
    reset, so checking here avoids finding out only after a recording started.
    """
    ports = list(list_ports.comports())
    available = "\n  ".join(f"{p.device}  ({p.description})" for p in ports) or "(none)"

    if requested:
        if any(p.device == requested for p in ports):
            return requested
        sys.exit(f"Serial port {requested} not found. Available ports:\n  {available}")

    xiao_ports = [p.device for p in ports if p.vid == SEEED_VID]
    if len(xiao_ports) == 1:
        print(f"Found XIAO on {xiao_ports[0]}")
        return xiao_ports[0]
    if not xiao_ports:
        sys.exit(f"No XIAO found. Is it plugged in? Available ports:\n  {available}")
    sys.exit(f"More than one XIAO found ({', '.join(xiao_ports)}). Choose one with --port.")


args = parse_args()
args.port = resolve_arduino_port(args.port)
recording = Recording(args.name, port=args.port)

existing = recording.existing_files()
if existing:
    sys.exit(
        "These files already exist. Choose a new recording name:\n  "
        + "\n  ".join(str(path) for path in existing)
    )


def local_ip():
    """IP address this computer uses on the local network (no data is sent)."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("8.8.8.8", 80))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


@asynccontextmanager
async def lifespan(app):
    print(f"AirPods receiver is ready for recording '{recording.name}'.")
    print(f"Sensor Logger push URL: http://{local_ip()}:{args.http_port}/airpods")
    print("Press Start in Sensor Logger. Press Ctrl+C here when finished.")

    yield  # FastAPI handles incoming HTTP requests here

    # runs when the receiver shuts down (Ctrl+C)
    print("AirPods receiver stopped.")
    recording.finalize()


app = FastAPI(lifespan=lifespan)


@app.post("/airpods")
async def receive_airpods(data: dict):
    received_ns = time.time_ns()

    samples = [s for s in data.get("payload", []) if s.get("name") == "headphone"]
    if not samples:
        return {"status": "ignored", "reason": "no headphone samples"}

    session_id = data.get("sessionId")
    if not recording.accept(session_id):
        return {"status": "ignored", "reason": "different Sensor Logger session"}

    # save the original data without making assumptions about the fields available for headphone motion
    with recording.airpods_file.open("a", newline="") as f:
        writer = csv.writer(f)

        if f.tell() == 0:
            writer.writerow(HEADER)

        for sample in samples:
            values = sample.get("values", {})

            row = [
                session_id,
                data.get("messageId"),
                sample.get("time"),
                received_ns,
                values.get("devicelocation"),
            ]
            row.extend(values.get(field) for field in MEASUREMENT_FIELDS)
            row.append(sample.get("name"))
            writer.writerow(row)

    return {"status": "ok"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=args.http_port)
