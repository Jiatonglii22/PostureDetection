import uvicorn 
import csv
import time
import argparse 
from pathlib import Path
from fastapi import FastAPI  
from contextlib import asynccontextmanager 
from recorder_controller import handle_sensor_logger_session, finalize_recording 

PORT = "/dev/cu.usbmodem1101"

parser = argparse.ArgumentParser(description="Record Airpods IMU data to CSV")
parser.add_argument("--output", default="airpods_data.csv", help="Name of the output CSV file")
parser.add_argument("--port", default=PORT)
args = parser.parse_args() 

PORT = args.port
OUTPUT = Path("data/raw_airpods/") / args.output 
OUTPUT.parent.mkdir(parents=True, exist_ok=True) 

MEASUREMENT_FIELDS = [
    "pitch", "roll", "yaw",
    "rotationRateX", "rotationRateY", "rotationRateZ",
    "quaternionW", "quaternionX", "quaternionY", "quaternionZ",
    "accelerationX", "accelerationY", "accelerationZ",
    "gravityX", "gravityY", "gravityZ"
]

HEADER = [
    "session_id",
    "message_id",
    "sensor_timestamp_ns",
    "host_received_ns",
    "devicelocation"
] + MEASUREMENT_FIELDS + ["sensor_type"]

@asynccontextmanager 
async def lifespan(app): 
    print("AirPods receiver is ready.")

    yield  # FastAPI handles incoming HTTP requests here

    # runs when the receiver shuts down gracefully
    print("AirPods receiver stopped.")
    print("Synchronizing recordings...")

    finalize_recording(OUTPUT)

app = FastAPI()

@app.post("/airpods")
async def receive_airpods(data: dict):
    handle_sensor_logger_session(data.get("sessionId"), OUTPUT.name, PORT) # start ARDUINO recording 

    received_ns = time.time_ns()

    # save the original data without making assumptions about the fields available for headphone motion 
    with OUTPUT.open("a", newline="") as f:
        writer = csv.writer(f)

        if f.tell() == 0:
            writer.writerow(HEADER)

        for sample in data.get("payload", []):
            if sample.get("name") != "headphone": 
                continue 

            values = sample.get("values", {}) 

            row = [
                data.get("sessionId"),
                data.get("messageId"),
                sample.get("time"),
                received_ns, 
                values.get("devicelocation")
            ]

            row.extend(
                values.get(field) for field in MEASUREMENT_FIELDS
            )

            row.append(sample.get("name"))
            writer.writerow(row)

    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)