
import json
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect

from live_predictor import PosturePredictor


# ============================================================
# CONFIGURATION
# ============================================================

# phone_receiver.py is inside analysis/
ANALYSIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = ANALYSIS_DIR.parent

MODEL_PATH = PROJECT_ROOT / "models" / "posture_live.joblib"

app = FastAPI()

# Load the trained model once when the server starts.
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Model not found: {MODEL_PATH}\n"
        "Check that posture_live.joblib exists in the models folder."
    )


# ============================================================
# SENSOR FIELD MAPPING
# ============================================================

def map_brace_sample(sample):
    """
    Convert the iPhone transmitter's field names
    into the field names expected by PosturePredictor.
    """

    return {
        "ax_upper": sample["upper_ax"],
        "ay_upper": sample["upper_ay"],
        "az_upper": sample["upper_az"],

        "gx_upper": sample["upper_gx"],
        "gy_upper": sample["upper_gy"],
        "gz_upper": sample["upper_gz"],

        "ax_lower": sample["lower_ax"],
        "ay_lower": sample["lower_ay"],
        "az_lower": sample["lower_az"],

        "gx_lower": sample["lower_gx"],
        "gy_lower": sample["lower_gy"],
        "gz_lower": sample["lower_gz"],
    }


def map_headphone_sample(sample):
    """
    Convert the iPhone transmitter's AirPods field names
    into the field names expected by PosturePredictor.
    """

    return {
        "pitch_rad": sample["pitch"],
        "roll_rad": sample["roll"],
        "yaw_rad": sample["yaw"],

        "rotation_x": sample["rotation_x"],
        "rotation_y": sample["rotation_y"],
        "rotation_z": sample["rotation_z"],

        "gravity_x": sample["gravity_x"],
        "gravity_y": sample["gravity_y"],
        "gravity_z": sample["gravity_z"],

        "user_acc_x": sample["user_acc_x"],
        "user_acc_y": sample["user_acc_y"],
        "user_acc_z": sample["user_acc_z"],
    }


# ============================================================
# PREDICTION DISPLAY
# ============================================================

def display_prediction(result):
    """
    Print the latest prediction in the Mac terminal.
    """

    if result is None:
        return

    status = result["status"]

    # Ignore windows without enough paired sensor data.
    if status == "insufficient_data":
        return

    if status in ("calibrating", "needs_calibration"):
        progress = result["calibration_progress"] * 100

        print(
            f"[CALIBRATION] {progress:.0f}% complete",
            flush=True
        )

        return

    print("\n" + "=" * 55)

    print(
        f"Time: {result['time_ms']:.1f} ms"
        if result["time_ms"] is not None
        else "Time: unavailable"
    )

    print(f"Prediction: {result['label']}")
    print(f"Activity: {result['activity']}")
    print(f"Activity confidence: {result['activity_confidence']}")

    if result["posture"] is not None:
        print(f"Posture: {result['posture']}")
        print(
            f"Posture confidence: {result['posture_confidence']}"
        )

    if result["position"] is not None:
        print(f"Position: {result['position']}")

    print("=" * 55, flush=True)


# ============================================================
# HEALTH CHECK
# ============================================================

@app.get("/")
def home():
    return {
        "status": "Posture Detection receiver running",
        "model": MODEL_PATH.name
    }


# ============================================================
# WEBSOCKET SENSOR STREAM
# ============================================================

@app.websocket("/sensor")
async def sensor_stream(websocket: WebSocket):

    await websocket.accept()

    print("\niPhone connected!", flush=True)

    # Create a fresh predictor for this recording connection.
    predictor = PosturePredictor.from_file(str(MODEL_PATH))

    # Calibration starts with the first paired sensor samples.
    # The wearer should sit upright during calibration.
    predictor.start_calibration()

    brace_count = 0
    headphone_count = 0

    try:

        while True:

            message = await websocket.receive_text()
            data = json.loads(message)

            sensor_type = data.get("type")
            time_ms = float(data["time_ms"])
            sample = data["sample"]

            # ------------------------------------------------
            # XIAO / BRACE DATA
            # ------------------------------------------------

            if sensor_type == "brace":

                brace_sample = map_brace_sample(sample)

                predictor.add_brace(
                    time_ms,
                    brace_sample
                )

                brace_count += 1

            # ------------------------------------------------
            # AIRPODS / HEADPHONE DATA
            # ------------------------------------------------

            elif sensor_type == "headphone":

                headphone_sample = map_headphone_sample(sample)

                predictor.add_headphone(
                    time_ms,
                    headphone_sample
                )

                headphone_count += 1

            else:

                print(
                    f"Unknown sensor type: {sensor_type}",
                    flush=True
                )

                continue

            # ------------------------------------------------
            # LIVE PREDICTION
            # ------------------------------------------------

            result = predictor.poll()

            if result is not None:
                display_prediction(result)

            # Periodic sensor count display.
            if (brace_count + headphone_count) % 250 == 0:

                print(
                    f"[SAMPLES] XIAO: {brace_count} | "
                    f"AirPods: {headphone_count}",
                    flush=True
                )

    except WebSocketDisconnect:

        print("\niPhone disconnected.", flush=True)

        print(
            f"Total XIAO samples: {brace_count}",
            flush=True
        )

        print(
            f"Total AirPods samples: {headphone_count}",
            flush=True
        )

        predictor.flush()

    except Exception as error:

        print(
            f"\nReceiver error: {error}",
            flush=True
        )

        raise
