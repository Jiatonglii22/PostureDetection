
"""
Connect the iPhone sensor stream to the live posture predictor.

Architecture:

    iPhone PostureTrack app
            |
            | WebSocket: /sensor
            | Port 8000
            v
       bridge.py
            |
       LiveSession
            |
       PosturePredictor
            |
       Streamlit app.py

The same LiveSession is used by the WebSocket receiver and Streamlit.

Supported endpoints:

    WebSocket /sensor    Receive live iPhone sensor samples
    POST      /samples   Receive batches of sensor samples
    POST      /calibrate Start upright calibration
    POST      /reset     Reset the current session
    GET       /status    Get current sensor/prediction status
    GET       /history   Get prediction history

The iPhone sends messages in this format:

    {
        "type": "brace",
        "time_ms": 1234.5,
        "sample": {
            "upper_ax": 0.1,
            "upper_ay": 0.2,
            ...
        }
    }

or:

    {
        "type": "headphone",
        "time_ms": 1240.1,
        "sample": {
            "pitch": 0.1,
            "roll": 0.2,
            "yaw": 0.3,
            ...
        }
    }
"""

import json
import socket
import sys
import threading
import time

from collections import deque
from pathlib import Path


# ============================================================
# PATHS AND CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "analysis"))

from live_predictor import PosturePredictor


MODEL_PATH = ROOT / "models" / "posture_live.joblib"

# Must match PhoneDataTransmitter.swift.
RECEIVER_PORT = 8000

# Labels that count toward the posture alert.
BAD_LABELS = {"slouch", "tech_neck"}

# Alert when bad posture occupies at least 75% of the last 30 seconds.
ALERT_WINDOW_S = 30
ALERT_SHARE = 0.75

# A stream is disconnected after this long without a sample.
STALE_S = 2.0

# Keep the last 15 minutes of prediction history.
HISTORY_S = 15 * 60

BRACE_STREAMS = {"brace"}
HEADPHONE_STREAMS = {"headphone", "head"}


# ============================================================
# MODEL VALIDATION
# ============================================================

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
    Convert the iPhone XIAO field names into the field names
    expected by PosturePredictor.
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
    Convert the iPhone AirPods field names into the field names
    expected by PosturePredictor.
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
# LIVE SESSION
# ============================================================

class LiveSession:
    """
    One wearer's live session.

    The receiver feeds samples into this object.
    Streamlit reads predictions from this same object.

    A lock protects the predictor and history because the
    receiver runs in a background server thread.
    """

    def __init__(self, model_path=MODEL_PATH, smoothing=3):

        self._predictor = PosturePredictor.from_file(
            model_path,
            smoothing=smoothing
        )

        self._lock = threading.Lock()

        self.reset()

    # --------------------------------------------------------
    # Reset
    # --------------------------------------------------------

    def reset(self):

        with self._lock:

            self._predictor.reset()

            self._latest = None

            self._history = deque()

            self._last_sample = {
                "brace": None,
                "headphone": None
            }

            self._sample_counts = {
                "brace": 0,
                "headphone": 0
            }

            self._rejected = 0
            self._last_error = None

    # --------------------------------------------------------
    # Calibration
    # --------------------------------------------------------

    def start_calibration(self):

        with self._lock:

            self._predictor.start_calibration()

    # --------------------------------------------------------
    # Add Samples
    # --------------------------------------------------------

    def add_samples(self, samples):
        """
        Feed a batch of sensor samples into the predictor.

        Expected format:

            {
                "stream": "brace",
                "timestamp_ms": 1234.5,
                ...
            }

        Returns the number of accepted samples.
        """

        accepted = 0

        with self._lock:

            for sample in samples:

                try:

                    stream = sample["stream"]

                    time_ms = float(sample["timestamp_ms"])

                    if stream in BRACE_STREAMS:

                        self._predictor.add_brace(
                            time_ms,
                            sample
                        )

                        stream = "brace"

                    elif stream in HEADPHONE_STREAMS:

                        self._predictor.add_headphone(
                            time_ms,
                            sample
                        )

                        stream = "headphone"

                    else:

                        raise ValueError(
                            f"Unknown stream: {stream!r}"
                        )

                except (KeyError, TypeError, ValueError) as error:

                    self._rejected += 1

                    self._last_error = (
                        f"{type(error).__name__}: {error}"
                    )

                    continue

                accepted += 1

                now = time.time()

                self._last_sample[stream] = now

                self._sample_counts[stream] += 1

                # Run prediction when enough paired sensor data exists.
                result = self._predictor.poll()

                if result is not None:

                    self._latest = result

                    self._history.append((now, result))

            # Remove history older than 15 minutes.
            cutoff = time.time() - HISTORY_S

            while (
                self._history
                and self._history[0][0] < cutoff
            ):

                self._history.popleft()

        return accepted

    # --------------------------------------------------------
    # Snapshot
    # --------------------------------------------------------

    def snapshot(self):
        """
        Return everything the Streamlit interface needs.
        """

        with self._lock:

            now = time.time()

            connected = {

                stream: (
                    last is not None
                    and now - last < STALE_S
                )

                for stream, last in self._last_sample.items()
            }

            latest = (
                dict(self._latest)
                if self._latest
                else None
            )

            # Calculate the recent bad-posture share.
            timed = [
                result
                for _, result in self._history
                if result["time_ms"] is not None
            ]

            newest = (
                timed[-1]["time_ms"]
                if timed
                else None
            )

            recent = [

                result
                for result in timed

                if result["time_ms"]
                >= newest - ALERT_WINDOW_S * 1000

            ] if newest is not None else []

            covered = (
                bool(timed)
                and newest - timed[0]["time_ms"]
                >= ALERT_WINDOW_S * 1000
            )

            labelled = [
                result["label"]
                for result in recent
                if result["label"] is not None
            ]

            bad_share = (

                sum(
                    label in BAD_LABELS
                    for label in labelled
                ) / len(labelled)

                if labelled
                else 0.0
            )

            return {

                "connected": connected,

                "receiving": any(connected.values()),

                "sample_counts": dict(self._sample_counts),

                "rejected_samples": self._rejected,

                "last_error": self._last_error,

                "result": latest,

                "calibrated": (
                    self._predictor.baseline is not None
                ),

                "calibrating": (
                    self._predictor._calibrating
                ),

                "calibration_progress": (
                    self._predictor.calibration_progress()
                ),

                "bad_share": bad_share,

                "alert": (
                    covered
                    and bool(labelled)
                    and bad_share >= ALERT_SHARE
                ),
            }

    # --------------------------------------------------------
    # Prediction History
    # --------------------------------------------------------

    def history_rows(self):
        """
        Return prediction history for CSV export.
        """

        with self._lock:

            return [

                {
                    "wall_time": round(timestamp, 3),

                    "time_ms": result["time_ms"],

                    "status": result["status"],

                    "label": result["label"],

                    "raw_label": result["raw_label"],

                    "activity": result["activity"],

                    "position": result["position"],

                    "posture_confidence": (
                        result["posture_confidence"]
                    ),
                }

                for timestamp, result in self._history
            ]


# ============================================================
# FASTAPI RECEIVER
# ============================================================

def create_receiver(session):

    from fastapi import (
        FastAPI,
        HTTPException,
        Request,
        WebSocket,
        WebSocketDisconnect
    )

    api = FastAPI(
        title="Posture Live Receiver"
    )

    # --------------------------------------------------------
    # Health Check
    # --------------------------------------------------------

    @api.get("/")
    def home():

        return {
            "status": "Posture Detection receiver running",
            "model": MODEL_PATH.name,
            "port": RECEIVER_PORT
        }

    # --------------------------------------------------------
    # WebSocket: iPhone Sensor Stream
    # --------------------------------------------------------

    @api.websocket("/sensor")
    async def sensor_stream(websocket: WebSocket):

        await websocket.accept()

        print(
            "\niPhone connected to Streamlit receiver!",
            flush=True
        )

        brace_count = 0
        headphone_count = 0

        try:

            while True:

                message = await websocket.receive_text()

                data = json.loads(message)

                sensor_type = data.get("type")

                time_ms = float(data["time_ms"])

                raw_sample = data["sample"]

                # --------------------------------------------
                # XIAO / BRACE
                # --------------------------------------------

                if sensor_type == "brace":

                    sample = map_brace_sample(raw_sample)

                    stream = "brace"

                    brace_count += 1

                # --------------------------------------------
                # AIRPODS / HEADPHONE
                # --------------------------------------------

                elif sensor_type == "headphone":

                    sample = map_headphone_sample(raw_sample)

                    stream = "headphone"

                    headphone_count += 1

                else:

                    print(
                        f"Unknown sensor type: {sensor_type}",
                        flush=True
                    )

                    continue

                # --------------------------------------------
                # PASS INTO THE SHARED LIVE SESSION
                # --------------------------------------------

                accepted = session.add_samples([

                    {
                        "stream": stream,
                        "timestamp_ms": time_ms,
                        **sample
                    }

                ])

                if accepted == 0:

                    print(
                        f"Rejected {sensor_type} sample: "
                        f"{session.snapshot()['last_error']}",
                        flush=True
                    )

                # --------------------------------------------
                # PERIODIC SENSOR COUNTS
                # --------------------------------------------

                total = brace_count + headphone_count

                if total % 250 == 0:

                    print(
                        f"[SAMPLES] "
                        f"XIAO: {brace_count} | "
                        f"AirPods: {headphone_count}",
                        flush=True
                    )

        except WebSocketDisconnect:

            print(
                "\niPhone disconnected from Streamlit receiver.",
                flush=True
            )

            print(
                f"Total XIAO samples: {brace_count}",
                flush=True
            )

            print(
                f"Total AirPods samples: {headphone_count}",
                flush=True
            )

        except Exception as error:

            print(
                f"\nWebSocket receiver error: {error}",
                flush=True
            )

            raise

    # --------------------------------------------------------
    # HTTP: Batch Sensor Samples
    # --------------------------------------------------------

    @api.post("/samples")
    async def samples(request: Request):

        payload = await request.json()

        if isinstance(payload, dict):

            payload = payload.get("samples")

        if not isinstance(payload, list):

            raise HTTPException(
                400,
                'Send a JSON list of samples or {"samples": [...]}'
            )

        accepted = session.add_samples(payload)

        return {

            "accepted": accepted,

            "rejected": len(payload) - accepted
        }

    # --------------------------------------------------------
    # HTTP: Calibration
    # --------------------------------------------------------

    @api.post("/calibrate")
    def calibrate():

        session.start_calibration()

        return {"ok": True}

    # --------------------------------------------------------
    # HTTP: Reset
    # --------------------------------------------------------

    @api.post("/reset")
    def reset():

        session.reset()

        return {"ok": True}

    # --------------------------------------------------------
    # HTTP: Status
    # --------------------------------------------------------

    @api.get("/status")
    def status():

        return session.snapshot()

    # --------------------------------------------------------
    # HTTP: History
    # --------------------------------------------------------

    @api.get("/history")
    def history():

        return session.history_rows()

    return api


# ============================================================
# PORT CHECK
# ============================================================

def port_in_use(port, host="127.0.0.1"):

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:

        return probe.connect_ex((host, port)) == 0


# ============================================================
# START BACKGROUND RECEIVER
# ============================================================

def start_receiver(
    session,
    host="0.0.0.0",
    port=RECEIVER_PORT
):
    """
    Start FastAPI/Uvicorn in a background thread.

    Streamlit calls this function when initializing LiveSession.
    """

    import uvicorn

    if port_in_use(port):

        raise RuntimeError(
            f"Port {port} is already in use. "
            "Stop the old phone_receiver.py or another app instance."
        )

    server = uvicorn.Server(

        uvicorn.Config(

            create_receiver(session),

            host=host,

            port=port,

            log_level="warning"
        )
    )

    thread = threading.Thread(

        target=server.run,

        name="posture-receiver",

        daemon=True
    )

    thread.start()

    # Wait for the server to start.
    for _ in range(50):

        if server.started:
            break

        time.sleep(0.1)

    if not server.started:

        raise RuntimeError(
            f"Could not start receiver on port {port}."
        )

    print(
        f"Posture receiver started on port {port}.",
        flush=True
    )

    return server


# ============================================================
# STANDALONE RECEIVER TEST
# ============================================================

if __name__ == "__main__":

    session = LiveSession()

    start_receiver(session)

    print(
        f"Receiving on port {RECEIVER_PORT}. Ctrl+C to stop.",
        flush=True
    )

    try:

        while True:

            time.sleep(2)

            snap = session.snapshot()

            result = snap["result"] or {}

            print(

                f"{snap['sample_counts']}  "

                f"{result.get('status')}  "

                f"{result.get('label')}  "

                f"bad {snap['bad_share']:.0%}  "

                f"alert {snap['alert']}",

                flush=True
            )

    except KeyboardInterrupt:

        print("\nReceiver stopped.", flush=True)
