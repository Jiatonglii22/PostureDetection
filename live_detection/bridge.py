"""Connect the phone's sensor stream to the posture predictor.

The phone app sends its samples here over HTTP; this module feeds them to
analysis/live_predictor.py and keeps the latest result and a short history
for the Streamlit app (app.py) to show.

    phone app  --POST /samples-->  receiver (FastAPI, background thread)
                                        |
                                   LiveSession  (one PosturePredictor)
                                        |
                          app.py reads session.snapshot() every second

Protocol (all JSON, port RECEIVER_PORT):

    POST /samples     a list of samples, in the order the phone received them:
        [{"stream": "brace", "timestamp_ms": 1234.5,
          "ax_upper": ..., ..., "gz_lower": ...},
         {"stream": "headphone", "timestamp_ms": 1240.1,
          "pitch_rad": ..., "roll_rad": ..., "rotation_x": ..., ...,
          "gravity_x": ..., "user_acc_x": ..., ...},
         ...]
        Field names and units are the ones in the app's recorded CSVs
        (data/P07_Data/...): see docs/live_inference.md, "Input format".
        Both streams must use the same clock (the app's timestamp_ms).
        Sending a batch every 100-200 ms is plenty.
    POST /calibrate   start the 10 s upright calibration
    POST /reset       forget everything (new wearer or new session)
    GET  /status      the same snapshot the app shows
    GET  /history     every result of the last 15 minutes

Test without the phone: live_detection/replay_phone.py streams a recorded
session to the receiver in real time.
"""

import socket
import sys
import threading
import time
from collections import deque
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

from live_predictor import PosturePredictor  # noqa: E402

MODEL_PATH = ROOT / "models" / "posture_live.joblib"
RECEIVER_PORT = 8765

# Labels that count toward the posture alert. Forward lean isn't included,
# as in the original app; add it here if the team decides it should be.
BAD_LABELS = {"slouch", "tech_neck"}
# Alert when the reported label was bad for at least ALERT_SHARE of the last
# ALERT_WINDOW_S seconds. A share rather than an unbroken stretch, because
# the label still flickers (about 6 changes a minute in testing, most of
# them errors), and every flicker would restart a strict timer.
ALERT_WINDOW_S = 30
ALERT_SHARE = 0.75
# A stream counts as disconnected after this long without a sample
STALE_S = 2.0
HISTORY_S = 15 * 60

BRACE_STREAMS = {"brace"}
HEADPHONE_STREAMS = {"headphone", "head"}


class LiveSession:
    """One wearer's live session: a PosturePredictor that is safe to feed
    from the receiver thread and read from the app."""

    def __init__(self, model_path=MODEL_PATH, smoothing=3):
        self._predictor = PosturePredictor.from_file(model_path, smoothing=smoothing)
        self._lock = threading.Lock()
        self.reset()

    def reset(self):
        with self._lock:
            self._predictor.reset()
            self._latest = None
            self._history = deque()         # (wall time, result)
            self._last_sample = {"brace": None, "headphone": None}   # wall time
            self._sample_counts = {"brace": 0, "headphone": 0}
            self._rejected = 0
            self._last_error = None

    def start_calibration(self):
        with self._lock:
            self._predictor.start_calibration()

    def add_samples(self, samples):
        """Feed a batch of samples (see the protocol above). Returns how many
        were accepted; malformed ones are counted and skipped."""
        accepted = 0
        with self._lock:
            for sample in samples:
                try:
                    stream = sample["stream"]
                    time_ms = float(sample["timestamp_ms"])
                    if stream in BRACE_STREAMS:
                        self._predictor.add_brace(time_ms, sample)
                        stream = "brace"
                    elif stream in HEADPHONE_STREAMS:
                        self._predictor.add_headphone(time_ms, sample)
                        stream = "headphone"
                    else:
                        raise ValueError(f"unknown stream {stream!r}")
                except (KeyError, TypeError, ValueError) as error:
                    self._rejected += 1
                    self._last_error = f"{type(error).__name__}: {error}"
                    continue
                accepted += 1
                now = time.time()
                self._last_sample[stream] = now
                self._sample_counts[stream] += 1
                # Predict every 0.5 s of sample time, exactly as tested
                result = self._predictor.poll()
                if result is not None:
                    self._latest = result
                    self._history.append((now, result))
            while self._history and self._history[0][0] < time.time() - HISTORY_S:
                self._history.popleft()
        return accepted

    def snapshot(self):
        """Everything the app shows, as one dictionary."""
        with self._lock:
            now = time.time()
            connected = {
                stream: last is not None and now - last < STALE_S
                for stream, last in self._last_sample.items()
            }
            latest = dict(self._latest) if self._latest else None
            # The alert window is in sample time, so a sped-up replay behaves
            # the same as live
            timed = [r for _, r in self._history if r["time_ms"] is not None]
            newest = timed[-1]["time_ms"] if timed else None
            recent = [r for r in timed if r["time_ms"] >= newest - ALERT_WINDOW_S * 1000]
            covered = bool(timed) and newest - timed[0]["time_ms"] >= ALERT_WINDOW_S * 1000
            labelled = [r["label"] for r in recent if r["label"] is not None]
            bad_share = (sum(label in BAD_LABELS for label in labelled) / len(labelled)
                         if labelled else 0.0)
            return {
                "connected": connected,
                "receiving": any(connected.values()),
                "sample_counts": dict(self._sample_counts),
                "rejected_samples": self._rejected,
                "last_error": self._last_error,
                "result": latest,
                "calibrated": self._predictor.baseline is not None,
                "calibrating": self._predictor._calibrating,
                "calibration_progress": self._predictor.calibration_progress(),
                "bad_share": bad_share,
                # Only alert once there's a full window of predictions to judge
                "alert": covered and bool(labelled) and bad_share >= ALERT_SHARE,
            }

    def history_rows(self):
        """Every result kept, oldest first, for saving as CSV."""
        with self._lock:
            return [
                {
                    "wall_time": round(t, 3),
                    "time_ms": r["time_ms"],
                    "status": r["status"],
                    "label": r["label"],
                    "raw_label": r["raw_label"],
                    "activity": r["activity"],
                    "position": r["position"],
                    "posture_confidence": r["posture_confidence"],
                }
                for t, r in self._history
            ]


# ----------------------------------------------------------------------
# Receiver
# ----------------------------------------------------------------------

def create_receiver(session):
    from fastapi import FastAPI, HTTPException, Request

    api = FastAPI(title="Posture live receiver")

    @api.post("/samples")
    async def samples(request: Request):
        payload = await request.json()
        if isinstance(payload, dict):
            payload = payload.get("samples")
        if not isinstance(payload, list):
            raise HTTPException(400, "Send a JSON list of samples (or {\"samples\": [...]})")
        accepted = session.add_samples(payload)
        return {"accepted": accepted, "rejected": len(payload) - accepted}

    @api.post("/calibrate")
    def calibrate():
        session.start_calibration()
        return {"ok": True}

    @api.post("/reset")
    def reset():
        session.reset()
        return {"ok": True}

    @api.get("/status")
    def status():
        return session.snapshot()

    @api.get("/history")
    def history():
        return session.history_rows()

    return api


def port_in_use(port, host="127.0.0.1"):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        return probe.connect_ex((host, port)) == 0


def start_receiver(session, host="0.0.0.0", port=RECEIVER_PORT):
    """Run the receiver in a background thread. Returns the uvicorn server,
    or raises if the port is already taken (another app instance running)."""
    import uvicorn

    if port_in_use(port):
        raise RuntimeError(f"Port {port} is already in use: is another copy of the app running?")
    server = uvicorn.Server(uvicorn.Config(create_receiver(session), host=host, port=port,
                                           log_level="warning"))
    thread = threading.Thread(target=server.run, name="posture-receiver", daemon=True)
    thread.start()
    for _ in range(50):
        if server.started:
            break
        time.sleep(0.1)
    return server


if __name__ == "__main__":
    # Receiver only, without the app: python live_detection/bridge.py
    session = LiveSession()
    start_receiver(session)
    print(f"Receiving on port {RECEIVER_PORT}. Ctrl+C to stop.")
    try:
        while True:
            time.sleep(2)
            snap = session.snapshot()
            result = snap["result"] or {}
            print(f"{snap['sample_counts']}  {result.get('status')}  {result.get('label')}  "
                  f"bad {snap['bad_share']:.0%}  alert {snap['alert']}")
    except KeyboardInterrupt:
        pass
