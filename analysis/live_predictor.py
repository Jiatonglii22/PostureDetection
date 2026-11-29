"""Streaming posture predictor for the phone app's Bluetooth data.

Feed it samples as they arrive and ask for predictions:

    predictor = PosturePredictor.from_file("models/posture_live.joblib")
    predictor.start_calibration()          # wearer sits upright for 10 s
    for each brace sample:      predictor.add_brace(t_ms, {"ax_upper": ..., ...})
    for each headphone sample:  predictor.add_headphone(t_ms, {"pitch_rad": ..., ...})
    result = predictor.poll()               # a new prediction every hop_ms, else None

Both streams must use the same clock (the app's timestamp_ms), and each
stream must arrive in time order. The field names are the ones in the app's
recorded CSVs. The input and output formats are described in
docs/live_inference.md.

Each brace sample is paired with the nearest headphone sample within 15 ms,
exactly as standardize_data_files.py paired the training data, and features
come from features.summarize_window, the same function 04_extract_features.py
uses. 07_replay_check.py verifies that replayed recordings give the same
features as training.

Sitting or standing is tracked from transitions rather than decided window
by window, because the back sensors see almost the same tilt in both (see
transitions.py): the wearer starts seated (calibration is done sitting), a
detected rise of the head means they stood up, a drop that they sat down.
If no transition is seen but the activity model is very sure for
FALLBACK_SECONDS that the position is wrong, it switches anyway.
"""

from bisect import bisect_left
from collections import Counter, deque

import joblib
import numpy as np

import features
import transitions
from live_model import check_bundle

BRACE_FIELDS = [
    "ax_upper", "ay_upper", "az_upper", "gx_upper", "gy_upper", "gz_upper",
    "ax_lower", "ay_lower", "az_lower", "gx_lower", "gy_lower", "gz_lower",
]
LOWER_GYRO_INDEX = [BRACE_FIELDS.index(f) for f in transitions.LOWER_GYRO_FIELDS]

# Switch position without a detected transition only when the activity model
# has been this sure for this long. Per recording, the held-out average
# standing probability went up to 0.61 for seated postures and down to 0.19
# for standing ones, so the thresholds are well outside both.
FALLBACK_SECONDS = 30
FALLBACK_TO_STANDING = 0.85
FALLBACK_TO_SEATED = 0.10


def majority_vote(labels):
    """Most common label; a tie goes to the one seen most recently."""
    counts = Counter(labels)
    best = max(counts.values())
    for label in reversed(labels):
        if counts[label] == best:
            return label


class PosturePredictor:

    def __init__(self, bundle=None, sensor_columns=None, smoothing=3, hop_ms=500,
                 track_transitions=True):
        """bundle: from live_model.train_bundle. Without one, the predictor
        only computes features (used by the replay check).
        smoothing: how many recent predictions vote on the reported label
        (1 = no smoothing).
        track_transitions: decide sitting or standing from detected
        transitions (default). False: from the activity model window by
        window, as before; kept for comparison."""
        if bundle is not None:
            self.bundle = check_bundle(bundle)
            sensor_columns = bundle["sensor_columns"]
        else:
            self.bundle = None
        if sensor_columns is None:
            raise ValueError("Need a model bundle or a list of sensor columns")

        self.sensor_columns = list(sensor_columns)
        if self.sensor_columns[:len(BRACE_FIELDS)] != BRACE_FIELDS:
            raise ValueError("Sensor columns must start with the 12 brace channels")
        self.airpods_columns = self.sensor_columns[len(BRACE_FIELDS):]
        to_column = features.HEADPHONE_FIELDS
        self._headphone_fields = [
            next(field for field, column in to_column.items() if column == wanted)
            for wanted in self.airpods_columns
        ]
        self._gravity = np.array([c in features.GRAVITY_COLUMNS for c in self.airpods_columns])

        self.smoothing = smoothing
        self.hop_ms = hop_ms
        self.track_transitions = track_transitions
        self.reset()

    @classmethod
    def from_file(cls, path, **kwargs):
        return cls(joblib.load(path), **kwargs)

    def reset(self):
        """Forget all samples, the calibration and the smoothing history."""
        self._head_times = []
        self._head_values = []
        self._pending = deque()        # brace samples waiting for a headphone partner
        self._times = deque()          # paired samples, ms since the first one
        self._values = deque()
        self.origin_ms = None          # app time of the first paired sample
        self._latest_brace = None
        self.baseline = None
        self._calibrating = False
        self._calibration_start = None
        self._calibration_values = []
        self._history = deque(maxlen=self.smoothing)
        self._last_prediction_at = None
        # Sitting or standing
        self.position = "seated"
        self._height = transitions.HeightChangeDetector()
        self._pending_transitions = deque()   # (app time, +1 up / -1 down) awaiting the brace check
        self.transitions = []                 # every detection: app time, direction, accepted
        self._last_transition_ms = None
        self._standing_share = deque()        # (time, P(standing | not moving)) for the fallback
        self.fallback_switches = 0

    # ------------------------------------------------------------------
    # Input
    # ------------------------------------------------------------------

    def add_brace(self, time_ms, sample):
        """One brace sample: a mapping with the 12 BRACE_FIELDS."""
        time_ms = float(time_ms)
        self._latest_brace = time_ms
        self._pending.append((time_ms, np.array([sample[f] for f in BRACE_FIELDS], dtype=float)))
        # If the headphone stream stalls, brace samples older than any window
        # could use are dropped rather than kept forever
        while self._pending and self._pending[0][0] < time_ms - 2 * features.WINDOW_MS:
            self._pending.popleft()
        self._pair_ready()

    def add_headphone(self, time_ms, sample):
        """One headphone sample: a mapping with the app's field names
        (pitch_rad, roll_rad, rotation_x/y/z, user_acc_x/y/z, gravity_x/y/z
        in g)."""
        values = np.array([sample[f] for f in self._headphone_fields], dtype=float)
        values[self._gravity] *= features.GRAVITY_TO_MS2
        self._head_times.append(float(time_ms))
        self._head_values.append(values)
        direction = self._height.add(
            float(time_ms),
            [sample["gravity_x"], sample["gravity_y"], sample["gravity_z"]],
            [sample["user_acc_x"], sample["user_acc_y"], sample["user_acc_z"]],
        )
        if direction:
            self._pending_transitions.append((float(time_ms), direction))
        self._pair_ready()

    def add_paired(self, time_ms, values):
        """An already paired sample in sensor_columns order (for replaying
        data/combined files)."""
        self._append_paired(float(time_ms), np.asarray(values, dtype=float))

    def flush(self):
        """Pair the brace samples still waiting, with the headphone samples
        received so far. Call when a stream ends."""
        self._pair_ready(final=True)

    def _pair_ready(self, final=False):
        """Pair every waiting brace sample whose partner can no longer change:
        once a headphone sample more than the tolerance later has arrived, no
        future one can be nearer."""
        if not self._head_times:
            return
        tolerance = features.PAIRING_TOLERANCE_MS
        latest_head = self._head_times[-1]

        while self._pending and (final or self._pending[0][0] + tolerance <= latest_head):
            time_ms, brace = self._pending.popleft()
            i = bisect_left(self._head_times, time_ms)
            candidates = [j for j in (i - 1, i) if 0 <= j < len(self._head_times)]
            # Nearest; on a tie the earlier sample
            j = min(candidates, key=lambda k: (abs(self._head_times[k] - time_ms), k))
            if abs(self._head_times[j] - time_ms) <= tolerance:
                self._append_paired(time_ms, np.concatenate([brace, self._head_values[j]]))

        # Keep a few seconds of headphone history: over Bluetooth, brace
        # samples arrive in bursts and can reach the phone after headphone
        # samples later than them, and still need a partner from that time
        keep_from = latest_head - 2 * features.WINDOW_MS
        if self._pending:
            keep_from = min(keep_from, self._pending[0][0] - tolerance)
        cut = bisect_left(self._head_times, keep_from) - 1
        if cut > 200:
            del self._head_times[:cut]
            del self._head_values[:cut]
        self._check_transitions(final)

    def _append_paired(self, time_ms, values):
        if self.origin_ms is None:
            self.origin_ms = time_ms
        # Rounded to the microsecond so window edges don't depend on
        # floating-point noise in the clock offset
        relative = round(time_ms - self.origin_ms, 3)
        self._times.append(relative)
        self._values.append(values)
        while self._times and self._times[0] < relative - features.WINDOW_MS - 1000:
            self._times.popleft()
            self._values.popleft()

        if self._calibrating:
            if self._calibration_start is None:
                self._calibration_start = relative
            if relative - self._calibration_start < features.BASELINE_SECONDS * 1000:
                self._calibration_values.append(values)
            else:
                self.baseline = np.mean(self._calibration_values, axis=0)
                self._calibrating = False

    # ------------------------------------------------------------------
    # Sitting or standing
    # ------------------------------------------------------------------

    def _check_transitions(self, final=False):
        """Accept or reject detected head rises and drops once the brace
        samples up to that moment have been paired."""
        while self._pending_transitions and self._times:
            time_ms, direction = self._pending_transitions[0]
            relative = time_ms - self.origin_ms
            if self._times[-1] < relative and not final:
                return  # brace data for that moment hasn't arrived yet
            self._pending_transitions.popleft()
            gyro = [v[LOWER_GYRO_INDEX] for v in self._values]
            moved = transitions.back_moved(self._times, gyro, relative)
            new_position = "standing" if direction > 0 else "seated"
            held_off = (self._last_transition_ms is not None
                        and time_ms - self._last_transition_ms < transitions.HOLD_OFF_S * 1000)
            accepted = moved and new_position != self.position and not held_off
            self.transitions.append({"time_ms": time_ms, "direction": direction,
                                     "back_moved": moved, "accepted": accepted})
            if accepted:
                self.position = new_position
                self._last_transition_ms = time_ms
                self._standing_share.clear()

    def _fallback(self, now, activity_probabilities):
        """Switch position without a transition if the activity model has
        been very sure for FALLBACK_SECONDS that it's wrong."""
        seated = activity_probabilities.get("seated", 0.0)
        standing = activity_probabilities.get("standing", 0.0)
        if seated + standing == 0:
            return
        self._standing_share.append((now, standing / (seated + standing)))
        while self._standing_share[0][0] < now - FALLBACK_SECONDS * 1000:
            self._standing_share.popleft()
        if self._standing_share[-1][0] - self._standing_share[0][0] < 0.9 * FALLBACK_SECONDS * 1000:
            return
        share = np.mean([s for _, s in self._standing_share])
        if (self.position == "seated" and share > FALLBACK_TO_STANDING) or (
                self.position == "standing" and share < FALLBACK_TO_SEATED):
            self.position = "standing" if self.position == "seated" else "seated"
            self._standing_share.clear()
            self.fallback_switches += 1

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def start_calibration(self):
        """Average the next BASELINE_SECONDS of paired samples as the
        wearer's upright baseline. They should sit upright meanwhile."""
        self._calibrating = True
        self._calibration_start = None
        self._calibration_values = []
        self.baseline = None
        self._history.clear()

    def calibration_progress(self):
        if self.baseline is not None:
            return 1.0
        if not self._calibrating or self._calibration_start is None or not self._times:
            return 0.0
        elapsed = self._times[-1] - self._calibration_start
        return min(1.0, elapsed / (features.BASELINE_SECONDS * 1000))

    # ------------------------------------------------------------------
    # Features and predictions
    # ------------------------------------------------------------------

    def window_features(self, start_ms, end_ms):
        """Feature vector (means then stds) for paired samples in
        [start_ms, end_ms), in ms since the first paired sample; None if the
        window doesn't meet the coverage rules."""
        times = np.fromiter(self._times, dtype=float)
        inside = (times >= start_ms) & (times < end_ms)
        if not inside.any():
            return None
        values = np.array([v for v, keep in zip(self._values, inside) if keep])
        summary = features.summarize_window(times[inside], values, start_ms, end_ms)
        if summary is None:
            return None
        return np.concatenate(summary)

    def latest_window_features(self):
        """Features for the 2 seconds up to the newest paired sample."""
        if not self._times:
            return None
        end = self._times[-1] + 0.001
        return self.window_features(end - features.WINDOW_MS, end)

    def calibrated(self, feature_vector):
        """Subtract the upright baseline from the mean features."""
        out = feature_vector.copy()
        out[: len(self.sensor_columns)] -= self.baseline
        return out

    def poll(self):
        """A new prediction once hop_ms has passed since the last one
        (in sample time), otherwise None."""
        if not self._times:
            return None
        now = self._times[-1]
        if self._last_prediction_at is not None and now - self._last_prediction_at < self.hop_ms:
            return None
        self._last_prediction_at = now
        return self.predict()

    def predict(self):
        """Classify the 2 seconds up to the newest paired sample."""
        if self.bundle is None:
            raise RuntimeError("No model loaded: this predictor only computes features")

        result = {
            "time_ms": None if not self._times else self.origin_ms + self._times[-1],
            "status": "ok",
            "label": None,
            "raw_label": None,
            "activity": None,
            "activity_confidence": None,
            "posture": None,
            "posture_confidence": None,
            "position": self.position if self.track_transitions else None,
            "calibration_progress": round(self.calibration_progress(), 3),
        }

        feature_vector = self.latest_window_features()
        if feature_vector is None:
            # Not enough recent data: start smoothing again afterwards
            self._history.clear()
            result["status"] = "insufficient_data"
            return result

        model = self.bundle["activity_model"]
        probabilities = dict(zip(model.classes_, model.predict_proba(feature_vector.reshape(1, -1))[0]))
        best = max(probabilities, key=probabilities.get)
        activity = (str(best), round(float(probabilities[best]), 3))
        if self.track_transitions and best != "moving":
            # Sitting or standing comes from the tracked position
            self._fallback(self._times[-1], probabilities)
            result["position"] = self.position
            activity = (self.position, round(float(probabilities.get(self.position, 0.0)), 3))
        result["activity"], result["activity_confidence"] = activity

        if activity[0] != "seated":
            raw = activity[0]
        elif self.baseline is None:
            raw = "seated"
            result["status"] = "calibrating" if self._calibrating else "needs_calibration"
        else:
            posture = self._classify(self.bundle["posture_model"], self.calibrated(feature_vector))
            result["posture"], result["posture_confidence"] = posture
            raw = posture[0]

        self._history.append(raw)
        result["raw_label"] = raw
        result["label"] = majority_vote(list(self._history))
        return result

    @staticmethod
    def _classify(model, feature_vector):
        probabilities = model.predict_proba(feature_vector.reshape(1, -1))[0]
        best = int(np.argmax(probabilities))
        return str(model.classes_[best]), round(float(probabilities[best]), 3)
