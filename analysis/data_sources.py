"""Where recordings live and which columns each data source provides.

Two sources:
    combined    data/combined/            brace + AirPods, synchronized (current format)
    brace_only  data/raw_imu_brace_only/  brace only (recordings made before the AirPods)

Every file is named P01_s1_seated_upright.csv (participant_session_posture).
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

SOURCES = {
    "combined": ROOT / "data" / "combined",
    "brace_only": ROOT / "data" / "raw_imu_brace_only",
}
DEFAULT_SOURCE = "combined"

BRACE_COLUMNS = [
    "ax_upper", "ay_upper", "az_upper",
    "gx_upper", "gy_upper", "gz_upper",
    "ax_lower", "ay_lower", "az_lower",
    "gx_lower", "gy_lower", "gz_lower",
]

# AirPods channels used as features. Left out on purpose:
#   yaw and the quaternion: heading is measured from wherever the head pointed
#   when the phone started recording, so it changes meaning between recordings.
# Units (from Sensor Logger): pitch/roll rad, rotationRate rad/s,
# acceleration and gravity m/s^2.
AIRPODS_COLUMNS = [
    "airpods_pitch", "airpods_roll",
    "airpods_rotationRateX", "airpods_rotationRateY", "airpods_rotationRateZ",
    "airpods_accelerationX", "airpods_accelerationY", "airpods_accelerationZ",
    "airpods_gravityX", "airpods_gravityY", "airpods_gravityZ",
]

SENSOR_COLUMNS = {
    "combined": BRACE_COLUMNS + AIRPODS_COLUMNS,
    "brace_only": BRACE_COLUMNS,
}


def add_source_argument(parser):
    parser.add_argument(
        "--source",
        choices=list(SOURCES),
        default=DEFAULT_SOURCE,
        help="combined: brace + AirPods (default). brace_only: older brace-only recordings.",
    )


def parse_filename(file_path):
    """P01_s1_seated_upright.csv -> ("P01", "s1", "seated_upright")."""
    parts = Path(file_path).stem.split("_", 2)
    if len(parts) != 3:
        raise ValueError(f"Unexpected filename format: {Path(file_path).name}")
    return tuple(parts)
