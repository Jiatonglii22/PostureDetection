"""Convert participant-grouped Bluetooth recordings to the legacy combined schema.

Example:
    python convert_bluetooth_recordings.py data/combined
The original files are never modified. Output files have the same posture filenames
as the legacy data/combined folder. Missing source fields remain blank (NaN).
"""
import argparse
from pathlib import Path
import pandas as pd

# all fields in original combined CSV, in the same order.
OLD_COLUMNS = [
    'timestamp_ms', 'ax_upper', 'ay_upper', 'az_upper', 'gx_upper', 'gy_upper',
    'gz_upper', 'ax_lower', 'ay_lower', 'az_lower', 'gx_lower', 'gy_lower',
    'gz_lower', 'host_timestamp_ns', 'host_monotonic_ns', 'aligned_timestamp_ns',
    'airpods_session_id', 'airpods_message_id', 'airpods_sensor_timestamp_ns',
    'airpods_host_received_ns', 'airpods_devicelocation', 'airpods_pitch',
    'airpods_roll', 'airpods_yaw', 'airpods_rotationRateX',
    'airpods_rotationRateY', 'airpods_rotationRateZ', 'airpods_quaternionW',
    'airpods_quaternionX', 'airpods_quaternionY', 'airpods_quaternionZ',
    'airpods_accelerationX', 'airpods_accelerationY', 'airpods_accelerationZ',
    'airpods_gravityX', 'airpods_gravityY', 'airpods_gravityZ',
    'airpods_sensor_type', 'alignment_error_ms', 'relative_time_s'
]

# source columns in the new headphone file -> original combined column names.
HEADPHONE_MAPPING = {
    'pitch_rad': 'airpods_pitch',
    'roll_rad': 'airpods_roll',
    'yaw_rad': 'airpods_yaw',
    'rotation_x': 'airpods_rotationRateX',
    'rotation_y': 'airpods_rotationRateY',
    'rotation_z': 'airpods_rotationRateZ',
    'user_acc_x': 'airpods_accelerationX',
    'user_acc_y': 'airpods_accelerationY',
    'user_acc_z': 'airpods_accelerationZ',
    'gravity_x': 'airpods_gravityX',
    'gravity_y': 'airpods_gravityY',
    'gravity_z': 'airpods_gravityZ',
}

def convert_one(brace_file: Path, output_dir: Path, tolerance_ms: float = 15):
    base = brace_file.stem
    headphone_file = brace_file.with_name(base + '_headphone.csv')
    metadata_file = brace_file.with_name(base + '_metadata.csv')
    if not headphone_file.exists() or not metadata_file.exists():
        print(f'SKIP {base}: missing headphone or metadata CSV')
        return

    brace = pd.read_csv(brace_file)
    head = pd.read_csv(headphone_file)
    meta = pd.read_csv(metadata_file)
    if len(meta) != 1:
        raise ValueError(f'{metadata_file}: expected one metadata row')

    # confirm metadata matches the file naming convention.
    record = meta.iloc[0]
    expected_prefix = f"{record['participant_id']}_{record['session_id']}_{record['posture']}"
    if base != expected_prefix:
        raise ValueError(f'{brace_file.name}: metadata identifies {expected_prefix}')

    # timestamp_ms columns already refer to time since recording start 
    brace['timestamp_ms'] = pd.to_numeric(brace['timestamp_ms'], errors='coerce')
    head['timestamp_ms'] = pd.to_numeric(head['timestamp_ms'], errors='coerce')
    brace = brace.dropna(subset=['timestamp_ms']).sort_values('timestamp_ms')
    head = head.dropna(subset=['timestamp_ms']).sort_values('timestamp_ms')
    if brace.empty or head.empty:
        print(f'SKIP {base}: no valid timestamps')
        return

    # keep both time columns to measure how close matched readings are 
    head = head.rename(columns={'timestamp_ms': 'headphone_timestamp_ms', **HEADPHONE_MAPPING})
    merged = pd.merge_asof(
        brace, head, left_on='timestamp_ms', right_on='headphone_timestamp_ms',
        direction='nearest', tolerance=tolerance_ms
    )
    matched = merged['headphone_timestamp_ms'].notna()
    result = merged.loc[matched].copy()
    if result.empty:
        print(f'SKIP {base}: no headphone samples within {tolerance_ms} ms')
        return

    # old AirPods gravity is in m/s^2 (length ~9.81), whereas new values
    # are normalized to g (length ~1). Convert to the older convention.
    for axis in 'XYZ':
        col = f'airpods_gravity{axis}'
        result[col] = result[col] * 9.80665

    result['airpods_sensor_type'] = 'headphone'
    result['alignment_error_ms'] = (
        result['timestamp_ms'] - result['headphone_timestamp_ms']
    ).abs()
    result['relative_time_s'] = (
        result['timestamp_ms'] - result['timestamp_ms'].iloc[0]
    ) / 1000

    # new recordings have no epoch-ns measurement times, HTTP metadata,
    # quaternions, or separate host-monotonic timestamps. Leave them blank.
    # Preserve the Arduino's actual MCU timestamp instead of pretending
    # its relative recording time is millis() since MCU boot.
    result['timestamp_ms'] = result['mcu_timestamp_ms']

    # create legacy columns that can't be recovered from the available CSVs.
    for col in OLD_COLUMNS:
        if col not in result.columns:
            result[col] = pd.NA

    output_dir.mkdir(parents=True, exist_ok=True)
    output = output_dir / brace_file.name
    if output.exists():
        print(f'SKIP {base}: output already exists: {output}')
        return
    result[OLD_COLUMNS].to_csv(output, index=False)

    # report packet gaps, because Bluetooth readings are not continuous.
    gaps = int((brace['timestamp_ms'].diff() > 30).sum())
    print(f'{base}: brace={len(brace)}, headphone={len(head)}, '
          f'matched={len(result)}, match rate={len(result)/len(brace):.1%}, '
          f'brace gaps >30ms={gaps}, '
          f'median match delta={result["alignment_error_ms"].median():.2f}ms')
    print(f'  Saved {output}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('participant_dir', type=Path)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('--tolerance-ms', type=float, default=15)
    args = parser.parse_args()
    if args.tolerance_ms <= 0:
        parser.error('--tolerance-ms must be positive')
    files = sorted(
        p for p in args.participant_dir.glob('*.csv')
        if not p.stem.endswith(('_headphone', '_metadata'))
    )
    if not files:
        parser.error(f'No brace CSV files found in {args.participant_dir}')
    for file in files:
        convert_one(file, args.output_dir, args.tolerance_ms)

if __name__ == '__main__':
    main()