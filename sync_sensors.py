
import pandas as pd
import numpy as np
from pathlib import Path

def align_imu_to_host_clock(timestamp_ms, host_timestamp_ns):
    """Convert Arduino timestamps (ms since boot) to computer epoch time in ns.

    Each serial line arrives on the computer a little after the Arduino stamped
    it. The smallest observed difference is the best estimate of the offset
    between the two clocks (the line with the least transmission delay).
    """
    arduino_ns = np.asarray(timestamp_ms, dtype=np.int64) * 1_000_000
    host_ns = np.asarray(host_timestamp_ns, dtype=np.int64)
    return arduino_ns + int(np.min(host_ns - arduino_ns))


def synchronize(imu_file, airpods_file, output_file, tolerance_ms=15):
    # load both CSV recordings
    imu = pd.read_csv(imu_file)
    airpods = pd.read_csv(airpods_file)

    imu = imu.rename(columns={"host_timstamp_ns": "host_timestamp_ns"})

    # verify that required timestamps exist
    required_imu = ["timestamp_ms", "host_timestamp_ns"]
    required_airpods = ["sensor_timestamp_ns"]

    if not set(required_imu).issubset(imu.columns):
        raise ValueError("Missing required Arduino timestamps.")

    if not set(required_airpods).issubset(airpods.columns):
        raise ValueError("Missing required AirPods timestamps.")

    # make sure we are not combining multiple iPhone sessions
    if "session_id" in airpods.columns:
        if airpods["session_id"].dropna().nunique() > 1:
            raise ValueError("AirPods file contains multiple sessions.")

    # convert timestamps to numbers
    for column in required_imu:
        imu[column] = pd.to_numeric(imu[column], errors="coerce")

    airpods["sensor_timestamp_ns"] = pd.to_numeric(airpods["sensor_timestamp_ns"], errors="coerce")

    # remove rows with invalid timestamps
    imu = imu.dropna(subset=required_imu).copy()
    airpods = airpods.dropna(subset=required_airpods).copy()

    if imu.empty or airpods.empty:
        raise ValueError("One recording contains no valid samples.")

    # sort samples chronologically
    imu = imu.sort_values("timestamp_ms")
    airpods = airpods.sort_values("sensor_timestamp_ns")

    # remove repeated timestamps
    imu = imu.drop_duplicates("timestamp_ms")
    airpods = airpods.drop_duplicates("sensor_timestamp_ns")

    # estimate Arduino time on the computer clock
    # Arduino timestamps are milliseconds since startup.
    # Python host timestamps are nanoseconds since Unix epoch.
    # estimate the offset using the smallest observed serial receipt delay (approximation) 

    imu["aligned_timestamp_ns"] = align_imu_to_host_clock(
        imu["timestamp_ms"], imu["host_timestamp_ns"]
    )

    airpods["sensor_timestamp_ns"] = (airpods["sensor_timestamp_ns"].astype("int64"))

    # STEP 6: Find the time interval shared by both recordings
    overlap_start = max(
        int(imu["aligned_timestamp_ns"].min()),
        int(airpods["sensor_timestamp_ns"].min())
    )

    overlap_end = min(
        int(imu["aligned_timestamp_ns"].max()),
        int(airpods["sensor_timestamp_ns"].max())
    )

    if overlap_start >= overlap_end:
        raise ValueError("No overlapping recording interval found.")

    # keep only samples within the shared interval
    imu = imu[imu["aligned_timestamp_ns"].between(overlap_start, overlap_end)].copy()
    airpods = airpods[airpods["sensor_timestamp_ns"].between(overlap_start, overlap_end)].copy()

    # rename AirPods columns
    # prefixing prevents conflicts with existing Arduino columns and makes the source of each feature clear.
    airpods = airpods.rename(
        columns={column: f"airpods_{column}" for column in airpods.columns}
    )

    # match Arduino measurements with AirPods
    # for each brace reading, select the nearest AirPods reading within the allowed timestamp tolerance 

    merged = pd.merge_asof(
        imu.sort_values("aligned_timestamp_ns"),
        airpods.sort_values(
            "airpods_sensor_timestamp_ns"
        ),
        left_on="aligned_timestamp_ns",
        right_on="airpods_sensor_timestamp_ns",
        direction="nearest",
        tolerance=int(tolerance_ms * 1_000_000)
    )

    # remove rows without matching AirPods data
    total_rows = len(merged)

    matched = merged["airpods_sensor_timestamp_ns"].notna()
    matched_rows = int(matched.sum())

    if matched_rows == 0:
        raise ValueError("No matched samples. Check timestamp alignment.")

    merged = merged.loc[matched].copy()

    # measure the difference between paired timestamps
    merged["alignment_error_ms"] = (
        abs(
            merged["aligned_timestamp_ns"]
            - merged["airpods_sensor_timestamp_ns"]
        ) / 1_000_000
    )

    # create a time column starting at zero
    merged["relative_time_s"] = (
        merged["aligned_timestamp_ns"]
        - merged["aligned_timestamp_ns"].iloc[0]
    ) / 1_000_000_000

    # save the combined CSV file
    output = Path(output_file)
    output.parent.mkdir(parents=True, exist_ok=True)

    # prevent accidental overwriting
    with output.open("x", newline="") as file:
        merged.to_csv(file, index=False)

    print("\nSynchronization complete!")
    print(f"Brace samples in overlap: {total_rows}")
    print(f"Matched samples: {matched_rows}")
    print(f"Match rate: {matched_rows / total_rows:.1%}")

    print(
        f"Median timestamp difference: "
        f"{merged['alignment_error_ms'].median():.2f} ms"
    )

    print(f"Combined file: {output}")

    return output