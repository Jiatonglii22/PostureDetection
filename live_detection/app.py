
import streamlit as st
import time 
import csv 
import io 

from bridge import BAD_LABELS, RECEIVER_PORT, LiveSession, start_receiver

st.set_page_config(
    page_title="Live Posture Detection",
    layout="centered",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    .stApp {
        background-color: #F5F3F0;
        color: #000000;
    }

    .block-container {
        max-width: 540px;
        padding: 4rem 1rem 2rem;
    }

    .app-header {
        background-color: #87BCDE;
        padding: 20px 16px;
        margin: 0rem -1rem 20px;
        font-size: 32px;
        font-weight: bold;
        color: black;
    }

    .connection-row {
        display: flex;
        justify-content: space-around;
        gap: 10px;
        margin-bottom: 42px;
        flex-wrap: wrap;
    }

    .connection {
        font-size: 15px;
        color: black;
    }

    .check {
        color: #6CC66F;
        font-weight: bold;
    }

    .section-title {
        font-size: 23px;
        color: black;
        margin-bottom: 14px;
    }

    .posture-label {
        font-size: clamp(36px, 9vw, 54px);
        font-weight: bold;
        text-align: center;
        line-height: 1.15;
        margin: 26px 0;
        color: black;
    }

    .posture-warning {
        text-align: center;
        color: #FF0000;
        font-size: 17px;
        margin-bottom: 35px;
    }

    .posture-normal {
        text-align: center;
        color: #1C3144;
        font-size: 17px;
        margin-bottom: 35px;
    }

    .sensor-diagram {
        margin: 15px auto 30px;
        max-width: 350px;
    }

    div.stButton > button,
    div.stDownloadButton > button {
        background-color: #87BCDE;
        color: black;
        border: none;
        border-radius: 8px;
        width: 100%;
        font-size: 18px;
    }

    div.stButton > button:hover,
    div.stDownloadButton > button:hover {
        background-color: #83acd2;
        color: black;
    }
</style>
""", unsafe_allow_html=True)


# live session: one predictor and the receiver the phone sends samples to.
# cache_resource keeps them alive across reruns (shared by every browser tab,
# so this is a single-wearer app)
@st.cache_resource
def get_live_session():
    session = LiveSession()
    start_receiver(session, port=RECEIVER_PORT)
    return session

try:
    live = get_live_session()
except RuntimeError as error:
    st.error(str(error))
    st.stop()

# session state
if "monitoring" not in st.session_state:
    st.session_state.monitoring = False

if "bad_since" not in st.session_state:
    st.session_state.bad_since = None

# names for the model's labels (see docs/live_inference.md, "Output format")
POSTURE_NAMES = {
    "upright": "Seated Upright",
    "slouch": "Seated Slouch",
    "forward_lean": "Seated Forward Lean",
    "tech_neck": "Seated Tech Neck",
    "standing": "Standing",
    "moving": "Moving",
    "seated": "Seated",
}

# header and connection status
st.markdown("""
<div class="app-header">
    Posture Detection
</div>
""", unsafe_allow_html=True)

@st.fragment(run_every="1s")
def connection_status():
    connected = live.snapshot()["connected"]

    def badge(name, ok):
        mark = '<span class="check">🗹</span>' if ok else '<span style="color:#FF0000">☒</span>'
        return f'<span class="connection">{mark} {name}: {"Connected" if ok else "Not connected"}</span>'

    st.markdown(
        '<div class="connection-row">'
        + badge("Brace", connected["brace"])
        + badge("AirPods", connected["headphone"])
        + '</div>',
        unsafe_allow_html=True
    )

connection_status()

# live posture display
# refresh this section once per second.
@st.fragment(run_every="1s")
def display_posture():
    if not st.session_state.monitoring:
        st.info("Monitoring is paused.")
        return

    snap = live.snapshot()
    result = snap["result"]

    if not snap["receiving"]:
        st.warning(f"Waiting for sensor data from the phone (port {RECEIVER_PORT}).")
        return

    if snap["calibrating"]:
        st.markdown(
            '<div class="section-title">Calibrating:</div>'
            '<div class="posture-normal">Sit upright and still for 10 seconds.</div>',
            unsafe_allow_html=True
        )
        st.progress(snap["calibration_progress"])
        return

    if result is None or result["label"] is None:
        st.warning("Not enough sensor data right now: check the brace and AirPods.")
        return

    posture = result["label"]

    st.markdown(
            '<div class="section-title">Current Posture:</div>',
            unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="posture-label">'
        f'{POSTURE_NAMES.get(posture, posture)}</div>',
        unsafe_allow_html=True
    )

    if not snap["calibrated"]:
        st.markdown(
            '<div class="posture-normal">Not calibrated: press Recalibrate '
            'while sitting upright to see seated postures.</div>',
            unsafe_allow_html=True
        )
        return

    # how long the current bad posture has lasted, for display only.
    # the alert itself uses the share of the last 30 s (see bridge.py),
    # so a brief misreading doesn't restart it
    is_bad_posture = posture in BAD_LABELS
    now = time.monotonic()
    if is_bad_posture and st.session_state.bad_since is None:
        st.session_state.bad_since = now
    elif not is_bad_posture:
        st.session_state.bad_since = None

    if snap["alert"]:
        st.markdown(
            '<div class="posture-warning">'
            '⚠ Correct your posture'
            '</div>',
            unsafe_allow_html=True
        )
    elif is_bad_posture:
        st.markdown(
            f'<div class="posture-normal">'
            f'Monitoring: {now - st.session_state.bad_since:.0f} seconds'
            '</div>',
            unsafe_allow_html=True
        )
    else:
        st.markdown(
            '<div class="posture-normal">'
            '✓ Good posture'
            '</div>',
            unsafe_allow_html=True
        )

display_posture()

# sensor position diagram
st.markdown(
    '<div class="section-title">Sensor Position:</div>',
    unsafe_allow_html=True
)

# TODO: update with actual sensor orientations from incoming IMU readings.
sensor_svg = """
<svg xmlns="http://www.w3.org/2000/svg"
     viewBox="0 0 340 210"
     width="340"
     height="210">

    <line x1="238" y1="40" x2="195" y2="96"
          stroke="black" stroke-width="2"/>

    <line x1="195" y1="96" x2="195" y2="165"
          stroke="black" stroke-width="2"/>

    <circle cx="238" cy="40" r="14" fill="#6CC66F"/>
    <circle cx="195" cy="96" r="14" fill="#1C3144"/>
    <circle cx="195" cy="165" r="14" fill="#87BCDE"/>

    <circle cx="25" cy="35" r="10" fill="#6CC66F"/>
    <text x="45" y="40" font-size="15" fill="black">AirPods</text>

    <circle cx="25" cy="80" r="10" fill="#1C3144"/>
    <text x="45" y="85" font-size="15" fill="black">Upper IMU</text>

    <circle cx="25" cy="125" r="10" fill="#87BCDE"/>
    <text x="45" y="130" font-size="15" fill="black">Lower IMU</text>

</svg>
"""

st.image(sensor_svg, width="stretch")

# start/stop, recalibrate and save buttons
col1, col2, col3 = st.columns(3)

with col1:
    if not st.session_state.monitoring:
        if st.button("Start", width="stretch"):
            # new session: forget the previous one and calibrate first
            live.reset()
            live.start_calibration()
            st.session_state.monitoring = True
            st.session_state.bad_since = None
            st.rerun()
    else:
        if st.button("Stop", width="stretch"):
            st.session_state.monitoring = False
            st.rerun()

with col2:
    # e.g. after refitting the brace: sit upright, then press
    if st.button("Recalibrate", width="stretch", disabled=not st.session_state.monitoring):
        live.start_calibration()
        st.session_state.bad_since = None
        st.rerun()

with col3:
    # export prediction history (refreshed when monitoring stops)
    history = live.history_rows()
    output = io.StringIO()
    writer = csv.DictWriter(
        output,
        fieldnames=["wall_time", "time_ms", "status", "label", "raw_label",
                    "activity", "position", "posture_confidence"]
    )

    writer.writeheader()
    writer.writerows(history)

    st.download_button(
        label="Save",
        data=output.getvalue(),
        file_name="posture_session.csv",
        mime="text/csv",
        disabled=st.session_state.monitoring or not history,
        width="stretch"
    )
