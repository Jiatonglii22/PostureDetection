
import streamlit as st
import time 
import csv 
import io 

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

# session state 
if "monitoring" not in st.session_state:
    st.session_state.monitoring = False

if "posture_start" not in st.session_state:
    st.session_state.posture_start = None

if "history" not in st.session_state: 
    st.session_state.history = [] 

if "last_log_time" not in st.session_state: 
    st.session_state.last_log_time = None 

# prediction options 
posture_options = [
    "seated_upright", 
    "seated_slouch", 
    "seated_tech_neck", 
    "seated_forward_lean", 
    "seated_reclined", 
    "seated_lean_left", 
    "seated_lean_right",
    "seated_twist", 
    "standing_upright", 
    "standing_slouch", 
    "standing_tech_neck", 
    "sit_to_stand", 
    "neck_side_to_side", 
    "neck_up_down", 
    "neck_roll"
]

def reset_posture_timer():
    st.session_state.posture_start = time.monotonic() 

# TODO: change based on literature 
THRESHOLD_SECONDS = 30 

POSTURE_NAMES = {
    "seated_upright": "Seated Upright", 
    "seated_slouch": "Seated Slouch", 
    "seated_tech_neck": "Seated Tech Neck", 
    "seated_forward_lean": "Seated Forward Lean", 
    "seated_reclined": "Seated Recline", 
    "seated_lean_left": "Seated Lean Left", 
    "seated_lean_right": "Seated Lean Right",
    "seated_twist": "Seated Twist", 
    "standing_upright": "Standing Upright", 
    "standing_slouch": "Standing Slouch", 
    "standing_tech_neck": "Standing Tech Neck", 
    "sit_to_stand": "Sit to Stand", 
    "neck_side_to_side": "Neck Side to Side", 
    "neck_up_down": "Neck Up and Down", 
    "neck_roll": "Neck Roll"
}

# header and connection status 
# TODO: sync the status to the actual sensors 
st.markdown("""
<div class="app-header">
    Posture Detection
</div>

<div class="connection-row">
    <span class="connection">
        <span class="check">🗹</span> Brace: Connected
    </span>
    <span class="connection">
        <span class="check">🗹</span> AirPods: Connected
    </span>
</div>
""", unsafe_allow_html=True)

# live posture display 
# refresh this section once per second.
@st.fragment(run_every="1s")
def display_posture():
    if not st.session_state.monitoring:
        st.info("Monitoring is paused.")
        return

    # simulated posture for interface development 
    # TODO: replace with ML model output (we can add functions like in the comments to help)
    # sensor_window = get_recent_sensor_data(seconds=2)
    # features = extract_live_features(sensor_window) 
    # prediction = model.predict(features) 
    # current_posture = prediction[0] 
    posture = "seated_slouch"

    elapsed = (time.monotonic() - st.session_state.posture_start)

    st.markdown(
            '<div class="section-title">Current Posture:</div>',
            unsafe_allow_html=True
    )

    st.markdown(
        f'<div class="posture-label">'
        f'{POSTURE_NAMES[posture]}</div>',
        unsafe_allow_html=True
    )

    # check if the detected posture is concerning 
    is_bad_posture = ("slouch" in posture or "tech_neck" in posture)

    if is_bad_posture and elapsed >= THRESHOLD_SECONDS:
        st.markdown(
            '<div class="posture-warning">'
            '⚠ Correct your posture'
            '</div>',
            unsafe_allow_html=True
        )
    elif is_bad_posture: 
        st.markdown(
            f'<div class="posture-normal">'
            f'Monitoring: {elapsed:.0f} seconds'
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

    # save one prediction per second 
    now = time.monotonic() 

    if(st.session_state.last_log_time is None or now - st.session_state.last_log_time >= 1):
        st.session_state.history.append({
            "elapsed_s": round(elapsed, 2), 
            "posture": posture, 
            "alert_active": (is_bad_posture and elapsed >= THRESHOLD_SECONDS)
        })

        st.session_state.last_log_time = now 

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

# start/stop and save buttons 
col1, col2 = st.columns(2) 

with col1: 
    if not st.session_state.monitoring: 
        if st.button("Start", use_container_width=True):
            st.session_state.monitoring = True 
            st.session_state.posture_start = time.monotonic() 
            st.session_state.history = [] 
            st.session_state.last_log_time = None 

            st.rerun() 
    else: 
        if st.button("Stop", use_container_width=True): 
            st.session_state.monitoring = False 
            st.rerun() 

with col2: 
    # export preidction history 
    # TODO: can also add functionality to save raw IMU data 
    output = io.StringIO() 
    writer = csv.DictWriter(
        output, 
        fieldnames=["elapsed_s", "posture", "alert_active"]
    )

    writer.writeheader() 
    writer.writerows(st.session_state.history)

    st.download_button(
        label="Save", 
        data=output.getvalue(), 
        file_name="posture_demo_session.csv", 
        mime="text/csv", 
        disabled=not bool(st.session_state.history), 
        use_container_width=True 
    )