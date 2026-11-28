import os
import math
import time
import threading
from datetime import datetime
from pathlib import Path

import av
import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoProcessorBase, WebRtcMode
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from ultralytics import YOLO


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="🚗 Driver Behaviour Monitoring System",
    page_icon="🚘",
    layout="wide",
    initial_sidebar_state="expanded"
)

APP_DIR = Path(__file__).resolve().parent
FACE_MODEL_PATH = Path(os.getenv("FACE_MODEL_PATH", APP_DIR / "face_landmarker.task"))
YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "yolo26n.pt")
YOLO_INTERVAL_SECONDS = 2.0
YOLO_IMAGE_SIZE = 320
FACE_PROCESS_WIDTH = 320  # Run face landmarks on a smaller copy, display the original frame.
EAR_DROWSY_SECONDS = 1.0
MAR_DROWSY_SECONDS = 1.5

EAR_THRESHOLD = 0.20
EAR_FRAMES = 30
MAR_THRESHOLD = 0.60
MAR_FRAMES = 30

BLINK_MAX_DURATION = 0.50
YAWN_MIN_DURATION = 1.00
HEAD_AWAY_MIN_DURATION = 4.00
YAW_THRESHOLD = 18
PITCH_THRESHOLD = 12
CALIBRATION_FRAMES = 30

FOOD_ITEMS = {"sandwich", "banana", "apple", "pizza", "donut", "cake"}
DRINK_ITEMS = {"bottle", "cup"}
TARGET_CLASSES = {
    "cell phone", "bottle", "cup", "sandwich",
    "banana", "apple", "pizza", "donut", "cake"
}

ACTIVITIES = [
    "Blink", "Yawning", "Prolonged Eye Closure", "Looking Away",
    "Phone Detected", "Food Item Detected", "Drink Container Detected",
    "Drowsiness Warning"
]


# ============================================================
# 2. PAGE STYLE
# ============================================================

st.markdown("""
<style>
.stApp {background: linear-gradient(135deg, #080d18, #111c2e); color: white;}
header {visibility: hidden;}
.block-container {padding-top: 1.2rem;}
h1,h2,h3 {color: white !important;}
[data-testid="stSidebar"] {background-color:#101a2b; border-right:1px solid #263b57;}
div[data-testid="stMetric"] {background:#152238; padding:14px; border-radius:12px; border:1px solid #263b57;}
div[data-testid="stButton"] button {border-radius:9px; font-weight:600;}
.small-note {color:#a9b9cc; font-size:0.9rem;}
</style>
""", unsafe_allow_html=True)


# ============================================================
# 3. FEATURE CALCULATIONS
# ============================================================

def left_eye_aspect_ratio(landmarks):
    p1 = (landmarks[33].x, landmarks[33].y)
    p4 = (landmarks[133].x, landmarks[133].y)
    a = math.dist(p1, p4)
    p2 = (landmarks[160].x, landmarks[160].y)
    p6 = (landmarks[144].x, landmarks[144].y)
    b = math.dist(p2, p6)
    p3 = (landmarks[158].x, landmarks[158].y)
    p5 = (landmarks[153].x, landmarks[153].y)
    c = math.dist(p3, p5)
    return 0.0 if a == 0 else (b + c) / (2 * a)


def right_eye_aspect_ratio(landmarks):
    p1 = (landmarks[362].x, landmarks[362].y)
    p4 = (landmarks[263].x, landmarks[263].y)
    a = math.dist(p1, p4)
    p2 = (landmarks[385].x, landmarks[385].y)
    p6 = (landmarks[380].x, landmarks[380].y)
    b = math.dist(p2, p6)
    p3 = (landmarks[387].x, landmarks[387].y)
    p5 = (landmarks[373].x, landmarks[373].y)
    c = math.dist(p3, p5)
    return 0.0 if a == 0 else (b + c) / (2 * a)


def mouth_aspect_ratio(landmarks):
    p1 = (landmarks[78].x, landmarks[78].y)
    p4 = (landmarks[308].x, landmarks[308].y)
    a = math.dist(p1, p4)
    p2 = (landmarks[81].x, landmarks[81].y)
    p6 = (landmarks[178].x, landmarks[178].y)
    b = math.dist(p2, p6)
    p3 = (landmarks[13].x, landmarks[13].y)
    p5 = (landmarks[14].x, landmarks[14].y)
    c = math.dist(p3, p5)
    p7 = (landmarks[311].x, landmarks[311].y)
    p8 = (landmarks[402].x, landmarks[402].y)
    d = math.dist(p7, p8)
    return 0.0 if a == 0 else (b + c + d) / (2.0 * a)


def circular_mean(angles):
    radians = np.radians(angles)
    return float(np.degrees(np.arctan2(np.mean(np.sin(radians)), np.mean(np.cos(radians)))))


def angle_difference(angle, baseline):
    return (angle - baseline + 180) % 360 - 180


def estimate_head_pose(landmarks, image_width, image_height):
    """Estimate yaw/pitch/roll from selected Face Landmarker points using solvePnP."""
    image_points = np.array([
        (landmarks[1].x * image_width, landmarks[1].y * image_height),       # nose
        (landmarks[152].x * image_width, landmarks[152].y * image_height),   # chin
        (landmarks[33].x * image_width, landmarks[33].y * image_height),     # left eye
        (landmarks[263].x * image_width, landmarks[263].y * image_height),   # right eye
        (landmarks[61].x * image_width, landmarks[61].y * image_height),     # left mouth
        (landmarks[291].x * image_width, landmarks[291].y * image_height)    # right mouth
    ], dtype=np.float64)

    model_points = np.array([
        (0.0, 0.0, 0.0),
        (0.0, -63.6, -12.5),
        (-43.3, 32.7, -26.0),
        (43.3, 32.7, -26.0),
        (-28.9, -28.9, -24.1),
        (28.9, -28.9, -24.1)
    ], dtype=np.float64)

    focal_length = image_width
    camera_matrix = np.array([
        [focal_length, 0, image_width / 2],
        [0, focal_length, image_height / 2],
        [0, 0, 1]
    ], dtype=np.float64)
    distortion = np.zeros((4, 1), dtype=np.float64)

    success, rotation_vector, _ = cv2.solvePnP(
        model_points, image_points, camera_matrix, distortion,
        flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return None

    rotation_matrix, _ = cv2.Rodrigues(rotation_vector)
    angles = cv2.RQDecomp3x3(rotation_matrix)[0]
    pitch, yaw, roll = [float(v) for v in angles]
    return pitch, yaw, roll


# ============================================================
# 4. SHARED TRIP STATE
# ============================================================

class TripState:
    def __init__(self):
        self.started_at = datetime.now()
        self.start_monotonic = time.monotonic()
        self.active = True
        self.lock = threading.Lock()

        self.metrics = {
            "total_blinks": 0,
            "total_yawns": 0,
            "prolonged_eye_closures": 0,
            "total_eye_closure_duration": 0.0,
            "head_away_count": 0,
            "total_looking_away_duration": 0.0,
            "phone_detection_count": 0,
            "food_detection_count": 0,
            "drink_detection_count": 0,
            "drowsiness_warning_count": 0
        }
        self.events = []
        self.live = {
            "status": "WAITING",
            "ear": 0.0,
            "mar": 0.0,
            "face_detected": False,
            "detected_objects": [],
            "direction": "Calibrating",
            "drowsiness_episodes": 0,
            "alert_message": ""
        }

    def record(self, activity, start_datetime, duration, details):
        event = {
            "timestamp": start_datetime.strftime("%Y-%m-%d %H:%M:%S"),
            "activity": activity,
            "duration_seconds": round(float(duration), 2),
            "details": str(details)
        }
        with self.lock:
            self.events.append(event)


# ============================================================
# 6. MODEL LOADING
# ============================================================

@st.cache_resource
def load_yolo_model(model_path):
    return YOLO(model_path)


# ============================================================
# 7. COMBINED VIDEO PROCESSOR
# ============================================================

class DriverMonitoringProcessor(VideoProcessorBase):
    def __init__(self, trip_state):
        self.trip = trip_state

        if not FACE_MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Face model not found: {FACE_MODEL_PATH}. "
                "Place face_landmarker.task beside app.py."
            )

        base_options = python.BaseOptions(model_asset_path=str(FACE_MODEL_PATH))
        face_options = vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1
        )
        self.face_detector = vision.FaceLandmarker.create_from_options(face_options)
        self.yolo = load_yolo_model(YOLO_MODEL_PATH)

        self.eye_counter = 0
        self.mouth_counter = 0
        self.eye_low_start = None
        self.mouth_high_start = None
        self.timestamp_ms = 0

        self.eyes_closed = False
        self.eye_close_start = None
        self.eye_close_datetime = None

        self.mouth_open = False
        self.yawn_start = None
        self.yawn_datetime = None

        self.drowsiness_active = False
        self.away_start = None
        self.away_datetime = None
        self.last_direction = "Looking Forward"

        self.calibration_samples = []
        self.pose_baseline = None

        self.active_objects = {}
        self.last_object_check = 0.0
        self.last_yolo_objects = []
        self.yolo_busy = False
        self.yolo_state_lock = threading.Lock()

        self.finalized = False

    def _record_counter_event(self, counter, activity, start_dt, duration, details):
        with self.trip.lock:
            self.trip.metrics[counter] += 1
            self.trip.events.append({
                "timestamp": start_dt.strftime("%Y-%m-%d %H:%M:%S"),
                "activity": activity,
                "duration_seconds": round(float(duration), 2),
                "details": str(details)
            })

    def _update_object(self, key, detected, activity, counter):
        now = time.monotonic()
        if detected and key not in self.active_objects:
            self.active_objects[key] = (now, datetime.now())
        elif not detected and key in self.active_objects:
            start_time, start_dt = self.active_objects.pop(key)
            self._record_counter_event(
                counter, activity, start_dt, now - start_time,
                "Continuous object detection; this does not confirm driver use"
            )

    def _run_yolo_in_background(self, frame_copy):
        """Run object detection off the camera thread so YOLO cannot freeze video."""
        try:
            small = cv2.resize(
                frame_copy,
                (YOLO_IMAGE_SIZE, max(1, int(frame_copy.shape[0] * YOLO_IMAGE_SIZE / frame_copy.shape[1]))),
                interpolation=cv2.INTER_AREA
            )
            predictions = self.yolo.predict(
                source=small, imgsz=YOLO_IMAGE_SIZE, conf=0.40, verbose=False,
                device="cpu"
            )
            detected = set()
            if predictions and predictions[0].boxes is not None:
                for box in predictions[0].boxes:
                    class_id = int(box.cls[0])
                    class_name = self.yolo.names[class_id]
                    if class_name in TARGET_CLASSES:
                        detected.add(class_name)
            with self.yolo_state_lock:
                self.last_yolo_objects = sorted(detected)
        except Exception:
            # Keep the stream alive if an occasional object-inference call fails.
            pass
        finally:
            with self.yolo_state_lock:
                self.yolo_busy = False

    def finalize(self):
        if self.finalized:
            return
        now = time.monotonic()

        for key, (start_time, start_dt) in list(self.active_objects.items()):
            duration = now - start_time
            mapping = {
                "phone": ("Phone Detected", "phone_detection_count"),
                "food": ("Food Item Detected", "food_detection_count"),
                "drink": ("Drink Container Detected", "drink_detection_count")
            }
            activity, counter = mapping[key]
            self._record_counter_event(
                counter, activity, start_dt, duration,
                "Detection continued until trip ended; does not confirm driver use"
            )
        self.active_objects.clear()

        if self.eyes_closed and self.eye_close_start is not None:
            duration = now - self.eye_close_start
            with self.trip.lock:
                self.trip.metrics["total_eye_closure_duration"] += duration
            if duration <= BLINK_MAX_DURATION:
                self._record_counter_event(
                    "total_blinks", "Blink", self.eye_close_datetime, duration,
                    "Eye closure at trip end"
                )
            else:
                self._record_counter_event(
                    "prolonged_eye_closures", "Prolonged Eye Closure",
                    self.eye_close_datetime, duration, "Eyes closed at trip end"
                )
            self.eyes_closed = False

        if self.mouth_open and self.yawn_start is not None:
            duration = now - self.yawn_start
            if duration >= YAWN_MIN_DURATION:
                self._record_counter_event(
                    "total_yawns", "Yawning", self.yawn_datetime, duration,
                    "Possible yawn at trip end"
                )
            self.mouth_open = False

        if self.away_start is not None:
            duration = now - self.away_start
            if duration >= HEAD_AWAY_MIN_DURATION:
                with self.trip.lock:
                    self.trip.metrics["head_away_count"] += 1
                    self.trip.metrics["total_looking_away_duration"] += duration
                    self.trip.events.append({
                        "timestamp": self.away_datetime.strftime("%Y-%m-%d %H:%M:%S"),
                        "activity": "Looking Away",
                        "duration_seconds": round(duration, 2),
                        "details": f"Head direction: {self.last_direction}; continued until trip ended"
                    })
            self.away_start = None

        self.finalized = True

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")

        if not self.trip.active:
            self.finalize()
            cv2.putText(img, "TRIP ENDED", (30, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)
            return av.VideoFrame.from_ndarray(img, format="bgr24")

        height, width = img.shape[:2]
        now = time.monotonic()

        # Schedule YOLO in a background thread. The camera thread never waits for it.
        if now - self.last_object_check >= YOLO_INTERVAL_SECONDS:
            with self.yolo_state_lock:
                if not self.yolo_busy:
                    self.yolo_busy = True
                    self.last_object_check = now
                    threading.Thread(
                        target=self._run_yolo_in_background,
                        args=(img.copy(),),
                        daemon=True
                    ).start()
        with self.yolo_state_lock:
            detected_objects = list(self.last_yolo_objects)

        self._update_object(
            "phone", "cell phone" in detected_objects,
            "Phone Detected", "phone_detection_count"
        )
        self._update_object(
            "food", any(x in detected_objects for x in FOOD_ITEMS),
            "Food Item Detected", "food_detection_count"
        )
        self._update_object(
            "drink", any(x in detected_objects for x in DRINK_ITEMS),
            "Drink Container Detected", "drink_detection_count"
        )

        if detected_objects:
            cv2.putText(img, "Objects: " + ", ".join(detected_objects),
                        (25, height - 25), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 255, 255), 2)

        # Keep the camera display at its captured size, but run MediaPipe on a
        # smaller copy to reduce CPU load. Face landmark coordinates are normalized.
        process_height = max(1, int(height * FACE_PROCESS_WIDTH / width))
        process_img = cv2.resize(
            img, (FACE_PROCESS_WIDTH, process_height), interpolation=cv2.INTER_AREA
        )
        rgb = cv2.cvtColor(process_img, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        self.timestamp_ms = max(self.timestamp_ms + 1, int(now * 1000))
        results = self.face_detector.detect_for_video(mp_image, self.timestamp_ms)

        direction = "Looking Forward"

        if results.face_landmarks:
            landmarks = results.face_landmarks[0]
            ear = (right_eye_aspect_ratio(landmarks) +
                   left_eye_aspect_ratio(landmarks)) / 2.0
            mar = mouth_aspect_ratio(landmarks)

            # Use elapsed time instead of frame counts so detection thresholds
            # remain meaningful when the CPU frame rate drops.
            if ear < EAR_THRESHOLD:
                if self.eye_low_start is None:
                    self.eye_low_start = now
            else:
                self.eye_low_start = None

            if mar > MAR_THRESHOLD:
                if self.mouth_high_start is None:
                    self.mouth_high_start = now
            else:
                self.mouth_high_start = None

            self.eye_counter = (
                int((now - self.eye_low_start) * 10)
                if self.eye_low_start is not None else 0
            )
            self.mouth_counter = (
                int((now - self.mouth_high_start) * 10)
                if self.mouth_high_start is not None else 0
            )

            # Blink / prolonged eye closure event state.
            if ear < EAR_THRESHOLD and not self.eyes_closed:
                self.eyes_closed = True
                self.eye_close_start = now
                self.eye_close_datetime = datetime.now()
            elif ear >= EAR_THRESHOLD and self.eyes_closed:
                duration = now - self.eye_close_start
                with self.trip.lock:
                    self.trip.metrics["total_eye_closure_duration"] += duration
                if duration <= BLINK_MAX_DURATION:
                    self._record_counter_event(
                        "total_blinks", "Blink", self.eye_close_datetime,
                        duration, "Normal eye closure"
                    )
                else:
                    self._record_counter_event(
                        "prolonged_eye_closures", "Prolonged Eye Closure",
                        self.eye_close_datetime, duration,
                        "Eyes remained closed beyond blink threshold"
                    )
                self.eyes_closed = False

            # Yawn event tracking.
            if mar > MAR_THRESHOLD and not self.mouth_open:
                self.mouth_open = True
                self.yawn_start = now
                self.yawn_datetime = datetime.now()
            elif mar <= MAR_THRESHOLD and self.mouth_open:
                duration = now - self.yawn_start
                if duration >= YAWN_MIN_DURATION:
                    self._record_counter_event(
                        "total_yawns", "Yawning", self.yawn_datetime,
                        duration, "Possible yawning event based on mouth opening"
                    )
                self.mouth_open = False

            eye_drowsy = (
                self.eye_low_start is not None and
                now - self.eye_low_start >= EAR_DROWSY_SECONDS
            )
            mouth_drowsy = (
                self.mouth_high_start is not None and
                now - self.mouth_high_start >= MAR_DROWSY_SECONDS
            )
            drowsy = eye_drowsy or mouth_drowsy
            if drowsy and not self.drowsiness_active:
                self._record_counter_event(
                    "drowsiness_warning_count", "Drowsiness Warning",
                    datetime.now(), 0,
                    "Existing EAR/MAR frame-threshold warning"
                )
            self.drowsiness_active = drowsy

            # Head pose calibration and direction.
            pose = estimate_head_pose(landmarks, FACE_PROCESS_WIDTH, process_height)
            if pose is not None:
                pitch, yaw, roll = pose
                if self.pose_baseline is None:
                    self.calibration_samples.append((pitch, yaw, roll))
                    cv2.putText(
                        img,
                        f"Calibrating: {len(self.calibration_samples)}/{CALIBRATION_FRAMES} - look forward",
                        (25, 175), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (0, 255, 255), 2
                    )
                    if len(self.calibration_samples) >= CALIBRATION_FRAMES:
                        self.pose_baseline = (
                            circular_mean([x[0] for x in self.calibration_samples]),
                            circular_mean([x[1] for x in self.calibration_samples]),
                            circular_mean([x[2] for x in self.calibration_samples])
                        )
                else:
                    pitch_change = angle_difference(pitch, self.pose_baseline[0])
                    yaw_change = angle_difference(yaw, self.pose_baseline[1])

                    if yaw_change > YAW_THRESHOLD:
                        direction = "Head Turned Right"
                    elif yaw_change < -YAW_THRESHOLD:
                        direction = "Head Turned Left"
                    elif pitch_change < -PITCH_THRESHOLD:
                        direction = "Looking Up"
                    elif pitch_change > PITCH_THRESHOLD:
                        direction = "Looking Down"

                    if direction != "Looking Forward" and self.away_start is None:
                        self.away_start = now
                        self.away_datetime = datetime.now()
                    elif direction == "Looking Forward" and self.away_start is not None:
                        duration = now - self.away_start
                        if duration >= HEAD_AWAY_MIN_DURATION:
                            with self.trip.lock:
                                self.trip.metrics["head_away_count"] += 1
                                self.trip.metrics["total_looking_away_duration"] += duration
                                self.trip.events.append({
                                    "timestamp": self.away_datetime.strftime("%Y-%m-%d %H:%M:%S"),
                                    "activity": "Looking Away",
                                    "duration_seconds": round(duration, 2),
                                    "details": f"Head direction: {self.last_direction}"
                                })
                        self.away_start = None
                        self.away_datetime = None

                    self.last_direction = direction

            status = "DROWSINESS DETECTED" if drowsy else "ACTIVE"
            color = (0, 0, 255) if drowsy else (0, 255, 0)
            cv2.putText(img, f"EAR: {ear:.2f}  MAR: {mar:.2f}",
                        (25, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (0, 255, 255), 2)
            cv2.putText(img, status, (25, 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            # Prominent real-time safety reminder when drowsiness is detected.
            if drowsy:
                # High-contrast banner at the top of the returned camera frame.
                cv2.rectangle(img, (0, 0), (width, 118), (0, 0, 190), -1)
                cv2.putText(
                    img, "DROWSINESS ALERT!",
                    (18, 42), cv2.FONT_HERSHEY_SIMPLEX,
                    0.85, (255, 255, 255), 2
                )
                cv2.putText(
                    img, "STOP SAFELY - TAKE A REST BREAK",
                    (18, 83), cv2.FONT_HERSHEY_SIMPLEX,
                    0.58, (255, 255, 255), 2
                )

            cv2.putText(img, direction, (25, 125),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 200, 0), 2)

            with self.trip.lock:
                self.trip.live.update({
                    "status": status,
                    "ear": float(ear),
                    "mar": float(mar),
                    "face_detected": True,
                    "detected_objects": detected_objects,
                    "direction": direction,
                    "drowsiness_episodes": self.trip.metrics["drowsiness_warning_count"],
                    "alert_message": (
                        "Drowsiness indicator detected. Stop safely and take a rest break."
                        if drowsy else ""
                    )
                })
        else:
            self.eye_counter = 0
            self.mouth_counter = 0
            self.drowsiness_active = False
            cv2.putText(img, "NO FACE DETECTED", (25, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            with self.trip.lock:
                self.trip.live.update({
                    "status": "NO FACE DETECTED",
                    "ear": 0.0,
                    "mar": 0.0,
                    "face_detected": False,
                    "detected_objects": detected_objects,
                    "direction": direction,
                    "alert_message": ""
                })

        return av.VideoFrame.from_ndarray(img, format="bgr24")


# ============================================================
# 8. RATING AND ANALYTICS
# ============================================================

def calculate_experimental_rating(events_df, summary, duration_seconds):
    """Transparent heuristic only; not a validated driver-safety score."""
    hours = max(duration_seconds / 3600.0, 1 / 3600.0)
    weights_and_caps = {
        "Prolonged Eye Closure": (8.0, 25.0),
        "Yawning": (2.0, 15.0),
        "Looking Away": (3.0, 20.0),
        "Phone Detected": (2.0, 10.0),
        "Food Item Detected": (2.0, 10.0),
        "Drink Container Detected": (0.5, 5.0),
        "Drowsiness Warning": (8.0, 25.0)
    }
    counts = events_df["activity"].value_counts().to_dict() if not events_df.empty else {}
    penalties = {}
    for activity, (weight, cap) in weights_and_caps.items():
        per_hour = counts.get(activity, 0) / hours
        penalties[activity] = min(per_hour * weight, cap)

    total_penalty = sum(penalties.values())
    score = round(max(0.0, min(100.0, 100.0 - total_penalty)), 1)

    if score >= 85:
        label = "Fewer recorded warning indicators"
    elif score >= 70:
        label = "Some indicators need review"
    elif score >= 50:
        label = "Several indicators need attention"
    else:
        label = "Many indicators recorded - review trip"

    return score, label, penalties


def build_recommendations(events_df):
    if events_df.empty:
        return ["No events were recorded. Check camera positioning and detection operation before interpreting this trip."]

    counts = events_df["activity"].value_counts().to_dict()
    recommendations = []

    if counts.get("Drowsiness Warning", 0) > 0 or counts.get("Prolonged Eye Closure", 0) > 0:
        recommendations.append("Review the drowsiness warnings and prolonged eye-closure events. Take a rest break if feeling tired.")
    if counts.get("Yawning", 0) >= 3:
        recommendations.append("Repeated possible yawning was recorded. Consider rest before continuing a long journey.")
    if counts.get("Looking Away", 0) >= 3:
        recommendations.append("Review the head-away timeline. Some turns may be normal mirror checks; investigate only sustained or unusual patterns.")
    if counts.get("Phone Detected", 0) > 0:
        recommendations.append("A phone-shaped object was detected. This does not prove phone use; review the event context.")
    if counts.get("Food Item Detected", 0) > 0 or counts.get("Drink Container Detected", 0) > 0:
        recommendations.append("Food/drink objects were detected. Object presence alone does not establish eating or drinking.")
    if not recommendations:
        recommendations.append("No configured warning pattern was prominent in the recorded events. This is not a guarantee of safe driving.")
    return recommendations


# ============================================================
# LIVE STATUS PANEL (refreshes independently of the camera)
# ============================================================

@st.fragment(run_every="1s")
def render_live_status(trip):
    with trip.lock:
        live = dict(trip.live)
        metrics = dict(trip.metrics)
        event_count = len(trip.events)

    if live.get("alert_message"):
        st.error("⚠️ DROWSINESS ALERT: Stop safely and take a rest break.")
    elif live["status"] == "NO FACE DETECTED":
        st.warning("Face not detected. Adjust the camera and lighting.")
    else:
        st.success(f"Driver status: {live['status']}")

    st.metric("Drowsiness warnings", metrics["drowsiness_warning_count"])
    st.metric("Events detected", event_count)
    st.metric("EAR", f'{live["ear"]:.3f}')
    st.metric("MAR", f'{live["mar"]:.3f}')
    st.write("Head direction:", live["direction"])
    st.write("Detected objects:", ", ".join(live["detected_objects"]) or "None")


# ============================================================
# 9. SIMPLE APPLICATION: MONITOR + POST-TRIP REPORT
# ============================================================

if "trip_state" not in st.session_state:
    st.session_state.trip_state = None
if "last_trip_result" not in st.session_state:
    st.session_state.last_trip_result = None

st.markdown("""
<h1 style='text-align:center;color:#00e5ff !important;'>🚗 Driver Behaviour Monitoring System</h1>
<p style='text-align:center;color:#9caec5;font-size:16px;'>
Live Driver Monitoring and Trip Summary
</p>
<hr style='border:1px solid #263b57;'>
""", unsafe_allow_html=True)

current_trip = st.session_state.trip_state
trip_running = current_trip is not None and current_trip.active

if not trip_running and st.session_state.last_trip_result is None:
    st.markdown("### Ready to start?")
    st.write("Start the camera, monitor the driver during the trip, and end the session to view a summary.")
    if st.button("▶ Start Monitoring", type="primary", use_container_width=True):
        st.session_state.trip_state = TripState()
        st.rerun()

elif trip_running:
    st.success("Monitoring is active")
    st.caption(f"Started at: {current_trip.started_at:%d %b %Y, %I:%M:%S %p}")

    camera_col, status_col = st.columns([2, 1])
    with camera_col:
        st.subheader("Live camera")
        webrtc_ctx = webrtc_streamer(
            key=f"drivesafe-{id(current_trip)}",
            mode=WebRtcMode.SENDRECV,
            video_processor_factory=lambda: DriverMonitoringProcessor(current_trip),
            media_stream_constraints={
                "video": {"width": {"ideal": 640}, "height": {"ideal": 480}, "frameRate": {"ideal": 20, "max": 24}},
                "audio": False
            },
            async_processing=True
        )

    with status_col:
        st.subheader("Live status")
        render_live_status(current_trip)

    st.info("Keep this page open while monitoring. No driver details or trip history are saved.")
    st.caption(
        "If the camera detects drowsiness, a red on-camera alert will say: "
        "'Please stop safely and take a rest break.'"
    )
    if st.button("■ End Trip", type="primary", use_container_width=True):
        processor = getattr(webrtc_ctx, "video_processor", None)
        if processor is not None:
            processor.finalize()
        current_trip.active = False

        elapsed = max(0.0, time.monotonic() - current_trip.start_monotonic)
        with current_trip.lock:
            summary = dict(current_trip.metrics)
            event_rows = list(current_trip.events)
        summary["session_duration_seconds"] = round(elapsed, 2)

        events_df = pd.DataFrame(
            event_rows,
            columns=["timestamp", "activity", "duration_seconds", "details"]
        )
        score, label, penalties = calculate_experimental_rating(events_df, summary, elapsed)

        st.session_state.last_trip_result = {
            "events": events_df,
            "summary": summary,
            "duration": elapsed,
            "score": score,
            "label": label,
            "penalties": penalties
        }
        st.session_state.trip_state = None
        st.rerun()

    st.caption(
        "Prototype only. Test while stationary or in a properly installed system. "
        "Never operate the interface while driving."
    )

else:
    result = st.session_state.last_trip_result
    st.success("Trip monitoring completed")
    events_df = result["events"].copy()
    summary = result["summary"]
    duration = result["duration"]

    st.subheader("Trip overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Trip duration", f"{duration / 60:.1f} min")
    c2.metric("Events detected", len(events_df))
    c3.metric("Blink count", int(summary.get("total_blinks", 0)))
    c4.metric("Drowsiness warnings", int(summary.get("drowsiness_warning_count", 0)))

    st.subheader("Driver behaviour indicator")
    st.metric("Experimental score", f'{result["score"]}/100')
    st.info(result["label"])
    st.caption(
        "This is an experimental heuristic, not a validated safety score or a measure "
        "of overall driving ability. Object detection does not prove that an object was used."
    )

    if events_df.empty:
        st.info("No events were recorded. Check camera positioning and model operation before interpreting the result.")
    else:
        st.subheader("Activity frequency")
        freq = events_df["activity"].value_counts().rename_axis("Activity").reset_index(name="Count")
        fig, ax = plt.subplots(figsize=(10, 4))
        sns.barplot(data=freq, x="Activity", y="Count", hue="Activity",
                    palette="viridis", legend=False, ax=ax)
        ax.set_xlabel("")
        ax.set_ylabel("Number of events")
        ax.tick_params(axis="x", rotation=30)
        fig.tight_layout()
        st.pyplot(fig, use_container_width=True)
        plt.close(fig)

        st.subheader("Event timeline")
        timed = events_df.copy()
        timed["timestamp"] = pd.to_datetime(timed["timestamp"], errors="coerce")
        timed = timed.dropna(subset=["timestamp"])
        fig2, ax2 = plt.subplots(figsize=(10, 4))
        sns.scatterplot(
            data=timed, x="timestamp", y="activity", hue="activity",
            size="duration_seconds", sizes=(35, 180), palette="tab10",
            ax=ax2, legend=False
        )
        ax2.set_xlabel("Time")
        ax2.set_ylabel("")
        ax2.tick_params(axis="x", rotation=25)
        fig2.tight_layout()
        st.pyplot(fig2, use_container_width=True)
        plt.close(fig2)

        st.subheader("Event details")
        st.dataframe(events_df, use_container_width=True)

        st.download_button(
            "Download this trip's event report",
            data=events_df.to_csv(index=False).encode("utf-8"),
            file_name="drivesafe_trip_report.csv",
            mime="text/csv",
            use_container_width=True
        )

    st.subheader("Suggestions")
    for recommendation in build_recommendations(events_df):
        st.write("•", recommendation)

    if st.button("Start Another Trip", type="primary", use_container_width=True):
        st.session_state.last_trip_result = None
        st.session_state.trip_state = TripState()
        st.rerun()

st.markdown("""
<hr style='border:1px solid #263b57;'>
<p style='text-align:center;color:#71849e;'>
Driver Behaviour Monitoring System | OpenCV • MediaPipe • YOLO26n • Streamlit • Seaborn • Matplotlib
</p>
""", unsafe_allow_html=True)
