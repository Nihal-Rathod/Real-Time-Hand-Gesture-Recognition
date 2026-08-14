"""
Real-Time Hand Gesture Recognition — Streamlit Application
============================================================

A production-grade Streamlit app that performs real-time sign/gesture
recognition from webcam video using MediaPipe Holistic for landmark
extraction and a trained TensorFlow/Keras LSTM model for classification.

Pipeline:
    Webcam frame -> MediaPipe Holistic -> Keypoint extraction ->
    Rolling sequence buffer -> LSTM prediction -> Temporal smoothing ->
    Sentence builder -> Rendered overlay -> Streamlit UI

Author: (Rathod Nihal)
"""

from __future__ import annotations

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, List, Optional

import av
import cv2
import numpy as np
import streamlit as st
from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

# TensorFlow / MediaPipe are heavy imports — done at module load, but the
# actual model load is cached (see load_gesture_model) so it only happens once.
import mediapipe as mp
from tensorflow.keras.models import load_model

# --------------------------------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------------------------------
# All tunable values live here. Nothing below this block should contain a
# "magic number" — extending the app (new gestures, new model, different
# sequence length, etc.) should only ever require editing this section.


@dataclass(frozen=True)
class AppConfig:
    """Central configuration for the gesture recognition app."""

    # Model
    model_path: str = "action.keras"
    actions: tuple = ("hello", "thanks", "iloveyou")  # must match label_map order used in training
    sequence_length: int = 30  # frames per prediction window (must match training)

    # Prediction stability
    prediction_threshold: float = 0.80      # min confidence to accept a prediction at all
    stable_threshold: float = 0.90          # min *smoothed* confidence to commit to the sentence
    smoothing_window: int = 8               # frames averaged for probability smoothing
    majority_vote_window: int = 12          # frames considered for majority-vote stability check
    cooldown_seconds: float = 1.2           # min time between two different words being appended
    max_sentence_length: int = 5            # words kept on screen

    # MediaPipe
    min_detection_confidence: float = 0.5
    min_tracking_confidence: float = 0.5

    # Keypoint sizes (fixed by MediaPipe Holistic's landmark counts)
    pose_landmarks: int = 33
    face_landmarks: int = 468
    hand_landmarks: int = 21

    # UI colors (BGR, since OpenCV draws in BGR)
    palette: tuple = (
        (245, 117, 16),
        (117, 245, 16),
        (16, 117, 245),
        (245, 16, 117),
        (117, 16, 245),
    )
    banner_color: tuple = (32, 32, 32)
    text_color: tuple = (255, 255, 255)

    @property
    def keypoints_per_frame(self) -> int:
        """Total feature length per frame — used to build the zero-fallback vector."""
        return (
            self.pose_landmarks * 4
            + self.face_landmarks * 3
            + self.hand_landmarks * 3 * 2
        )


CONFIG = AppConfig()

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("gesture_app")

mp_holistic = mp.solutions.holistic
mp_drawing = mp.solutions.drawing_utils

# STUN server so streamlit-webrtc can negotiate a peer connection reliably,
# including when the app is deployed (not just localhost).
RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)


# --------------------------------------------------------------------------
# 2. MODEL LOADING (cached, with error handling)
# --------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading gesture recognition model...")
def load_gesture_model(model_path: str):
    """
    Load and cache the trained Keras model.

    Using st.cache_resource ensures the (potentially large) model is loaded
    into memory exactly once per Streamlit session, instead of on every
    script rerun — reruns happen constantly in Streamlit (e.g. on any
    widget interaction), so without caching this would reload the model
    from disk repeatedly, adding multi-second UI lag each time.
    """
    if not Path(model_path).exists():
        raise FileNotFoundError(
            f"Model file '{model_path}' not found. Place your trained "
            f"model in the app's working directory or update AppConfig.model_path."
        )
    try:
        return load_model(model_path)
    except Exception as exc:  # noqa: BLE001 - surface any Keras/TF load error to the UI
        raise RuntimeError(f"Failed to load model '{model_path}': {exc}") from exc


# --------------------------------------------------------------------------
# 3. MEDIAPIPE / KEYPOINT HELPERS
# --------------------------------------------------------------------------


def run_holistic_detection(image: np.ndarray, holistic_model) -> tuple[np.ndarray, "mp.solutions.holistic.Holistic"]:
    """
    Run MediaPipe Holistic on a single BGR frame.

    MediaPipe expects RGB input and performs best when the array is marked
    read-only during inference (its internal C++ backend skips a copy in
    that case), so we flip `writeable` off/on around the call — this is a
    real, measurable performance win, not just style.
    """
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image_rgb.flags.writeable = False
    results = holistic_model.process(image_rgb)
    image_rgb.flags.writeable = True
    image_bgr = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR)
    return image_bgr, results


def draw_landmarks(image: np.ndarray, results) -> None:
    """
    Draw pose, face, and hand landmarks on `image` in place.

    A small config-driven loop replaces four near-identical calls, so
    adding a new landmark group (e.g. a future MediaPipe feature) is a
    one-line change instead of a copy-pasted block.
    """
    landmark_groups = (
        # FACEMESH_CONTOURS (eyes, eyebrows, lips, face oval) instead of the
        # dense FACEMESH_TESSELATION — a visualization-only change. Face
        # detection and extract_keypoints() still use the full landmark set.
        (results.face_landmarks, mp_holistic.FACEMESH_CONTOURS, (80, 110, 10), (80, 255, 121), 1, 1),
        (results.pose_landmarks, mp_holistic.POSE_CONNECTIONS, (80, 22, 10), (80, 44, 121), 2, 4),
        (results.left_hand_landmarks, mp_holistic.HAND_CONNECTIONS, (121, 22, 76), (121, 44, 250), 2, 4),
        (results.right_hand_landmarks, mp_holistic.HAND_CONNECTIONS, (245, 117, 66), (245, 66, 230), 2, 4),
    )
    for landmarks, connections, dot_color, line_color, thickness, radius in landmark_groups:
        if landmarks is None:
            continue  # skip drawing calls entirely when nothing was detected (saves cycles)
        mp_drawing.draw_landmarks(
            image,
            landmarks,
            connections,
            mp_drawing.DrawingSpec(color=dot_color, thickness=thickness, circle_radius=radius),
            mp_drawing.DrawingSpec(color=line_color, thickness=thickness, circle_radius=max(1, radius - 2)),
        )


def extract_keypoints(results) -> np.ndarray:
    """
    Flatten MediaPipe Holistic results into a single fixed-length feature
    vector, using zero-vectors as a fallback whenever a landmark group is
    missing (e.g. hand out of frame). A fixed-length, None-safe output is
    required so every frame in a sequence has identical shape.
    """
    pose = (
        np.array([[r.x, r.y, r.z, r.visibility] for r in results.pose_landmarks.landmark]).flatten()
        if results.pose_landmarks
        else np.zeros(CONFIG.pose_landmarks * 4)
    )
    face = (
        np.array([[r.x, r.y, r.z] for r in results.face_landmarks.landmark]).flatten()
        if results.face_landmarks
        else np.zeros(CONFIG.face_landmarks * 3)
    )
    left_hand = (
        np.array([[r.x, r.y, r.z] for r in results.left_hand_landmarks.landmark]).flatten()
        if results.left_hand_landmarks
        else np.zeros(CONFIG.hand_landmarks * 3)
    )
    right_hand = (
        np.array([[r.x, r.y, r.z] for r in results.right_hand_landmarks.landmark]).flatten()
        if results.right_hand_landmarks
        else np.zeros(CONFIG.hand_landmarks * 3)
    )
    return np.concatenate([pose, face, left_hand, right_hand])


# --------------------------------------------------------------------------
# 4. PREDICTION STABILIZER
# --------------------------------------------------------------------------


class PredictionStabilizer:
    """
    Smooths raw per-frame model output into a stable, flicker-free signal.

    Combines three independent techniques, each addressing a different
    failure mode of raw per-frame predictions:

    1. Probability averaging (EMA-like moving average over a short window)
       - Reduces frame-to-frame noise in the softmax output itself.
    2. Majority voting over recent argmax predictions
       - Guards against a single anomalous frame flipping the displayed
         class, even if its probability briefly spikes.
    3. Confidence threshold + cooldown timer
       - Prevents the sentence from being updated unless the model is both
         confident *and* enough time has passed since the last change,
         avoiding a rapid word1-word2-word1 flicker in the sentence bar.
    """

    def __init__(self, config: AppConfig):
        self.config = config
        self.probability_history: Deque[np.ndarray] = deque(maxlen=config.smoothing_window)
        self.vote_history: Deque[int] = deque(maxlen=config.majority_vote_window)
        self.last_committed_action: Optional[str] = None
        self.last_commit_time: float = 0.0

    def update(self, raw_probabilities: np.ndarray) -> tuple[np.ndarray, int, float]:
        """
        Feed in one frame's raw softmax output.

        Returns:
            smoothed_probabilities: probability vector averaged over the window
            majority_class: the most frequent recent argmax class index
            majority_ratio: fraction of the vote window agreeing with majority_class
        """
        self.probability_history.append(raw_probabilities)
        smoothed = np.mean(self.probability_history, axis=0)

        self.vote_history.append(int(np.argmax(raw_probabilities)))
        votes = np.bincount(self.vote_history, minlength=len(self.config.actions))
        majority_class = int(np.argmax(votes))
        majority_ratio = votes[majority_class] / len(self.vote_history)

        return smoothed, majority_class, majority_ratio

    def should_commit(self, action_name: str, confidence: float, majority_ratio: float) -> bool:
        """
        Decide whether a prediction is stable and confident enough to be
        appended to the sentence, respecting the cooldown timer so words
        cannot flicker in and out rapidly.
        """
        now = time.time()
        confident_enough = confidence >= self.config.stable_threshold
        agrees_with_majority = majority_ratio >= 0.6
        cooldown_elapsed = (now - self.last_commit_time) >= self.config.cooldown_seconds
        is_new_word = action_name != self.last_committed_action

        if confident_enough and agrees_with_majority and cooldown_elapsed and is_new_word:
            self.last_committed_action = action_name
            self.last_commit_time = now
            return True
        return False


# --------------------------------------------------------------------------
# 5. VISUALIZATION HELPERS
# --------------------------------------------------------------------------


def draw_probability_bars(image: np.ndarray, probabilities: np.ndarray, actions: tuple, palette: tuple) -> np.ndarray:
    """Draw a horizontal confidence bar + percentage label per action."""
    for index, probability in enumerate(probabilities):
        color = palette[index % len(palette)]
        bar_length = int(probability * 150)
        y_top, y_bottom = 60 + index * 40, 90 + index * 40
        cv2.rectangle(image, (0, y_top), (bar_length, y_bottom), color, -1)
        cv2.putText(
            image,
            f"{actions[index]}: {probability * 100:.0f}%",
            (5, y_bottom - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            CONFIG.text_color,
            2,
            cv2.LINE_AA,
        )
    return image


def draw_sentence_banner(image: np.ndarray, sentence: List[str], fps: float) -> np.ndarray:
    """Draw the top status banner with the built sentence and live FPS."""
    width = image.shape[1]
    cv2.rectangle(image, (0, 0), (width, 40), CONFIG.banner_color, -1)
    cv2.putText(
        image,
        " ".join(sentence) if sentence else "...",
        (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        CONFIG.text_color,
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        image,
        f"FPS: {fps:.1f}",
        (width - 120, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 255, 0),
        2,
        cv2.LINE_AA,
    )
    return image


# --------------------------------------------------------------------------
# 6. VIDEO PROCESSOR (runs per-frame in a background thread via streamlit-webrtc)
# --------------------------------------------------------------------------


@dataclass
class SharedState:
    """
    Plain data holder exposed to the main Streamlit thread so the sidebar
    can display live status (current gesture, confidence, FPS) without the
    video callback needing to touch Streamlit widgets directly — st.* calls
    are not thread-safe to make from inside the webrtc callback thread.
    """

    current_action: str = "—"
    confidence: float = 0.0
    fps: float = 0.0
    sentence: list = field(default_factory=list)
    hand_detected: bool = False


class GestureVideoProcessor(VideoProcessorBase):
    """
    Per-frame video callback for streamlit-webrtc.

    Owns the MediaPipe Holistic instance, the rolling keypoint sequence
    buffer, and the PredictionStabilizer. All heavy work happens in
    `recv`, which streamlit-webrtc invokes on a dedicated background
    thread for every incoming video frame.
    """

    def __init__(self):
        self.config = CONFIG
        self.model = load_gesture_model(self.config.model_path)
        self.holistic = mp_holistic.Holistic(
            min_detection_confidence=self.config.min_detection_confidence,
            min_tracking_confidence=self.config.min_tracking_confidence,
        )
        self.sequence: Deque[np.ndarray] = deque(maxlen=self.config.sequence_length)
        self.stabilizer = PredictionStabilizer(self.config)
        self.sentence: Deque[str] = deque(maxlen=self.config.max_sentence_length)
        self.last_probabilities = np.zeros(len(self.config.actions))
        self._frame_times: Deque[float] = deque(maxlen=30)
        self.shared_state = SharedState()

    def _update_fps(self) -> float:
        now = time.time()
        self._frame_times.append(now)
        if len(self._frame_times) < 2:
            return 0.0
        elapsed = self._frame_times[-1] - self._frame_times[0]
        return (len(self._frame_times) - 1) / elapsed if elapsed > 0 else 0.0

    def recv(self, frame: av.VideoFrame) -> av.VideoFrame:
        try:
            image = frame.to_ndarray(format="bgr24")
        except Exception as exc:  # noqa: BLE001 - a malformed frame should never crash the stream
            logger.warning("Skipped invalid frame: %s", exc)
            return frame

        fps = self._update_fps()

        try:
            # Correct the raw camera frame to normal (non-mirrored) orientation
            # before any downstream processing. Doing this first — ahead of
            # MediaPipe detection, landmark drawing, and overlay text — means
            # landmarks stay aligned with what's displayed, and text/graphics
            # drawn afterward are never flipped/backwards.
            image = cv2.flip(image, 1)
            image, results = run_holistic_detection(image, self.holistic)
            draw_landmarks(image, results)

            self.shared_state.hand_detected = bool(
                results.left_hand_landmarks or results.right_hand_landmarks
            )

            keypoints = extract_keypoints(results)
            self.sequence.append(keypoints)

            if len(self.sequence) == self.config.sequence_length:
                # Only predict once the window is full — avoids wasted,
                # partially-populated inference calls on startup.
                model_input = np.expand_dims(np.array(self.sequence), axis=0)
                raw_probabilities = self.model.predict(model_input, verbose=0)[0]

                smoothed, majority_class, majority_ratio = self.stabilizer.update(raw_probabilities)
                self.last_probabilities = smoothed

                top_class = int(np.argmax(smoothed))
                top_confidence = float(smoothed[top_class])
                action_name = self.config.actions[top_class]

                self.shared_state.current_action = action_name
                self.shared_state.confidence = top_confidence

                if top_confidence >= self.config.prediction_threshold and self.stabilizer.should_commit(
                    action_name, top_confidence, majority_ratio
                ):
                    self.sentence.append(action_name)

            self.shared_state.sentence = list(self.sentence)
            self.shared_state.fps = fps

            image = draw_probability_bars(image, self.last_probabilities, self.config.actions, self.config.palette)
            image = draw_sentence_banner(image, list(self.sentence), fps)

        except Exception as exc:  # noqa: BLE001 - keep the stream alive even if one frame's inference fails
            logger.exception("Frame processing error: %s", exc)
            cv2.putText(image, "Processing error — see logs", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2, cv2.LINE_AA)

        return av.VideoFrame.from_ndarray(image, format="bgr24")

    def __del__(self):
        # Explicitly release the MediaPipe graph/context so repeated
        # session restarts (common during Streamlit development) don't
        # slowly leak native resources.
        try:
            self.holistic.close()
        except Exception:  # noqa: BLE001 - best-effort cleanup only
            pass


# --------------------------------------------------------------------------
# 7. STREAMLIT UI — DESIGN SYSTEM
# --------------------------------------------------------------------------
#
# Everything below is presentation only. No ML/WebRTC/inference code is
# referenced or altered — this section reads two things from SharedState
# (current_action, confidence, fps, hand_detected, sentence) that already
# existed before this redesign, and renders them.
#
# Layout: render_header() -> camera viewport (dominant) -> live readout
# (gesture / confidence / status pills) -> recognized sequence. The sidebar
# holds system/model reference info. Nothing here is fake — every element
# reflects a real, already-computed value from the pipeline.

ACCENT_SIGNAL = "#4FD1C5"   # teal — "the system is watching / live"
ACCENT_COMMIT = "#FFA94D"   # amber — "the system has decided"
ACCENT_DANGER = "#FF6B6B"

DESIGN_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600;700&family=Inter:wght@400;500;600&family=JetBrains+Mono:wght@400;500;700&display=swap');

:root {
    --bg-void: #0A0B0E;
    --bg-panel: #14161B;
    --bg-panel-raised: #1B1E24;
    --border-subtle: #262A31;
    --text-primary: #F1F2F4;
    --text-muted: #868D9B;
    --accent-signal: #4FD1C5;
    --accent-commit: #FFA94D;
    --accent-danger: #FF6B6B;
}

/* ---- base canvas ---- */
.stApp { background: var(--bg-void); }
.main .block-container {
    max-width: 1040px;
    padding-top: 1rem;
    padding-bottom: 3rem;
}
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }
h1, h2, h3 { font-family: 'Space Grotesk', sans-serif; }

/* ---- minimize streamlit chrome, keep sidebar toggle + header intact ---- */
/* Hide only the Deploy control (several testids across Streamlit versions) — never the whole toolbar. */
[data-testid="stAppDeployButton"] { display: none !important; }
.stDeployButton { display: none !important; }
#MainMenu { visibility: hidden; }
footer { visibility: hidden; }

/* Shrink the header bar itself rather than removing it, so the sidebar
   collapse/expand control (which lives inside stHeader) keeps working. */
[data-testid="stHeader"] {
    background: transparent;
    height: 2.25rem;
    min-height: 2.25rem;
}
[data-testid="stHeader"] [data-testid="stToolbar"] {
    padding-right: 0.4rem;
}
[data-testid="stDecoration"] { height: 0.15rem; }

/* The header reserves top padding on the main area and sidebar sized for
   the default (taller) header — rebalance it to match the shrunk header
   so there's no dead gap above the hero / SYSTEM section. */
section[data-testid="stSidebar"] > div:first-child { padding-top: 0.6rem; }

/* ---- product identity bar ---- */
.gi-hero {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 0.9rem 1.3rem;
    background: var(--bg-panel);
    border: 1px solid var(--border-subtle);
    border-radius: 14px;
    margin-bottom: 1.1rem;
}
.gi-hero-title {
    display: flex;
    align-items: baseline;
    gap: 0.6rem;
}
.gi-hero-title .mark { color: var(--accent-signal); font-size: 1.35rem; }
.gi-hero-title h1 {
    font-size: 1.05rem;
    font-weight: 600;
    letter-spacing: 0.02em;
    color: var(--text-primary);
    margin: 0;
}
.gi-hero-title .sub {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--text-muted);
    letter-spacing: 0.04em;
}
.gi-hero-badge {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--text-muted);
    letter-spacing: 0.03em;
}
.gi-hero-badge .dot { color: var(--accent-signal); }

/* ---- camera viewport (signature: reticle-frame) ---- */
.st-key-camera_viewport {
    position: relative;
    background: var(--bg-panel);
    border: 1px solid var(--border-subtle);
    border-radius: 18px;
    padding: 14px;
    overflow: hidden;
}
.reticle-corner {
    position: absolute;
    width: 22px;
    height: 22px;
    border: 2px solid var(--accent-signal);
    opacity: 0.55;
    z-index: 5;
    pointer-events: none;
    transition: opacity 0.4s ease, border-color 0.4s ease;
}
.reticle-live .reticle-corner { opacity: 0.95; }
.corner-tl { top: 10px; left: 10px; border-right: none; border-bottom: none; border-radius: 6px 0 0 0; }
.corner-tr { top: 10px; right: 10px; border-left: none; border-bottom: none; border-radius: 0 6px 0 0; }
.corner-bl { bottom: 10px; left: 10px; border-right: none; border-top: none; border-radius: 0 0 0 6px; }
.corner-br { bottom: 10px; right: 10px; border-left: none; border-top: none; border-radius: 0 0 6px 0; }

/* streamlit-webrtc's inner video/component box */
.st-key-camera_viewport iframe { border-radius: 10px; }

.gi-viewport-caption {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    color: var(--text-muted);
    text-align: center;
    margin-top: 0.55rem;
    letter-spacing: 0.03em;
}

/* ---- status pill row ---- */
.gi-pills { display: flex; gap: 0.6rem; flex-wrap: wrap; margin-top: 0.7rem; }
.gi-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    padding: 0.32rem 0.7rem;
    background: var(--bg-panel-raised);
    border: 1px solid var(--border-subtle);
    border-radius: 999px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--text-muted);
    letter-spacing: 0.02em;
}
.gi-pill .dot {
    width: 6px; height: 6px; border-radius: 50%;
    background: var(--border-subtle);
    box-shadow: none;
}
.gi-pill.on { color: var(--text-primary); }
.gi-pill.on .dot { background: var(--accent-signal); box-shadow: 0 0 6px var(--accent-signal); }
.gi-pill.off .dot { background: #4A4F58; }

/* ---- gesture readout card ---- */
.gi-readout {
    background: var(--bg-panel);
    border: 1px solid var(--border-subtle);
    border-radius: 18px;
    padding: 1.3rem 1.4rem;
    height: 100%;
    display: flex;
    flex-direction: column;
    gap: 0.9rem;
}
.gi-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    color: var(--text-muted);
    letter-spacing: 0.12em;
    text-transform: uppercase;
}
.gi-gesture-value {
    font-family: 'Space Grotesk', sans-serif;
    font-size: 2.3rem;
    font-weight: 700;
    color: var(--text-primary);
    line-height: 1.05;
    text-transform: uppercase;
    letter-spacing: 0.01em;
    word-break: break-word;
}
.gi-gesture-value.waiting { color: var(--text-muted); font-size: 1.5rem; }

.gi-meter-row {
    display: flex;
    align-items: center;
    gap: 0.6rem;
}
.gi-meter-track {
    flex: 1;
    height: 7px;
    border-radius: 4px;
    background: var(--bg-panel-raised);
    overflow: hidden;
    border: 1px solid var(--border-subtle);
}
.gi-meter-fill {
    height: 100%;
    border-radius: 4px;
    transition: width 0.25s ease, background 0.25s ease;
}
.gi-meter-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    font-weight: 500;
    color: var(--text-primary);
    min-width: 3.2rem;
    text-align: right;
}

/* ---- recognized sequence ---- */
.gi-sequence-wrap {
    background: var(--bg-panel);
    border: 1px solid var(--border-subtle);
    border-radius: 18px;
    padding: 1.1rem 1.3rem;
    margin-top: 1.1rem;
}
.gi-sequence-chips {
    display: flex;
    align-items: center;
    flex-wrap: wrap;
    gap: 0.5rem;
    margin-top: 0.55rem;
    min-height: 2.4rem;
}
.gi-chip {
    font-family: 'Space Grotesk', sans-serif;
    font-weight: 600;
    font-size: 0.95rem;
    color: var(--bg-void);
    background: var(--accent-commit);
    padding: 0.4rem 0.85rem;
    border-radius: 8px;
    letter-spacing: 0.01em;
    text-transform: uppercase;
}
.gi-chip-arrow { color: var(--text-muted); font-size: 0.9rem; }
.gi-sequence-empty {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: var(--text-muted);
}

/* ---- sidebar ---- */
section[data-testid="stSidebar"] { background: var(--bg-panel); border-right: 1px solid var(--border-subtle); }
.gi-sb-section {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    color: var(--accent-signal);
    letter-spacing: 0.12em;
    margin: 1.1rem 0 0.5rem 0;
}
.gi-sb-row {
    display: flex;
    justify-content: space-between;
    font-size: 0.85rem;
    color: var(--text-primary);
    padding: 0.25rem 0;
    border-bottom: 1px solid var(--border-subtle);
}
.gi-sb-row span:last-child { color: var(--text-muted); font-family: 'JetBrains Mono', monospace; font-size: 0.8rem; }
.gi-sb-gesture {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: var(--text-primary);
    padding: 0.2rem 0;
}
.gi-sb-step {
    display: flex;
    gap: 0.6rem;
    font-size: 0.82rem;
    color: var(--text-muted);
    padding: 0.3rem 0;
    line-height: 1.4;
}
.gi-sb-step .n {
    font-family: 'JetBrains Mono', monospace;
    color: var(--accent-signal);
    min-width: 1.1rem;
}
</style>
"""


def inject_design_system() -> None:
    st.markdown(DESIGN_CSS, unsafe_allow_html=True)


def render_header() -> None:
    st.markdown(
        """
        <div class="gi-hero">
            <div class="gi-hero-title">
                <span class="mark">⌁</span>
                <div>
                    <h1>GESTURE INTELLIGENCE</h1>
                    <div class="sub">MEDIAPIPE HOLISTIC → LSTM · REAL-TIME</div>
                </div>
            </div>
            <div class="gi-hero-badge"><span class="dot">●</span> MODEL LOADED</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_sidebar() -> None:
    """Redesigned sidebar — same information as before, restyled into clear sections."""
    with st.sidebar:
        st.markdown('<div class="gi-sb-section">SYSTEM</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="gi-sb-row"><span>Sequence window</span><span>{CONFIG.sequence_length} frames</span></div>
            <div class="gi-sb-row"><span>Prediction threshold</span><span>{CONFIG.prediction_threshold:.0%}</span></div>
            <div class="gi-sb-row"><span>Stable / commit threshold</span><span>{CONFIG.stable_threshold:.0%}</span></div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="gi-sb-section">MODEL</div>', unsafe_allow_html=True)
        st.markdown(
            f"""
            <div class="gi-sb-row"><span>Architecture</span><span>LSTM</span></div>
            <div class="gi-sb-row"><span>Landmark source</span><span>Holistic</span></div>
            <div class="gi-sb-row"><span>Classes</span><span>{len(CONFIG.actions)}</span></div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="gi-sb-section">SUPPORTED GESTURES</div>', unsafe_allow_html=True)
        for action in CONFIG.actions:
            st.markdown(f'<div class="gi-sb-gesture">→ {action}</div>', unsafe_allow_html=True)

        st.markdown('<div class="gi-sb-section">HOW TO USE</div>', unsafe_allow_html=True)
        steps = [
            "Click Start below the camera and allow access.",
            "Frame your hand(s) clearly in view.",
            "Perform one gesture and hold it steady.",
            "Watch it land in the recognized sequence.",
        ]
        for i, step in enumerate(steps, start=1):
            st.markdown(
                f'<div class="gi-sb-step"><span class="n">{i:02d}</span><span>{step}</span></div>',
                unsafe_allow_html=True,
            )


def render_camera_section():
    """
    Renders the camera viewport with a reticle-frame treatment and starts
    the webrtc stream. Returns the webrtc context untouched — no change to
    RTC configuration, media constraints, or the video processor factory.

    Uses st.container(key=...), which Streamlit exposes as a ".st-key-<key>"
    CSS class on the container's wrapper div (Streamlit >= 1.35). If you're
    on an older Streamlit, upgrade streamlit — streamlit-webrtc already
    requires a fairly recent release, so this should not add a new floor.
    """
    with st.container(key="camera_viewport"):
        st.markdown(
            '<div class="reticle-corner corner-tl"></div>'
            '<div class="reticle-corner corner-tr"></div>'
            '<div class="reticle-corner corner-bl"></div>'
            '<div class="reticle-corner corner-br"></div>',
            unsafe_allow_html=True,
        )
        webrtc_ctx = webrtc_streamer(
            key="gesture-recognition",
            video_processor_factory=GestureVideoProcessor,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={"video": True, "audio": False},
            async_processing=True,
        )
    return webrtc_ctx


def render_camera_caption(playing: bool) -> None:
    if playing:
        st.markdown(
            '<div class="gi-viewport-caption">LIVE — hold each gesture steady until it commits below</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            '<div class="gi-viewport-caption">Click START above to connect your camera</div>',
            unsafe_allow_html=True,
        )


def format_gesture_readout(action: str, confidence: float, playing: bool) -> str:
    """Builds the current-gesture + confidence-meter card as HTML."""
    if not playing:
        value_html = '<div class="gi-gesture-value waiting">STANDBY</div>'
        fill_width, fill_color, conf_text = 0, "var(--border-subtle)", "—"
    elif action == "—" or not action:
        value_html = '<div class="gi-gesture-value waiting">READING MOTION…</div>'
        fill_width, fill_color, conf_text = 0, "var(--border-subtle)", "0%"
    else:
        value_html = f'<div class="gi-gesture-value">{action}</div>'
        fill_width = max(0, min(100, int(confidence * 100)))
        fill_color = "var(--accent-commit)" if confidence >= CONFIG.stable_threshold else "var(--accent-signal)"
        conf_text = f"{confidence * 100:.0f}%"

    return f"""
    <div class="gi-readout">
        <div class="gi-label">Current Gesture</div>
        {value_html}
        <div class="gi-meter-row">
            <div class="gi-meter-track">
                <div class="gi-meter-fill" style="width:{fill_width}%; background:{fill_color};"></div>
            </div>
            <div class="gi-meter-value">{conf_text}</div>
        </div>
    </div>
    """


def format_status_pills(playing: bool, hand_detected: bool, fps: float) -> str:
    cam_class = "on" if playing else "off"
    hand_class = "on" if (playing and hand_detected) else "off"
    fps_text = f"{fps:.1f} FPS" if playing else "— FPS"
    return f"""
    <div class="gi-pills">
        <div class="gi-pill {cam_class}"><span class="dot"></span>CAMERA {"ACTIVE" if playing else "IDLE"}</div>
        <div class="gi-pill {hand_class}"><span class="dot"></span>HAND {"DETECTED" if hand_class == "on" else "NOT SEEN"}</div>
        <div class="gi-pill off"><span class="dot"></span>{fps_text}</div>
    </div>
    """


def format_sentence_chips(sentence: list) -> str:
    if not sentence:
        return """
        <div class="gi-sequence-wrap">
            <div class="gi-label">Recognized Sequence</div>
            <div class="gi-sequence-chips"><span class="gi-sequence-empty">Nothing committed yet — perform a gesture to begin.</span></div>
        </div>
        """
    chips = []
    for i, word in enumerate(sentence):
        if i > 0:
            chips.append('<span class="gi-chip-arrow">→</span>')
        chips.append(f'<span class="gi-chip">{word}</span>')
    return f"""
    <div class="gi-sequence-wrap">
        <div class="gi-label">Recognized Sequence</div>
        <div class="gi-sequence-chips">{''.join(chips)}</div>
    </div>
    """


def main() -> None:
    st.set_page_config(
        page_title="Gesture Intelligence",
        page_icon="⌁",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_design_system()
    render_header()
    render_sidebar()

    # Fail fast, visibly, if the model can't be loaded — rather than the
    # app silently breaking once a user clicks "Start".
    try:
        load_gesture_model(CONFIG.model_path)
    except (FileNotFoundError, RuntimeError) as exc:
        st.error(str(exc))
        st.stop()

    cam_col, readout_col = st.columns([1.55, 1], gap="medium")

    with cam_col:
        webrtc_ctx = render_camera_section()
        render_camera_caption(webrtc_ctx.state.playing)
        pills_placeholder = st.empty()
        pills_placeholder.markdown(
            format_status_pills(webrtc_ctx.state.playing, False, 0.0), unsafe_allow_html=True
        )

    with readout_col:
        readout_placeholder = st.empty()
        readout_placeholder.markdown(
            format_gesture_readout("—", 0.0, webrtc_ctx.state.playing), unsafe_allow_html=True
        )

    sentence_placeholder = st.empty()
    sentence_placeholder.markdown(format_sentence_chips([]), unsafe_allow_html=True)

    # Poll the processor's shared state to keep the live readout updated.
    #
    # Why a loop is needed: GestureVideoProcessor.recv() runs continuously on
    # a separate background thread managed by streamlit-webrtc, updating
    # shared_state every frame. But Streamlit's main script only executes
    # once per rerun (page load / widget interaction) - without this loop,
    # the readout below would be rendered exactly once and then sit frozen,
    # even though the camera feed and predictions keep updating live.
    # Polling every ~0.3s keeps the displayed gesture/confidence/FPS/sentence
    # in sync with what's actually happening in the background thread.
    if webrtc_ctx.state.playing and webrtc_ctx.video_processor:
        while webrtc_ctx.state.playing:
            state: SharedState = webrtc_ctx.video_processor.shared_state

            readout_placeholder.markdown(
                format_gesture_readout(state.current_action, state.confidence, True),
                unsafe_allow_html=True,
            )
            pills_placeholder.markdown(
                format_status_pills(True, state.hand_detected, state.fps), unsafe_allow_html=True
            )
            sentence_placeholder.markdown(format_sentence_chips(state.sentence), unsafe_allow_html=True)

            time.sleep(0.3)


if __name__ == "__main__":
    main()
    