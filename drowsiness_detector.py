"""
Real-time Driver Drowsiness Detection (Windows).

Uses MediaPipe Face Landmarker (the successor to Face Mesh) to find the eyes,
computes the Eye Aspect Ratio (EAR), and sounds a looping alarm when the eyes
stay closed for several consecutive frames. Press 'q' to quit.

This is a learning project, not a certified safety device.
"""

import os
import sys
import tempfile
import time
import urllib.request
import wave
import winsound  # Built into Python on Windows

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

# ---------------- Settings you can tune ----------------
EAR_THRESHOLD = 0.25   # Below this, the eyes count as closed
CONSEC_FRAMES = 20     # Closed frames in a row before the alarm||Change here to change the close time for drowsiness detection

CAMERA_INDEX = 0

MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "face_landmarker.task")

# Six points per eye, ordered p1..p6:
# p1/p4 = eye corners, p2/p3 = upper lid, p6/p5 = lower lid
RIGHT_EYE_EAR = [33, 160, 158, 133, 153, 144]
LEFT_EYE_EAR = [362, 385, 387, 263, 373, 380]

# Full eye outlines, used only for drawing
RIGHT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155,
                     133, 173, 157, 158, 159, 160, 161, 246]
LEFT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249,
                    263, 466, 388, 387, 386, 385, 384, 398]

GREEN = (0, 255, 0)    # OpenCV colours are BGR
RED = (0, 0, 255)
YELLOW = (0, 255, 255)


class Alarm:
    """Looping, non-blocking alarm built on winsound."""

    def __init__(self):
        self.playing = False
        self.path = os.path.join(tempfile.gettempdir(), "drowsy_alarm.wav")
        self._create_wav()

    def _create_wav(self, freq=1000, rate=44100):
        # 0.3 s beep followed by 0.2 s of silence
        t = np.arange(int(rate * 0.3)) / rate
        beep = (0.8 * 32767 * np.sin(2 * np.pi * freq * t)).astype(np.int16)
        samples = np.concatenate([beep, np.zeros(int(rate * 0.2), np.int16)])
        with wave.open(self.path, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)  # 16-bit
            f.setframerate(rate)
            f.writeframes(samples.tobytes())

    def start(self):
        if not self.playing:  # Don't restart the sound on every frame
            winsound.PlaySound(self.path, winsound.SND_FILENAME
                               | winsound.SND_ASYNC | winsound.SND_LOOP)
            self.playing = True

    def stop(self):
        if self.playing:
            winsound.PlaySound(None, 0)
            self.playing = False


def load_model():
    """Download the model on first run, then return its bytes."""
    if not os.path.exists(MODEL_PATH):
        print("Downloading face landmark model (first run only)...")
        partial = MODEL_PATH + ".part"
        urllib.request.urlretrieve(MODEL_URL, partial)
        os.replace(partial, MODEL_PATH)  # Never leave a half-written model
    with open(MODEL_PATH, "rb") as f:
        return f.read()


def eye_aspect_ratio(points):
    """EAR = (|p2-p6| + |p3-p5|) / (2 * |p1-p4|)."""
    p1, p2, p3, p4, p5, p6 = points
    horizontal = np.linalg.norm(p1 - p4)
    if horizontal == 0:
        return 0.0
    vertical = np.linalg.norm(p2 - p6) + np.linalg.norm(p3 - p5)
    return vertical / (2.0 * horizontal)


def to_pixels(landmarks, indices, width, height):
    """Convert normalised landmarks to pixel coordinates.
    This matters: EAR is distorted if x and y are left normalised."""
    return np.array([(landmarks[i].x * width, landmarks[i].y * height)
                     for i in indices], dtype=np.float32)


def put_text(frame, text, position, colour, scale=0.8):
    # A dark outline keeps text readable on bright backgrounds
    for c, thickness in ((0, 0, 0), 4), (colour, 2):
        cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX,
                    scale, c, thickness, cv2.LINE_AA)


def main():
    try:
        options = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_buffer=load_model()),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=1)
    except OSError as error:
        sys.exit(f"ERROR: could not get the model: {error}")

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        cap.release()
        sys.exit("ERROR: could not open the webcam. Close other apps using it "
                 "and check Windows camera privacy settings.")

    alarm = Alarm()
    closed_frames = 0
    drowsy = False
    start = time.monotonic()
    last_ms = -1
    window = "Driver Drowsiness Detection"

    try:
        with vision.FaceLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = cap.read()
                if not ok:
                    print("ERROR: could not read a frame from the webcam.")
                    break

                frame = cv2.flip(frame, 1)  # Mirror view
                height, width = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

                # VIDEO mode needs strictly increasing timestamps
                last_ms = max(int((time.monotonic() - start) * 1000),
                              last_ms + 1)
                result = landmarker.detect_for_video(image, last_ms)

                if result.face_landmarks:
                    face = result.face_landmarks[0]
                    ears = [eye_aspect_ratio(to_pixels(face, idx, width, height))
                            for idx in (LEFT_EYE_EAR, RIGHT_EYE_EAR)]
                    ear = sum(ears) / 2.0

                    for contour in (LEFT_EYE_CONTOUR, RIGHT_EYE_CONTOUR):
                        pts = to_pixels(face, contour, width, height)
                        cv2.polylines(frame, [pts.astype(np.int32)], True,
                                      GREEN, 1, cv2.LINE_AA)

                    if ear < EAR_THRESHOLD:
                        closed_frames += 1
                        if closed_frames >= CONSEC_FRAMES:
                            drowsy = True
                    else:  # Eyes open: reset everything
                        closed_frames = 0
                        drowsy = False

                    put_text(frame, f"EAR: {ear:.3f}", (20, 40), YELLOW)
                else:
                    # If already drowsy, keep alarming (the head may have
                    # dropped out of view). Otherwise, reset the count.
                    if not drowsy:
                        closed_frames = 0
                    put_text(frame, "NO FACE DETECTED", (20, 40), YELLOW)

                if drowsy:
                    alarm.start()
                    put_text(frame, "DROWSY - WAKE UP!", (20, 80), RED, 1.0)
                else:
                    alarm.stop()
                    if result.face_landmarks:
                        put_text(frame, "ALERT", (20, 80), GREEN, 1.0)

                put_text(frame, "Press 'q' to quit", (20, height - 20),
                         YELLOW, 0.6)
                cv2.imshow(window, frame)

                key = cv2.waitKey(1) & 0xFF
                closed = cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
                if key == ord("q") or closed:
                    break
    finally:  # Runs on normal exit, errors and Ctrl+C
        alarm.stop()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
