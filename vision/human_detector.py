"""Estimate how far the nearest person is, using an ordinary camera.

MediaPipe finds body and hand landmarks. It also gives their approximate size
in metres, so solvePnP can place them in 3D in front of the camera.

FIRST VERSION: distances are measured from the camera, so the camera must sit
next to the arm. The lens is not calibrated and body sizes are averages, so
expect errors of tens of percent.
"""
import threading
import time
import urllib.request
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions, vision

MODELS = Path(__file__).resolve().parent / "models"
URL = "https://storage.googleapis.com/mediapipe-models/"
POSE = "pose_landmarker/pose_landmarker_lite/float16/latest/pose_landmarker_lite.task"
HAND = "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
FOV = 60.0         # degrees, horizontal. PLACEHOLDER: calibrate the camera
HOLD = 1.0         # s, keep the last distance after losing sight of a person
MIN_CONTRAST = 8   # a covered or dark camera counts as no reading


def model_file(path):
    file = MODELS / Path(path).name
    if not file.exists():
        MODELS.mkdir(exist_ok=True)
        print("Downloading", file.name)
        part = file.with_suffix(".part")
        urllib.request.urlretrieve(URL + path, part)
        part.replace(file)
    return str(file)


class HumanDetector:
    def __init__(self):
        mode = vision.RunningMode.VIDEO
        self.pose = vision.PoseLandmarker.create_from_options(
            vision.PoseLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_file(POSE)),
                running_mode=mode, num_poses=2))
        self.hand = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=model_file(HAND)),
                running_mode=mode, num_hands=4))
        self.last_seen = -np.inf
        self.last_distance = np.inf

    def close(self):
        self.pose.close()
        self.hand.close()

    def _locate(self, landmarks, world, size, min_visibility):
        """Pixel positions, and 3D positions (m) in the camera frame or None."""
        width, height = size
        pixels = np.array([[p.x * width, p.y * height] for p in landmarks])
        if min_visibility:
            good = np.array([(p.visibility or 0) > min_visibility
                             for p in landmarks])
        else:
            good = np.ones(len(pixels), dtype=bool)
        good &= np.all((pixels >= 0) & (pixels < [width, height]), axis=1)
        pixels = pixels[good]
        if len(pixels) < 6:
            return pixels, None
        body = np.array([[p.x, p.y, p.z] for p in world])[good]
        focal = width / 2 / np.tan(np.radians(FOV / 2))
        camera = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
        ok, rvec, tvec = cv2.solvePnP(body, pixels, camera, None,
                                      flags=cv2.SOLVEPNP_SQPNP)
        if not ok:
            return pixels, None
        points = body @ cv2.Rodrigues(rvec)[0].T + tvec.ravel()
        return pixels, points if np.median(points[:, 2]) > 0 else None

    def detect(self, frame, seconds):
        """Return (distance, pixels) for a BGR frame; `seconds` must increase.

        distance: metres to the nearest person, inf if nobody was seen
        recently, None if the image is unusable.
        """
        if frame.std() < MIN_CONTRAST:
            return None, []
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        stamp = int(seconds * 1000)
        pose = self.pose.detect_for_video(image, stamp)
        hand = self.hand.detect_for_video(image, stamp)
        size = frame.shape[1], frame.shape[0]
        found = [self._locate(a, b, size, 0.5) for a, b in
                 zip(pose.pose_landmarks, pose.pose_world_landmarks)]
        found += [self._locate(a, b, size, None) for a, b in
                  zip(hand.hand_landmarks, hand.hand_world_landmarks)]

        pixels = [p for p, _ in found if len(p)]
        distances = [np.linalg.norm(xyz, axis=1).min()
                     for _, xyz in found if xyz is not None]
        if distances:
            self.last_seen = seconds
            self.last_distance = float(min(distances))
        elif pixels:
            # someone is there but cannot be measured: assume the worst
            self.last_seen, self.last_distance = seconds, 0.0
        elif seconds - self.last_seen > HOLD:
            self.last_distance = np.inf
        return self.last_distance, pixels


class CameraWatcher:
    """Runs the detector in the background so the arm control never waits."""

    def __init__(self, index=0):
        self.detector = HumanDetector()
        self.capture = cv2.VideoCapture(index)
        if not self.capture.isOpened():
            self.detector.close()
            raise RuntimeError(f"cannot open camera {index}")
        self.lock = threading.Lock()
        self.reading = None  # distance not yet collected
        self.view = None     # last frame with the landmarks drawn
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        start = time.perf_counter()
        while self.running:
            ok, frame = self.capture.read()
            if not ok:
                time.sleep(0.05)
                continue
            distance, people = self.detector.detect(
                frame, time.perf_counter() - start)
            for x, y in (p for person in people for p in person):
                cv2.circle(frame, (int(x), int(y)), 4, (0, 255, 255), -1)
            with self.lock:
                self.reading, self.view = distance, frame

    def new_distance(self):
        """The newest distance, or None if there is no new reading."""
        with self.lock:
            distance, self.reading = self.reading, None
        return distance

    def close(self):
        self.running = False
        self.thread.join(timeout=5)
        self.capture.release()
        self.detector.close()
