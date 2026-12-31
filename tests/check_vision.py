"""Check human detection on a sample photo, without using the webcam.

python tests/check_vision.py [--save annotated.jpg]
"""
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np

from vision.human_detector import HOLD, MODELS, HumanDetector

PHOTO = "https://storage.googleapis.com/mediapipe-assets/pose.jpg"

detector = HumanDetector()
file = MODELS / "sample_pose.jpg"
if not file.exists():
    urllib.request.urlretrieve(PHOTO, file)
photo = cv2.imread(str(file))
print("photo size", photo.shape[1], "x", photo.shape[0])

# a covered camera is no reading, an empty scene is "nobody"
noise = np.random.default_rng(0).integers(0, 60, photo.shape, np.uint8)
assert detector.detect(np.zeros_like(photo), 0.1)[0] is None
assert detector.detect(noise, 0.2)[0] == np.inf
print("PASS covered camera and empty scene")

distance, people = detector.detect(photo, 1.0)
assert people and 0.3 < distance < 10
print(f"PASS person found, about {distance:.2f} m away")
if "--save" in sys.argv:
    view = photo.copy()
    for x, y in (p for person in people for p in person):
        cv2.circle(view, (int(x), int(y)), 5, (0, 255, 255), -1)
    cv2.imwrite(sys.argv[sys.argv.index("--save") + 1], view)

# losing the person must not mean "nobody" straight away
assert detector.detect(noise, 1.0 + HOLD / 2)[0] < 10
assert detector.detect(noise, 1.1 + HOLD * 2)[0] == np.inf
print("PASS last distance is held briefly")
detector.close()

# half the size in the image should mean about twice as far
detector = HumanDetector()
h, w = photo.shape[:2]
small = np.full_like(photo, int(photo.mean()))
small[h // 4:h // 4 + h // 2, w // 4:w // 4 + w // 2] = cv2.resize(
    photo, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
far, _ = detector.detect(small, 1.0)
print(f"half-size person: {far:.2f} m, ratio {far / distance:.2f} (ideal 2)")
assert 1.5 < far / distance < 2.6

times = []
for i in range(30):
    tick = time.perf_counter()
    detector.detect(photo, 2.0 + i / 30)
    times.append(1000 * (time.perf_counter() - tick))
print(f"PASS size check; detection takes {np.median(times):.0f} ms per frame")
detector.close()
