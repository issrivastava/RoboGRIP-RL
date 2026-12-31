import cv2
import gymnasium
import mediapipe
import mujoco
import serial
import stable_baselines3
import torch

print("PyTorch:", torch.__version__)
print("GPU available:", torch.cuda.is_available())
print("MuJoCo:", mujoco.__version__)
print("ArUco available:", hasattr(cv2, "aruco"))

xml = """
<mujoco>
  <worldbody>
    <body pos="0 0 1">
      <freejoint/>
      <geom type="box" size="0.015 0.015 0.015"/>
    </body>
  </worldbody>
</mujoco>
"""
model = mujoco.MjModel.from_xml_string(xml)
data = mujoco.MjData(model)
for _ in range(100):
    mujoco.mj_step(model, data)
print("Cube height after falling:", round(float(data.qpos[2]), 3))