"""Inverse kinematics (damped least squares) for the RoboGrip arm."""
import mujoco
import numpy as np

ARM_JOINTS = ["base_yaw", "shoulder", "elbow", "wrist_pitch"]
DOWN = np.array([0.0, 0.0, -1.0])


def solve_ik(model, target, iters=200, tol=1e-3):
    """Joint angles that put the grasp point at `target`, gripper pointing down.

    Returns the 4 angles in ARM_JOINTS order, or None if it cannot reach.
    """
    data = mujoco.MjData(model)  # scratch copy, the simulation is not touched
    qadr = [model.joint(n).qposadr[0] for n in ARM_JOINTS]
    dadr = [model.joint(n).dofadr[0] for n in ARM_JOINTS]
    low = np.array([model.joint(n).range[0] for n in ARM_JOINTS])
    high = np.array([model.joint(n).range[1] for n in ARM_JOINTS])
    site = model.site("grasp_point").id

    q = np.array([np.arctan2(target[1], target[0]), 0.6, 1.2, 1.3])
    q = np.clip(q, low, high)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))

    for _ in range(iters):
        data.qpos[qadr] = q
        mujoco.mj_forward(model, data)
        hand_axis = data.site_xmat[site].reshape(3, 3)[:, 2]
        pos_err = target - data.site_xpos[site]
        rot_err = np.cross(hand_axis, DOWN)
        if np.linalg.norm(pos_err) < tol and np.linalg.norm(rot_err) < 0.02:
            return q
        mujoco.mj_jacSite(model, data, jacp, jacr, site)
        J = np.vstack([jacp[:, dadr], 0.1 * jacr[:, dadr]])
        err = np.concatenate([pos_err, 0.1 * rot_err])
        dq = J.T @ np.linalg.solve(J @ J.T + 1e-5 * np.eye(6), err)
        q = np.clip(q + np.clip(dq, -0.2, 0.2), low, high)
    return None