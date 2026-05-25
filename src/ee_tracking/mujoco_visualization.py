from __future__ import annotations

import mujoco
import numpy as np


def add_segment(scene, p0, p1, rgba, radius=0.006) -> None:
    """Add a coloured capsule segment to a MuJoCo viewer user scene."""
    if scene.ngeom >= len(scene.geoms):
        return

    p0 = np.asarray(p0, dtype=float).reshape(3)
    p1 = np.asarray(p1, dtype=float).reshape(3)
    rgba = np.asarray(rgba, dtype=np.float32).reshape(4)

    geom = scene.geoms[scene.ngeom]

    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        np.zeros(3),
        np.zeros(3),
        np.eye(3).reshape(-1),
        rgba,
    )

    mujoco.mjv_connector(
        geom,
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        radius,
        p0,
        p1,
    )

    scene.ngeom += 1


def add_frame(scene, T_aw, length=0.12, radius=0.006, alpha=1.0) -> None:
    """Draw a coordinate frame.

    T_aw is the pose of frame a relative to world frame w.
    It maps a-coordinates to world-coordinates.
    """
    T_aw = np.asarray(T_aw, dtype=float).reshape(4, 4)

    R_aw = T_aw[:3, :3]
    p_aw = T_aw[:3, 3]

    x_axis = R_aw[:, 0]
    y_axis = R_aw[:, 1]
    z_axis = R_aw[:, 2]

    add_segment(
        scene,
        p_aw,
        p_aw + length * x_axis,
        rgba=[1.0, 0.0, 0.0, alpha],
        radius=radius,
    )

    add_segment(
        scene,
        p_aw,
        p_aw + length * y_axis,
        rgba=[0.0, 1.0, 0.0, alpha],
        radius=radius,
    )

    add_segment(
        scene,
        p_aw,
        p_aw + length * z_axis,
        rgba=[0.0, 0.0, 1.0, alpha],
        radius=radius,
    )