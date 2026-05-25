import numpy as np
import mujoco

from ee_tracking.maths import skew


def site_transform_ew(
    data: mujoco.MjData,
    site_id: int,
) -> np.ndarray:
    """Return T_ew, the pose of site frame e relative to world frame w.

    T_ew maps coordinates expressed in the site/end-effector frame
    into world coordinates.
    """
    T_ew = np.eye(4)

    T_ew[:3, :3] = data.site_xmat[site_id].reshape(3, 3)
    T_ew[:3, 3] = data.site_xpos[site_id]

    return T_ew


def jacobian_se3_site(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    site_id: int,
) -> np.ndarray:
    """Return the spatial se(3) Jacobian of a MuJoCo site.

    Convention
    ----------
    Let T_ew be the pose of the site/end-effector frame relative to the world frame.

    This function returns Js such that

        xi_s = Js @ qvel

    where

        xi_s = [omega^w, v^w]

    and

        xi_s^ = Tdot_ew @ inv(T_ew).

    MuJoCo's site Jacobian gives

        p_dot = Jp @ qvel
        omega = Jr @ qvel

    where p_dot is the velocity of the site origin.

    The spatial Lie-algebra linear part is

        v = p_dot - omega cross p
          = p_dot + p cross omega.

    Therefore

        Js = [Jr;
              Jp + skew(p) @ Jr].
    """
    jacp = np.zeros((3, model.nv), dtype=float)
    jacr = np.zeros((3, model.nv), dtype=float)

    mujoco.mj_jacSite(
        model,
        data,
        jacp,
        jacr,
        site_id,
    )

    p = data.site_xpos[site_id].copy()

    jac_omega = jacr
    jac_v = jacp + skew(p) @ jacr

    return np.vstack([jac_omega, jac_v])