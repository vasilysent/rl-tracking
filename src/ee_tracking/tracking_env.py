from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

from ee_tracking.geometric_spring import diagonal_costiffness
from ee_tracking.maths import as_row, rotation_6d, so3_log
from ee_tracking.mujoco_kinematics import site_transform_ew
from ee_tracking.nominal_controller import compute_fixed_target_spring_torque
from ee_tracking.trajectories import CircleTrajectory, FigureEightTrajectory, RotatingTarget


@dataclass
class ResidualTrackingConfig:
    """Configuration for the first residual-wrench tracking environment.

    This is deliberately simple. We can later move these values to YAML.
    """

    q_home: np.ndarray = field(
        default_factory=lambda: np.array(
            [
                0.0,
                -1.5708,
                1.5708,
                -1.5708,
                -1.5708,
                0.0,
            ],
            dtype=float,
        )
    )

    ee_site_name: str = "attachment_site"

    control_dt: float = 0.02
    episode_duration: float = 8.0

    # Trajectory family: "circle" or "figure_eight". The shape parameters below
    # (radius/size, period, plane) and the randomisation are shared across both.
    trajectory_type: str = "circle"

    circle_radius: float = 0.06
    circle_period: float = 5.0
    circle_plane: str = "yz"

    target_base_offset_world: np.ndarray = field(
        default_factory=lambda: np.array([0.0, 0.0, 0.0], dtype=float)
    )

    target_rotation_offset: np.ndarray = field(
        default_factory=lambda: np.eye(3, dtype=float)
    )

    k_trans: float = 25.0
    k_rot: float = 0.5
    k_coupling: float = 0.0

    d_trans: float = 5.0
    d_rot: float = 0.3

    joint_damping: np.ndarray = field(
        default_factory=lambda: np.array([2.5, 1.8, 1.0, 0.8, 0.5, 0.3], dtype=float)
    )

    max_mu: float = 5.0
    max_phi: float = 20.0

    # Joint-limit safety layer. An undelayed reflex torque, added on top of the
    # (delayed) command and gravity comp, that keeps joints off their position
    # limits: a repulsive spring that ramps up inside a buffer band of width
    # `joint_limit_rho` (rad) before each limit, plus one-sided damping that
    # opposes motion *toward* the limit only. Both gains scale with each joint's
    # actuator force limit, so authority matches joint strength. It is zero
    # outside the buffer, so normal tracking is unaffected.
    joint_limit_safety: bool = True
    joint_limit_rho: float = 0.17          # buffer half-width (~10 deg)
    joint_limit_k_rep: float = 1.0         # repulsive: frac of force-limit at the stop
    joint_limit_k_damp: float = 0.3        # one-sided damping: frac of force-limit per rad/s

    residual_mu_scale: float = 1.0
    residual_phi_scale: float = 5.0

    preview_steps: int = 3

    # Spacing between preview lookahead points, in seconds. 0 means use one
    # control step (the legacy dense preview). A larger value gives a longer
    # lookahead horizon, which helps anticipate curvature on non-circular paths.
    preview_dt: float = 0.0

    # Include the periodic phase (sin/cos) in the observation. This is specific
    # to a single periodic shape; turn it off for shape-agnostic tracking so the
    # policy relies on the preview instead.
    include_phase: bool = True

    # Include the current world-frame target linear acceleration (3 numbers) in
    # the observation. This hands the policy the feedforward signal it would
    # otherwise have to infer: a PD + velocity-FF nominal controller lags an
    # accelerating target, and the figure-eight cross axis peaks at 4x the slow
    # axis's acceleration. Default off.
    include_target_accel: bool = False

    # Rotational lookahead, the orientation analogue of the position preview/
    # accel above. The policy currently anticipates position (preview + linear
    # accel) but only *reacts* to orientation. These add: the future target
    # orientations relative to the current EE (6D each, one per preview step),
    # and the current target angular velocity in the EE frame. Both are constant/
    # zero for fixed-orientation trajectories, so they only matter once training
    # includes rotating targets. Default off.
    include_orientation_preview: bool = False
    include_target_omega: bool = False

    # Observation scaling.
    q_scale: float = np.pi
    qvel_scale: float = 5.0
    position_scale: float = 0.25
    omega_scale: float = 2.0
    linear_twist_scale: float = 0.5
    # Target acceleration is O(0.06) m/s^2 for the circles and peaks ~0.165 on
    # the figure-eight fast axis; 0.2 puts the typical value near unity.
    accel_scale: float = 0.2

    # Reward weights.
    reward_position: float = 80.0
    reward_rotation: float = 1.0
    reward_twist: float = 0.2
    reward_action: float = 0.01
    reward_delta_action: float = 0.02
    reward_tau_rl: float = 1e-4
    reward_positive_power_rl: float = 0.0

    # Cap the position error (m) used in the position cost, so a huge error
    # (e.g. an unreachable target) saturates instead of dominating every other
    # term. Below the cap the cost is the usual reward_position * err^2; at/above
    # it the cost is flat at reward_position * cap^2. <=0 disables the cap.
    reward_position_cap: float = 0.10

    # Soft penalty for approaching a joint position limit: sum over joints of
    # softplus((onset - d)/width), where d is the distance (rad) to the nearest
    # limit. ~0 until a joint comes within ~onset of a stop, then ramps smoothly.
    # Discourages limit proximity in the reward, above the hard reflex layer.
    reward_joint_limit: float = 0.5
    joint_limit_cost_onset: float = 0.5    # rad from a limit where the penalty begins (~29 deg)
    joint_limit_cost_width: float = 0.1    # rad, softplus knee width

    randomise_circle: bool = False

    circle_radius_min: float = 0.07
    circle_radius_max: float = 0.13

    circle_speed_min: float = 0.065
    circle_speed_max: float = 0.095

    circle_plane_choices: tuple[str, ...] = ("yz",)

    randomise_circle_phase: bool = True

    # If non-empty, the trajectory shape is sampled per episode from this list
    # (e.g. ("circle", "figure_eight")), overriding ``trajectory_type``. Used to
    # train a single policy across multiple trajectory families.
    trajectory_type_choices: tuple[str, ...] = ()

    # Figure-eight size relative to the circle radius. A figure-eight reaches
    # only ~1.25*size from its centre while a circle reaches 2*radius, so at
    # equal size the eight is the smaller shape; scaling up (>1) gives it a
    # comparable workspace footprint. The period is scaled too, so the traversal
    # speed is unchanged (bigger eight, same speed, longer cycle).
    figure_eight_size_scale: float = 1.0

    # Rotating targets: when on, each episode also spins the target orientation
    # about a random world axis, phi(t)=amp*sin(2 pi t/rot_period), wrapping the
    # position trajectory in a RotatingTarget. amp (rad) and rot_period (s) are
    # sampled per episode. Default off (fixed orientation). Pair with
    # include_orientation_preview / include_target_omega so the policy can observe it.
    randomise_orientation: bool = False
    orientation_amp_min: float = 0.2       # rad (~11 deg)
    orientation_amp_max: float = 0.6       # rad (~34 deg)
    orientation_period_min: float = 4.0    # s
    orientation_period_max: float = 10.0   # s

    # Unreachable trajectories: a fraction of episodes use an oversized radius so
    # parts of the path leave the workspace, teaching the policy to saturate and
    # then recover when the target returns to reachable space. The radius is
    # clamped per plane so the lowest point of the path stays >= floor_clearance
    # above the ground (z=0) -- the target never dips toward the floor.
    unreachable_fraction: float = 0.0
    unreachable_radius_min: float = 0.20
    unreachable_radius_max: float = 0.35
    floor_clearance: float = 0.05          # m, min target height above z=0

    # Control delay (actuation latency), in whole control steps.
    # The applied torque is held back by a per-episode delay sampled uniformly
    # from {min, ..., max} inclusive, so delay = 0 (no latency) is possible.
    control_delay_min_steps: int = 0
    control_delay_max_steps: int = 0

    # Length of the in-flight torque queue exposed in the observation, padded to
    # this many steps (0 = do not observe the queue, the no-delay default). This
    # restores the Markov property under delay and is kept independent of the
    # sampling range above so a policy's observation size stays fixed even when
    # the delay is pinned for evaluation.
    delay_obs_steps: int = 0


class ResidualTrackingEnv(gym.Env):
    """Gymnasium environment for residual end-effector wrench learning.

    Action
    ------
    a in [-1, 1]^6.

    It is converted to a residual end-effector-frame covector:

        W_RL^e = [s_mu a[:3], s_phi a[3:]].

    Observation
    -----------
    A manually scaled feature vector containing robot state, relative pose,
    relative twist, nominal covectors, previous action, phase, and target preview.

    Reward
    ------
    Dense tracking reward. Penalizes position error, orientation error,
    relative twist, residual action size, residual action change, and residual
    torque size.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        model_xml: str | Path,
        config: ResidualTrackingConfig | None = None,
    ):
        super().__init__()

        self.model_xml = Path(model_xml)
        self.cfg = config or ResidualTrackingConfig()

        self.model = mujoco.MjModel.from_xml_path(str(self.model_xml))
        self.data = mujoco.MjData(self.model)

        if self.model.nu != self.model.nv:
            raise RuntimeError(
                "This environment assumes one direct torque actuator per DoF. "
                f"Got nu={self.model.nu}, nv={self.model.nv}."
            )

        self.site_id = mujoco.mj_name2id(
            self.model,
            mujoco.mjtObj.mjOBJ_SITE,
            self.cfg.ee_site_name,
        )

        if self.site_id < 0:
            raise RuntimeError(f"Could not find site {self.cfg.ee_site_name!r}")

        self.frame_skip = max(
            1,
            int(round(self.cfg.control_dt / self.model.opt.timestep)),
        )

        self.control_dt = self.frame_skip * self.model.opt.timestep

        self.Go, self.Gt, self.Gc = diagonal_costiffness(
            k_rot=self.cfg.k_rot,
            k_trans=self.cfg.k_trans,
            k_coupling=self.cfg.k_coupling,
        )

        self.D_e = np.diag(
            [
                self.cfg.d_rot,
                self.cfg.d_rot,
                self.cfg.d_rot,
                self.cfg.d_trans,
                self.cfg.d_trans,
                self.cfg.d_trans,
            ]
        )

        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(6,),
            dtype=np.float32,
        )

        # Per-joint torque scale for the observed delay queue, taken from the
        # actuator force limits (e.g. 150 Nm for the big joints, 28 Nm for the
        # wrists). Unlimited actuators (force limit <= 0) are left unscaled.
        force_range = self.model.actuator_forcerange.copy()
        tau_scale = np.maximum(np.abs(force_range[:, 0]), np.abs(force_range[:, 1]))
        tau_scale[tau_scale <= 0.0] = 1.0
        self._tau_obs_scale = tau_scale

        self._delay_obs_steps = max(0, int(self.cfg.delay_obs_steps))
        self._delay_obs_dim = self.model.nu * self._delay_obs_steps

        # Preview lookahead spacing (seconds); default to one control step.
        self._preview_dt = (
            float(self.cfg.preview_dt) if self.cfg.preview_dt > 0.0 else self.control_dt
        )
        self._phase_dim = 2 if self.cfg.include_phase else 0
        self._accel_dim = 3 if self.cfg.include_target_accel else 0
        self._ori_preview_dim = 6 * self.cfg.preview_steps if self.cfg.include_orientation_preview else 0
        self._target_omega_dim = 3 if self.cfg.include_target_omega else 0

        # Actuator control limits, used to clip the total applied torque
        # (gravity term + delayed command). Unlimited actuators get +-inf.
        ctrl_limited = self.model.actuator_ctrllimited.astype(bool)
        self._ctrl_low = self.model.actuator_ctrlrange[:, 0].copy()
        self._ctrl_high = self.model.actuator_ctrlrange[:, 1].copy()
        self._ctrl_low[~ctrl_limited] = -np.inf
        self._ctrl_high[~ctrl_limited] = np.inf

        # Per-actuator joint-limit data for the safety layer. Each actuator drives
        # one joint (nu == nv, checked above); pull that joint's qpos/dof address,
        # position range, and force-limit magnitude. The mask selects joints that
        # actually have finite position limits (the only ones to repel from).
        jids = self.model.actuator_trnid[:, 0]
        self._jl_qadr = self.model.jnt_qposadr[jids].copy()
        self._jl_vadr = self.model.jnt_dofadr[jids].copy()
        self._jl_lo = self.model.jnt_range[jids, 0].copy()
        self._jl_hi = self.model.jnt_range[jids, 1].copy()
        fr = self.model.actuator_forcerange
        self._jl_fr = np.maximum(np.abs(fr[:, 0]), np.abs(fr[:, 1]))
        self._jl_fr[self._jl_fr <= 0.0] = 0.0
        self._jl_mask = (
            self.model.jnt_limited[jids].astype(bool)
            & np.isfinite(self._jl_lo)
            & np.isfinite(self._jl_hi)
        )

        self.obs_dim = (
            6  # q
            + 6  # qdot
            + 3  # relative translation p_ev
            + 6  # relative rotation 6D
            + 6  # relative twist xi_rel_e
            + 6  # W_spring^e
            + 6  # W_damp^e
            + 6  # previous action
            + self._phase_dim  # phase sin/cos (optional)
            + 3 * self.cfg.preview_steps  # future target positions relative to ee
            + self._accel_dim  # current target linear acceleration (optional)
            + self._ori_preview_dim  # future target orientations relative to ee (optional)
            + self._target_omega_dim  # current target angular velocity in ee frame (optional)
            + self._delay_obs_dim  # padded in-flight torque queue
        )

        self.observation_space = spaces.Box(
            low=-100.0,
            high=100.0,
            shape=(self.obs_dim,),
            dtype=np.float32,
        )

        self.prev_action = np.zeros(6, dtype=float)
        self.trajectory: CircleTrajectory | None = None

        self._delay_steps = 0
        self._tau_buffer: list[np.ndarray] = []

    # -------------------------------------------------------------------------
    # Reset and target construction
    # -------------------------------------------------------------------------

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        mujoco.mj_resetData(self.model, self.data)

        self.data.qpos[:] = self.cfg.q_home
        self.data.qvel[:] = 0.0
        self.data.ctrl[:] = 0.0

        mujoco.mj_forward(self.model, self.data)

        self.prev_action[:] = 0.0

        self.trajectory = self._make_trajectory()

        # Sample the delay after the trajectory so the delay draw does not
        # perturb the trajectory RNG: a given seed yields the same circle
        # regardless of the delay setting.
        self._delay_steps = self._sample_delay_steps()
        self._tau_buffer = [
            np.zeros(self.model.nu, dtype=float)
            for _ in range(self._delay_steps)
        ]

        obs, obs_info = self._make_observation()

        info = {
            "t": float(self.data.time),
            "pos_error": self._position_error(obs_info),
        }

        return obs, info

    def _make_trajectory(self) -> CircleTrajectory | FigureEightTrajectory:
        T_ew_initial = site_transform_ew(self.data, self.site_id)

        T_base_vw = T_ew_initial.copy()
        T_base_vw[:3, 3] += self.cfg.target_base_offset_world
        T_base_vw[:3, :3] = T_base_vw[:3, :3] @ self.cfg.target_rotation_offset

        # Per-episode shape: sample from the choices if given, else the fixed type.
        # Sampled first so the unreachable floor clamp below knows the shape.
        if self.cfg.trajectory_type_choices:
            shape = str(self.np_random.choice(list(self.cfg.trajectory_type_choices)))
        else:
            shape = self.cfg.trajectory_type

        # Shared shape parameters (fixed or randomised), reused by every
        # trajectory family so the randomisation lives in one place.
        if not self.cfg.randomise_circle:
            radius = self.cfg.circle_radius
            period = self.cfg.circle_period
            plane = self.cfg.circle_plane
            phase_offset = 0.0
        else:
            radius = float(
                self.np_random.uniform(
                    self.cfg.circle_radius_min,
                    self.cfg.circle_radius_max,
                )
            )
            speed = float(
                self.np_random.uniform(
                    self.cfg.circle_speed_min,
                    self.cfg.circle_speed_max,
                )
            )
            plane = str(self.np_random.choice(list(self.cfg.circle_plane_choices)))

            if self.cfg.randomise_circle_phase:
                phase_offset = float(self.np_random.uniform(0.0, 2.0 * np.pi))
            else:
                phase_offset = 0.0

            # A fraction of episodes are oversized (unreachable): enlarge the
            # radius so part of the path leaves the workspace. The radius is
            # clamped per plane so the lowest point stays >= floor_clearance above
            # the ground; period uses the same speed, so it is bigger, not faster.
            if (
                self.cfg.unreachable_fraction > 0.0
                and self.np_random.random() < self.cfg.unreachable_fraction
            ):
                radius = float(
                    self.np_random.uniform(
                        self.cfg.unreachable_radius_min,
                        self.cfg.unreachable_radius_max,
                    )
                )
                if plane in ("xz", "yz"):
                    # Worst-case downward offset per unit radius (with the phase
                    # offset): a circle reaches ~2*r below centre, a figure-eight
                    # ~2*size = 3*r (size = figure_eight_size_scale * r ~ 1.5 r).
                    factor = (
                        2.0 * float(self.cfg.figure_eight_size_scale)
                        if shape == "figure_eight"
                        else 2.0
                    )
                    max_safe = max(
                        0.0, (T_base_vw[2, 3] - self.cfg.floor_clearance) / factor
                    )
                    radius = min(radius, max_safe)

            period = 2.0 * np.pi * radius / speed

        if shape == "figure_eight":
            # Scale size and period together so the eight grows without changing
            # its traversal speed.
            scale = float(self.cfg.figure_eight_size_scale)
            base = FigureEightTrajectory(
                T_base_vw=T_base_vw,
                size=radius * scale,
                period=period * scale,
                plane=plane,
                phase_offset=phase_offset,
            )
        elif shape == "circle":
            base = CircleTrajectory(
                T_base_vw=T_base_vw,
                radius=radius,
                period=period,
                plane=plane,
                phase_offset=phase_offset,
            )
        else:
            raise ValueError(f"Unknown trajectory shape: {shape!r}")

        # Optionally spin the orientation about a random world axis (full SE(3)
        # target). Sampled after the shape so a given seed's position path is
        # unchanged by toggling this on.
        if self.cfg.randomise_orientation:
            axis = self.np_random.normal(size=3)   # RotatingTarget normalises it
            amplitude = float(
                self.np_random.uniform(self.cfg.orientation_amp_min, self.cfg.orientation_amp_max)
            )
            rot_period = float(
                self.np_random.uniform(self.cfg.orientation_period_min, self.cfg.orientation_period_max)
            )
            return RotatingTarget(base=base, axis=axis, amplitude=amplitude, rot_period=rot_period)

        return base

    def _sample_delay_steps(self) -> int:
        lo = max(0, int(self.cfg.control_delay_min_steps))
        hi = max(0, int(self.cfg.control_delay_max_steps))

        if hi <= lo:
            return lo

        # Upper bound is inclusive so delay = lo (e.g. 0) is reachable.
        return int(self.np_random.integers(lo, hi + 1))

    def _delayed_torque(self, command: np.ndarray) -> np.ndarray:
        """Push the user command through a FIFO latency buffer.

        The buffer holds only the delayed part of the torque (the spring/damping
        wrench plus Coriolis/centrifugal compensation) -- gravity is applied
        separately and is never delayed. With ``_delay_steps`` zero commands
        pre-loaded at reset, the command applied at step k is the one issued at
        step k - delay; during the startup window the zero command means the arm
        is held by gravity compensation alone (it does not fall).
        """
        command = np.asarray(command, dtype=float).reshape(-1)

        if self._delay_steps <= 0:
            return command

        self._tau_buffer.append(command.copy())
        return self._tau_buffer.pop(0)

    def _gravity_torque(self) -> np.ndarray:
        """Gravity-only generalised force g(q) at the current configuration.

        ``qfrc_bias`` is g(q) + C(q,qdot)qdot; evaluating it at qdot = 0 isolates
        gravity (the velocity-dependent Coriolis/centrifugal terms vanish). This
        models a real UR's internal, undelayed gravity compensation. qpos is
        unchanged, so the subsequent mj_step recomputes consistent dynamics.
        """
        qvel_saved = self.data.qvel.copy()
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        gravity = self.data.qfrc_bias.copy()
        self.data.qvel[:] = qvel_saved
        return gravity

    def _delay_observation(self) -> np.ndarray:
        """Per-joint-scaled in-flight torque queue, padded to ``delay_obs_steps``.

        Slot i holds the torque applied i + 1 control steps from now (oldest
        first). Shorter delays leave trailing slots zero; if the delay exceeds
        the padding length, the queue is truncated (the policy then sees only
        part of the latency, a fair out-of-range test).
        """
        if self._delay_obs_dim == 0:
            return np.zeros(0)

        queue = np.zeros((self._delay_obs_steps, self.model.nu), dtype=float)

        n = min(len(self._tau_buffer), self._delay_obs_steps)
        for i in range(n):
            queue[i] = self._tau_buffer[i] / self._tau_obs_scale

        return queue.reshape(-1)

    def _target(self, t: float) -> tuple[np.ndarray, np.ndarray, float]:
        if self.trajectory is None:
            raise RuntimeError("Trajectory is not initialized. Call reset() first.")

        return self.trajectory.evaluate(t)

    # -------------------------------------------------------------------------
    # Action conversion
    # -------------------------------------------------------------------------

    def _action_to_residual_covector(self, action: np.ndarray) -> np.ndarray:
        action = np.asarray(action, dtype=float).reshape(6)
        action = np.clip(action, -1.0, 1.0)

        mu = self.cfg.residual_mu_scale * action[:3]
        phi = self.cfg.residual_phi_scale * action[3:]

        return as_row(np.concatenate([mu, phi]), width=6)

    def _joint_limit_torque(self) -> np.ndarray:
        """Reflex torque that keeps joints off their position limits.

        Per limited joint, inside a buffer band of width ``rho`` before each
        limit: a repulsive spring ramping 0 -> k_rep*force_limit as the joint
        reaches the stop, plus damping that fires *only* when the joint moves
        toward that limit. Returns a per-actuator torque (zeros if disabled or
        when every joint is clear of its buffers).
        """
        tau = np.zeros(self.model.nu, dtype=float)
        if not self.cfg.joint_limit_safety or not np.any(self._jl_mask):
            return tau

        rho = max(float(self.cfg.joint_limit_rho), 1e-9)
        k_rep = float(self.cfg.joint_limit_k_rep)
        k_damp = float(self.cfg.joint_limit_k_damp)

        m = self._jl_mask
        q = self.data.qpos[self._jl_qadr[m]]
        qd = self.data.qvel[self._jl_vadr[m]]
        fr = self._jl_fr[m]

        d_lo = q - self._jl_lo[m]          # distance to lower limit (>0 inside range)
        d_hi = self._jl_hi[m] - q          # distance to upper limit
        gate_lo = np.clip((rho - d_lo) / rho, 0.0, 1.0)   # 0 outside buffer, 1 at stop
        gate_hi = np.clip((rho - d_hi) / rho, 0.0, 1.0)

        # Repulsive: push +away from the near limit.
        rep = k_rep * fr * (gate_lo - gate_hi)
        # One-sided damping: oppose motion only when heading into the near limit.
        damp = np.zeros_like(rep)
        into_lo = gate_lo > 0.0
        into_hi = gate_hi > 0.0
        damp += np.where(into_lo & (qd < 0.0), -k_damp * fr * gate_lo * qd, 0.0)
        damp += np.where(into_hi & (qd > 0.0), -k_damp * fr * gate_hi * qd, 0.0)

        tau[m] = rep + damp
        return tau

    # -------------------------------------------------------------------------
    # Observation
    # -------------------------------------------------------------------------

    def _scaled_twist(self, xi: np.ndarray) -> np.ndarray:
        xi = np.asarray(xi, dtype=float).reshape(6)

        out = np.empty(6, dtype=float)
        out[:3] = xi[:3] / self.cfg.omega_scale
        out[3:] = xi[3:] / self.cfg.linear_twist_scale

        return out

    def _scaled_wrench(self, W: np.ndarray) -> np.ndarray:
        W = np.asarray(W, dtype=float).reshape(6)

        out = np.empty(6, dtype=float)
        out[:3] = W[:3] / max(self.cfg.max_mu, 1e-6)
        out[3:] = W[3:] / max(self.cfg.max_phi, 1e-6)

        return out

    def _make_observation(self) -> tuple[np.ndarray, dict]:
        t = float(self.data.time)
        T_vw, xi_v_0, phase = self._target(t)

        zero_residual = np.zeros((1, 6), dtype=float)

        _, info = compute_fixed_target_spring_torque(
            model=self.model,
            data=self.data,
            site_id=self.site_id,
            T_vw=T_vw,
            Go=self.Go,
            Gt=self.Gt,
            Gc=self.Gc,
            D_e=self.D_e,
            joint_damping=self.cfg.joint_damping,
            max_mu=self.cfg.max_mu,
            max_phi=self.cfg.max_phi,
            xi_v_0=xi_v_0,
            W_rl_e=zero_residual,
        )

        q = self.data.qpos.copy() / self.cfg.q_scale
        qvel = self.data.qvel.copy() / self.cfg.qvel_scale

        T_ev = info["T_ev"]
        p_ev = T_ev[:3, 3] / self.cfg.position_scale
        R_ev_6d = rotation_6d(T_ev[:3, :3])

        xi_rel_e = self._scaled_twist(info["xi_rel_e"])
        W_spring = self._scaled_wrench(info["W_e_spring"])
        W_damp = self._scaled_wrench(info["W_e_damp"])

        if self.cfg.include_phase:
            phase_features = np.array([np.sin(phase), np.cos(phase)], dtype=float)
        else:
            phase_features = np.zeros(0)

        p_ee = info["T_ew"][:3, 3]
        R_ee = info["T_ew"][:3, :3]
        want_ori_preview = self.cfg.include_orientation_preview
        preview = []
        ori_preview = []

        for k in range(1, self.cfg.preview_steps + 1):
            T_future, _, _ = self._target(t + k * self._preview_dt)
            preview.append((T_future[:3, 3] - p_ee) / self.cfg.position_scale)
            if want_ori_preview:
                # Future target orientation relative to the current EE (6D), the
                # rotational analogue of the position preview above.
                ori_preview.append(rotation_6d(R_ee.T @ T_future[:3, :3]))

        preview = np.concatenate(preview) if preview else np.zeros(0)
        ori_preview = np.concatenate(ori_preview) if ori_preview else np.zeros(0)

        if self.cfg.include_target_accel:
            target_accel = self.trajectory.acceleration(t) / self.cfg.accel_scale
        else:
            target_accel = np.zeros(0)

        if self.cfg.include_target_omega:
            # Current target angular velocity, rotated into the EE frame and
            # scaled like the other angular quantities.
            target_omega = (R_ee.T @ xi_v_0[:3]) / self.cfg.omega_scale
        else:
            target_omega = np.zeros(0)

        delay_features = self._delay_observation()

        obs = np.concatenate(
            [
                q,
                qvel,
                p_ev,
                R_ev_6d,
                xi_rel_e,
                W_spring,
                W_damp,
                self.prev_action,
                phase_features,
                preview,
                target_accel,
                ori_preview,
                target_omega,
                delay_features,
            ]
        )

        obs = np.clip(obs, -100.0, 100.0).astype(np.float32)

        if obs.shape != (self.obs_dim,):
            raise RuntimeError(f"Bad observation shape: {obs.shape}, expected {(self.obs_dim,)}")

        return obs, info

    # -------------------------------------------------------------------------
    # Reward
    # -------------------------------------------------------------------------

    def _position_error(self, info: dict) -> float:
        p_current = info["T_ew"][:3, 3]
        p_target = info["T_vw"][:3, 3]
        return float(np.linalg.norm(p_target - p_current))

    def _rotation_cost(self, info: dict) -> float:
        # Squared geodesic (log-map) angle ||log(R_ev)||^2 = theta^2. This is the
        # true SO(3) distance; for small angles it matches the Frobenius form
        # 0.5||R-I||_F^2 ~ theta^2, but it keeps growing for large errors instead
        # of saturating.
        R_ev = info["T_ev"][:3, :3]
        return float(np.linalg.norm(so3_log(R_ev)) ** 2)

    def _joint_limit_cost(self) -> float:
        """Smooth penalty for being near a joint position limit.

        Sum over limited joints of softplus((onset - d) / width), with d the
        distance (rad) to the nearest limit. Negligible until a joint comes
        within ~onset of a stop, then grows ~linearly. Uses the true current
        joint state (call after the physics step).
        """
        if self.cfg.reward_joint_limit <= 0.0 or not np.any(self._jl_mask):
            return 0.0
        m = self._jl_mask
        q = self.data.qpos[self._jl_qadr[m]]
        d = np.minimum(q - self._jl_lo[m], self._jl_hi[m] - q)
        w = max(float(self.cfg.joint_limit_cost_width), 1e-6)
        z = (float(self.cfg.joint_limit_cost_onset) - d) / w
        return float(np.sum(np.logaddexp(0.0, z)))   # softplus, summed over joints

    def _compute_reward(
        self,
        info: dict,
        action: np.ndarray,
        W_rl_e: np.ndarray,
    ) -> tuple[float, dict]:
        pos_error = self._position_error(info)
        rot_cost = self._rotation_cost(info)  # ||log(R_ev)||^2 = theta^2

        # rot_log_norm is the geodesic angle theta = sqrt(rot_cost); reuse the
        # cost so so3_log is only computed once.
        rot_log_norm = float(np.sqrt(rot_cost))

        xi_rel_e = info["xi_rel_e"]
        twist_cost = float(xi_rel_e @ xi_rel_e)

        action = np.asarray(action, dtype=float).reshape(6)
        delta_action = action - self.prev_action

        action_cost = float(action @ action)
        delta_action_cost = float(delta_action @ delta_action)

        tau_rl = W_rl_e @ info["J_e"]
        tau_rl_cost = float(np.linalg.norm(tau_rl) ** 2)

        power_rl = float((W_rl_e @ xi_rel_e.reshape(-1, 1))[0, 0])
        positive_power_rl = max(0.0, power_rl)

        # Saturate the position error in the cost so a gross (e.g. unreachable)
        # error stays bounded and does not drown out orientation, smoothness and
        # the joint-limit penalty. Below the cap this is identical to err^2.
        pe_cap = self.cfg.reward_position_cap
        pos_error_eff = pos_error if pe_cap <= 0.0 else min(pos_error, pe_cap)

        joint_limit_cost = self._joint_limit_cost()

        cost = (
            self.cfg.reward_position * pos_error_eff**2
            + self.cfg.reward_rotation * rot_cost
            + self.cfg.reward_twist * twist_cost
            + self.cfg.reward_action * action_cost
            + self.cfg.reward_delta_action * delta_action_cost
            + self.cfg.reward_tau_rl * tau_rl_cost
            + self.cfg.reward_positive_power_rl * positive_power_rl**2
            + self.cfg.reward_joint_limit * joint_limit_cost
        )

        reward = -float(cost)

        reward_info = {
            "pos_error": pos_error,
            "rot_cost": rot_cost,
            "rot_log_norm": rot_log_norm,
            "twist_cost": twist_cost,
            "action_cost": action_cost,
            "delta_action_cost": delta_action_cost,
            "tau_rl_cost": tau_rl_cost,
            "power_rl": power_rl,
            "joint_limit_cost": joint_limit_cost,
            "reward": reward,
        }

        return reward, reward_info

    # -------------------------------------------------------------------------
    # Step
    # -------------------------------------------------------------------------

    def step(self, action):
        action = np.asarray(action, dtype=float).reshape(6)
        action = np.clip(action, -1.0, 1.0)

        W_rl_e = self._action_to_residual_covector(action)

        t = float(self.data.time)
        T_vw, xi_v_0, _ = self._target(t)

        tau_cmd, control_info = compute_fixed_target_spring_torque(
            model=self.model,
            data=self.data,
            site_id=self.site_id,
            T_vw=T_vw,
            Go=self.Go,
            Gt=self.Gt,
            Gc=self.Gc,
            D_e=self.D_e,
            joint_damping=self.cfg.joint_damping,
            max_mu=self.cfg.max_mu,
            max_phi=self.cfg.max_phi,
            xi_v_0=xi_v_0,
            W_rl_e=W_rl_e,
        )

        # Joint-limit safety reflex, computed on the true current state and
        # applied undelayed (like gravity comp): tau = gravity + command/delayed
        # + tau_limit.
        tau_limit = self._joint_limit_torque()

        if self._delay_steps > 0:
            # Real-robot model: gravity compensation g(q) is applied directly
            # (undelayed), only the user command (spring/damping wrench + joint
            # damping + Coriolis/centrifugal) goes through the latency buffer.
            # command = tau_raw - g(q), where tau_raw = qfrc_bias + tau_task +
            # tau_joint_damp, so at delay 0 this reduces exactly to the clipped
            # tau_cmd of the no-delay branch.
            gravity = self._gravity_torque()
            command = np.asarray(control_info["tau_raw"], dtype=float).reshape(-1) - gravity
            applied = gravity + self._delayed_torque(command) + tau_limit
        else:
            applied = np.asarray(tau_cmd, dtype=float).reshape(-1) + tau_limit

        self.data.ctrl[:] = np.clip(applied, self._ctrl_low, self._ctrl_high)

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        obs, obs_info = self._make_observation()
        reward, reward_info = self._compute_reward(
            info=obs_info,
            action=action,
            W_rl_e=W_rl_e,
        )

        self.prev_action = action.copy()

        terminated = False
        truncated = float(self.data.time) >= self.cfg.episode_duration

        W_spring = control_info["W_e_spring"]

        info = {
            "t": float(self.data.time),
            "control_dt": self.control_dt,
            "frame_skip": self.frame_skip,
            **reward_info,
            "tau_norm": float(np.linalg.norm(control_info["tau_cmd"])),
            "W_rl_norm": float(np.linalg.norm(W_rl_e)),
            # Wrench split into moment (rotational, [:3]) and force (translational,
            # [3:]) parts, in the end-effector frame.
            "spring_moment_norm": float(np.linalg.norm(W_spring[0, :3])),
            "spring_force_norm": float(np.linalg.norm(W_spring[0, 3:])),
            "residual_moment_norm": float(np.linalg.norm(W_rl_e[0, :3])),
            "residual_force_norm": float(np.linalg.norm(W_rl_e[0, 3:])),
            "delay_steps": int(self._delay_steps),
            "tau_limit_norm": float(np.linalg.norm(tau_limit)),
        }

        return obs, reward, terminated, truncated, info