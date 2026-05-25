# Geometric Residual RL for 6D End-Effector Pose Tracking

This project trains a simulated UR5e robot arm to track smooth, time-varying
end-effector pose trajectories. A geometric `SE(3)` spring-damper *nominal*
controller produces a virtual end-effector wrench; a Soft Actor-Critic (SAC)
policy adds a bounded *residual* wrench on top of it. The total wrench is mapped
to joint torques through the geometric Jacobian.

The idea is to keep the robot mechanics explicit and let reinforcement learning
learn only a bounded correction:

```text
W_e  = W_spring_e + W_damp_e + W_RL_e
tau  = W_e · J_e + tau_bias + tau_joint_damping
```

`W_RL_e` is the learned residual wrench in the end-effector frame (a covector,
stored as a row vector), `J_e` is the geometric Jacobian expressed in the
end-effector frame (were wrenches stored as column vectors, this would be the usual `J^T` mapping), and the spring/damping terms are computed from the relative
pose and relative twist between the current end-effector frame and the moving
target frame.

The policy handles circles and figure-eights with randomised size, speed, plane,
and phase (i.e. in arbitrary planes in 3D), optionally with a time-varying
orientation (full `SE(3)` targets), under hidden actuation latency, and on
partially unreachable targets.

## Highlights

* Simulated UR5e arm in MuJoCo, torque-level control.
* Geometric `SE(3)` spring-damper nominal controller.
* SAC residual policy whose action is a **bounded end-effector wrench**, not a
  direct joint torque.
* Trajectories: circles and figure-eights (randomised geometry, any plane) with constant orientation, optionally rotating orientation, plus oversized/unreachable targets.
* A reusable evaluation package (`src/ee_tracking/evaluation/`) producing
  nominal-vs-residual tables, plots, and videos: tracking accuracy, delay
  robustness, orientation tracking, smoothness/effort, and saturation.

## Repository structure

```text
RL-Tracking/
├── configs/
│   ├── circle_tracking.yaml          # single fixed circle
│   ├── circle_tracking_delay.yaml    # circle + actuation delay
│   ├── circle_tracking_random.yaml   # randomised circles (train default)
│   ├── mixed_tracking.yaml           # full/final config: shapes+delay+rotation+unreachable
│   └── evaluation.yaml               # scenario + video list for the final eval
├── results/
│   └── final/                        # self-contained final results (no dependency on runs/)
│       ├── model.zip                 # the evaluated policy (copied from a run)
│       ├── config.yaml               # the env/training config it was trained with
│       ├── MODEL_SOURCE.txt          # provenance: which run the model came from
│       ├── report.md                 # stitched tables + figures
│       ├── tables/                   # summary.csv + per-group .md tables
│       ├── plots/                    # bar chart, delay sweep, per-scenario tracking plots
│       └── videos/                   # <scenario>_residual.mp4 and <scenario>_nominal.mp4
├── scripts/
│   ├── make_ur5e_torque_xml.py       # build the torque-actuated UR5e scene
│   ├── check_tracking_env.py         # sanity-check the environment
│   ├── train_sac_residual.py         # train the residual SAC policy
│   ├── prepare_final_model.py        # copy a run's model+config into results/final/
│   ├── run_final_evaluation.py       # full eval suite -> tables + plots + report.md
│   ├── record_final_videos.py        # render the final videos
│   ├── evaluate_generalisation.py    # standalone per-aspect evals (operate on a run dir)
│   └── evaluate_delay_robustness.py
├── src/
│   └── ee_tracking/
│       ├── config.py                 # YAML -> ResidualTrackingConfig / SacTrainingConfig
│       ├── maths.py                  # SE(3)/SO(3) helpers (rotation_6d, so3_exp/log, ...)
│       ├── mujoco_kinematics.py      # site transforms, geometric Jacobian
│       ├── mujoco_visualization.py   # frame drawing for videos
│       ├── geometric_spring.py       # spring-damper wrench + torque mapping
│       ├── nominal_controller.py
│       ├── trajectories.py           # CircleTrajectory, FigureEightTrajectory, RotatingTarget
│       ├── tracking_env.py           # ResidualTrackingEnv (gym) + ResidualTrackingConfig
│       └── evaluation/               # importable evaluation toolkit
│           ├── rollout.py            # one EpisodeTrace per episode (nominal or residual)
│           ├── metrics.py            # per-episode + aggregate metrics
│           ├── suites.py             # scenarios built from configs/evaluation.yaml
│           ├── plots.py              # matplotlib figures
│           └── tables.py             # CSV / Markdown tables
├── third_party/
│   └── mujoco_menagerie/             # UR5e assets
├── pyproject.toml
├── requirements.txt
└── README.md
```

`runs/sac_residual/<timestamp>/` holds raw timestamped training runs.
`results/final/` holds the curated final results and is self-contained: its
`model.zip` + `config.yaml` are copied in, so it never depends on a `runs/`
folder being present.

## Installation

```bash
conda create -n ee-track python=3.11
conda activate ee-track
pip install -U pip
pip install -r requirements.txt
pip install -e .
```

The project expects the MuJoCo Menagerie assets under `third_party/mujoco_menagerie/`.
The default UR5e model has position-controlled actuators; generate the torque-controlled UR5e scene, then sanity-check the environment:

```bash
python scripts/make_ur5e_torque_xml.py
python scripts/check_tracking_env.py
```

On macOS, any interactive MuJoCo viewer must be launched with `mjpython` rather
than `python`.

## Method

### Nominal geometric controller

The nominal controller computes a virtual end-effector wrench from the relative
pose between the current end-effector frame `e` and the target frame `v` expressed in the end-effector
frame.  

The spring wrench is a geometric, coordinate-free spatial spring [1]. From the
relative pose `T_ev` let `R_e^v`, `p_e^v` be its rotation and translation,
`R_v^e = (R_e^v)^T`, and `p_hat = skew(p_e^v)`; let `as(.)` denote the
skew-symmetric part and `vee` its inverse. With rotational / translational /
coupling co-stiffness matrices `Go`, `Gt`, `Gc` (diagonal here:
`Go = ½·k_rot·I`, `Gt = ½·k_trans·I`, `Gc = ½·k_coupling·I`):

```text
m_e = -2·as(Go·R_e^v) - as(Gt·R_v^e·p_hat·p_hat·R_e^v) - 2·as(Gc·p_hat·R_e^v)
f_e = -R_v^e·as(Gt·p_hat)·R_e^v - as(Gt·R_v^e·p_hat·R_e^v) - 2·as(Gc·R_e^v)
W_spring_e = [ vee(m_e), vee(f_e) ]          # [moment part, force part]
```

The damping wrench uses the relative twist `xi_rel_e` (the end-effector-frame twist
of `e` relative to the moving target):

```text
W_damp_e = -(xi_rel_e)^T · D_e          # D_e: diagonal damping gains
tau_task = W_e · J_e                     # covectors are row vectors here
```

The applied torque also includes MuJoCo's bias forces (gravity + Coriolis) and
joint damping, clipped to actuator limits. For the delayed-actuation model, the
gravity term is applied undelayed (a real robot's internal gravity compensation)
while the user command goes through the latency buffer.

### Reinforcement-learning residual

The policy outputs a normalised 6-D action `a ∈ [-1, 1]^6`, scaled into a
residual end-effector wrench (moment part and force part scaled separately):

```text
W_RL_e = [ s_mu · a[0:3] ,  s_phi · a[3:6] ]
```

with `s_mu = residual_mu_scale` and `s_phi = residual_phi_scale`. This residual
is added to the spring+damping wrench *before* the Jacobian torque mapping, so
the policy learns feedforward, phase-lead, delay-compensating, and
model-mismatch corrections while the kinematics stay explicit. The residual is
not constrained to be colinear with the spring wrench, so it can apply
tangential/acceleration corrections.

### Action

```text
a = [mu_x, mu_y, mu_z, phi_x, phi_y, phi_z]   in [-1, 1]^6
```

The first three components are the rotational moment; the last three are the
translational force.

### Observation

A flat, scaled vector (135-D in the final config). Components, in order:

* joint positions (6) and velocities (6);
* relative translation `p_ev` (3) and the continuous 6-D rotation representation
  of the pose error `R_ev` (6) [2];
* relative end-effector twist (6);
* nominal spring wrench (6) and damping wrench (6);
* previous residual action (6);
* position preview: future target positions relative to the EE
  (`preview_steps` × 3, default 8×3 = 24);
* current target linear acceleration (3) — the feedforward signal the PD+velocity
  nominal lacks;
* orientation preview: future target orientations relative to the EE, 6-D each
  (`preview_steps` × 6, default 8×6 = 48);
* current target angular velocity in the EE frame (3);
* in-flight (queued) actuator torques when delay is enabled
  (`delay_obs_steps` × n_actuators, default 2×6 = 12).

A continuous rotation six-dimensional representation (first two columns of the rotation matrix) is used instead of 9D full rotation matrices (redundant) or 4D unit quaternions (discontinuous) [2].

The periodic phase feature is **off** in the final config (shape-agnostic, the
policy relies on the preview instead). The delay *length* is not in the
observation; the policy instead sees the queued torques and infers/compensates
the latency from them.

### Reward

The reward is the negative of a weighted cost summing:

* Cartesian position error — **capped** (at `reward_position_cap`, 10 cm) so a
  gross/unreachable error saturates instead of dominating every other term;
* orientation error (squared geodesic angle `‖log(R_ev)‖²`);
* relative twist error;
* residual action magnitude and residual action change (`Δa`);
* residual joint-torque magnitude;
* a softplus joint-limit-proximity penalty (above the hard joint-limit reflex);
* an optional positive-residual-power penalty (weight 0 in the final config).

Tracking accuracy, smoothness, torque, clipping, and saturation are reported by
the evaluation **separately** from the training reward (see below).

## Training

```bash
python scripts/train_sac_residual.py --config configs/mixed_tracking.yaml
```

On a many-core machine, collect with parallel environments and cap the
(sequential, throughput-limiting) gradient burst:

```bash
python scripts/train_sac_residual.py --config configs/mixed_tracking.yaml \
       --n-envs 30 --gradient-steps 16
```

Each run creates `runs/sac_residual/<timestamp>/` containing:

```text
config.yaml            # authoritative record of env/reward/training settings
run_summary.txt
final_model.zip
best_model/best_model.zip
checkpoints/
logs/                  # monitor CSVs + tensorboard
```

See `CLOUD.md` for the RunPod cloud-training recipe.

## Evaluation

The final evaluation is reproducible and self-contained. First copy a trained
run's best model + config into `results/final/`:

```bash
python scripts/prepare_final_model.py --run-dir runs/sac_residual/<timestamp>
```

Then run the full suite (reads `results/final/{model.zip,config.yaml}` and the
scenario list in `configs/evaluation.yaml`):

```bash
python scripts/run_final_evaluation.py
```

This writes `results/final/tables/` (`summary.csv` plus per-group Markdown
tables), `results/final/plots/`, and a stitched `results/final/report.md`.

Every scenario runs the **nominal** (zero-residual) controller and the **residual**
policy on identical seeds/trajectories. The scenarios are:

1. **generalisation** — a deterministic radius/period/plane grid plus the
   randomised training distribution, for both circles and figure-eights;
2. **delay** — a figure-eight under fixed hidden actuation latency of 0, 1, 2,
   and 3 control steps;
3. **rotation** — a pure fixed-origin orientation spin (±30° about world z);
4. **se3** — a translating circle while spinning (±25° about z);
5. **unreachable** — an oversized, partly out-of-reach circle (floor-safe), to
   test saturate-and-recover.

### Metrics

**Accuracy** (every scenario, nominal and residual):

```text
mean / 95th-percentile / max  position error  (cm)
mean / 95th-percentile        orientation error (deg)
```

Orientation error is reported even for constant-orientation trajectories (a
moving position target still induces some orientation drift).

**Smoothness & effort** (residual policy):

```text
mean / p95   ||a_t - a_{t-1}||        (action change)
mean / p95   ||tau_t - tau_{t-1}||    (applied joint-torque change, Nm)
mean / p95   ||qddot||                (joint acceleration, rad/s^2)
             ||tau||                  (applied joint-torque norm, Nm)
             act-box saturation %     (residual action at the ±1 box)
             motor clip %             (applied torque at the actuator limit ~ 0)
```

`act-box saturation` is the binding authority limit; `motor clip` stays ≈0
because the residual wrench maps through the Jacobian to modest joint torques.

The standalone scripts `evaluate_generalisation.py` and
`evaluate_delay_robustness.py` produce per-aspect CSVs directly from a `runs/`
directory, for a quick check without the full suite.

## Recording videos

```bash
python scripts/record_final_videos.py
```

Renders the clips listed under `videos:` in `configs/evaluation.yaml` into
`results/final/videos/`. Each clip is recorded for **both** controllers, e.g.
`figure_eight_residual.mp4` and `figure_eight_nominal.mp4`. The default set is:

```text
circle, figure_eight, pinned_rotation, se3,
figure_eight_delay1, figure_eight_delay2, figure_eight_delay3, unreachable
```

Videos draw the world frame, the target frame (faded), and the current
end-effector frame (solid).

The rendered clips are tracked in the repo — click to download/play:

| Scenario | Residual policy | Nominal baseline |
| --- | --- | --- |
| Circle | [circle_residual.mp4](results/final/videos/circle_residual.mp4) | [circle_nominal.mp4](results/final/videos/circle_nominal.mp4) |
| Figure-eight | [figure_eight_residual.mp4](results/final/videos/figure_eight_residual.mp4) | [figure_eight_nominal.mp4](results/final/videos/figure_eight_nominal.mp4) |
| Pinned rotation (±30° z) | [pinned_rotation_residual.mp4](results/final/videos/pinned_rotation_residual.mp4) | [pinned_rotation_nominal.mp4](results/final/videos/pinned_rotation_nominal.mp4) |
| SE(3) (circle + spin) | [se3_residual.mp4](results/final/videos/se3_residual.mp4) | [se3_nominal.mp4](results/final/videos/se3_nominal.mp4) |
| Figure-eight, delay 1 | [figure_eight_delay1_residual.mp4](results/final/videos/figure_eight_delay1_residual.mp4) | [figure_eight_delay1_nominal.mp4](results/final/videos/figure_eight_delay1_nominal.mp4) |
| Figure-eight, delay 2 | [figure_eight_delay2_residual.mp4](results/final/videos/figure_eight_delay2_residual.mp4) | [figure_eight_delay2_nominal.mp4](results/final/videos/figure_eight_delay2_nominal.mp4) |
| Figure-eight, delay 3 | [figure_eight_delay3_residual.mp4](results/final/videos/figure_eight_delay3_residual.mp4) | [figure_eight_delay3_nominal.mp4](results/final/videos/figure_eight_delay3_nominal.mp4) |
| Unreachable (r=0.30) | [unreachable_residual.mp4](results/final/videos/unreachable_residual.mp4) | [unreachable_nominal.mp4](results/final/videos/unreachable_nominal.mp4) |

## Results

Key artifacts under `results/final/`:

```text
report.md                       # the stitched report (read this first)
tables/summary.csv              # one comparison row per scenario (all metrics)
tables/generalisation.md        # per-group accuracy tables
tables/delay.md
tables/rotation.md  tables/se3.md  tables/unreachable.md
tables/*_smoothness.md          # per-group smoothness/effort tables
tables/unreachable_effort.md    # nominal-vs-residual clipping & torque
plots/bars__generalisation.png  # mean position error per generalisation case
plots/delay_sweep.png           # error & jitter vs delay
plots/xyz__*.png                # EE-vs-target tracking, per scenario
videos/                         # residual + nominal clips
```

Representative numbers for the current policy (mean → with residual; nominal vs
residual position error in cm, mean orientation in deg):

| Scenario          | Mean pos (cm)  | P95 pos (cm)   | Max pos (cm)   | Mean rot (deg) |
| ----------------- | -------------: | -------------: | -------------: | -------------: |
| circle            | 3.13 → **0.41**| 4.49 → 0.58    | 4.54 → 0.60    | 4.31 → 1.44    |
| figure-eight      | 4.78 → **0.52**| 7.90 → 0.88    | 8.23 → 0.96    | 5.73 → 1.72    |
| rotation (±30° z) | 1.65 → **0.37**| 2.69 → 0.55    | 2.78 → 0.56    | 4.93 → 2.25    |
| SE(3)             | 2.96 → **0.40**| 3.77 → 0.62    | 3.81 → 0.63    | 5.60 → 1.91    |

Delay robustness (figure-eight, fixed hidden latency; the low-gain nominal is
delay-robust over this range, the residual stays sub-cm):

| Delay (steps) | Nominal mean (cm) | Residual mean (cm) | Residual P95 (cm) |
| ------------: | ----------------: | -----------------: | ----------------: |
|             0 |              4.78 |           **0.52** |              0.88 |
|             1 |              4.78 |           **0.52** |              0.87 |
|             2 |              4.78 |           **0.52** |              0.88 |
|             3 |              4.77 |           **0.60** |              0.94 |

On the unreachable r=0.30 circle both controllers average ~15 cm (dominated by
the unavoidable out-of-reach excursion); the residual re-acquires sub-cm
tracking each time the target returns to the workspace.

## Design choices

* **Wrench-space action, not joint torque.** Keeps the kinematic mapping explicit
  through the Jacobian and makes the learned correction geometrically meaningful.
* **Residual not colinear with the spring.** Lets the policy learn tangential,
  phase-leading, and acceleration corrections needed for time-varying tracking.
* **Acceleration in the observation.** The PD+velocity-feedforward nominal lags an
  accelerating target; the target acceleration gives the policy that feedforward.
* **Delay handled by training + observed queue.** The delay length is hidden, but
  robustness comes from training over a delay distribution and observing the
  in-flight torque queue, the target preview, and feedback.

## Dependencies

```text
mujoco, gymnasium, stable-baselines3, numpy, matplotlib, imageio, imageio-ffmpeg, pyyaml
```

The robot model is the UR5e from MuJoCo Menagerie, converted to direct-torque
actuators by `scripts/make_ur5e_torque_xml.py`.

## References

1. S. Stramigioli. *Modeling and IPC Control of Interactive Mechanical Systems —
   A Coordinate-Free Approach.* Vol. 266, Lecture Notes in Control and
   Information Sciences. Springer London, 2001.
   https://doi.org/10.1007/BFb0110400
2. Y. Zhou, C. Barnes, J. Lu, J. Yang, H. Li. *On the Continuity of Rotation
   Representations in Neural Networks.* arXiv:1812.07035, 2020.
   https://doi.org/10.48550/arXiv.1812.07035

## License

Third-party robot assets remain
under their original licenses.
