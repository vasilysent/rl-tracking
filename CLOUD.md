# Training on a cloud CPU pod (RunPod)

End-to-end recipe to train on a rented CPU machine and bring the results back to
a local machine for evaluation/video. This workload is **CPU-bound** (MuJoCo
physics + tiny networks), so a many-core CPU pod is used — **not** a GPU.

Recommended pod: **`cpu5c-16-32`** (16 vCPU, 32 GB RAM, 5 GB disk). The 5 GB disk
is fine *only* with the CPU-only PyTorch build (used below); a CUDA build would
not fit. Prefer the **5 GHz** tier if it costs less than ~1.6× the 3 GHz tier
(physics speed scales with clock, and billing is per hour).

A 16-vCPU pod runs **12 parallel environments** (`--n-envs 12`), leaving a few
cores for the network updates that run each cycle; a 32-vCPU pod uses the larger
recipe in Step 3.

---

## 0. One-time: get the code to the pod

The repo is local-only. Pick one:

**A. Push to a (private) GitHub repo, then clone on the pod (easiest to repeat):**
```bash
# in the project root (only when ready to push):
git remote add origin git@github.com:<user>/rl-tracking.git
git push -u origin main
```
**B. Or copy directly to the pod** (no GitHub needed), once the pod is running:
```bash
# locally (get the host/port from the RunPod dashboard):
rsync -av --exclude runs/ ./ root@<POD_HOST>:/workspace/RL-Tracking/
```

The repo already contains the UR5e model (`third_party/.../universal_robots_ur5e`),
so nothing extra to download.

---

## 1. Launch the pod
On RunPod, create a **CPU pod** with the spec above. For the image, either:
- use a stock **Python 3.11** image and set it up manually (Step 2A), or
- use the **Dockerfile** image (Step 2B) — fully reproducible.

Then open the pod's **web terminal** or **SSH** (connection command is in the
RunPod dashboard).

---

## 2. Set up the environment on the pod

**2A. Stock image — manual install** (these commands mirror the Dockerfile):
```bash
cd /workspace
git clone https://github.com/<user>/rl-tracking.git RL-Tracking   # or use rsync (Step 0B)
cd RL-Tracking

# CPU-only PyTorch FIRST (the default build is ~2.5 GB of unused CUDA libs and
# would blow the 5 GB disk; the CPU build is ~200 MB):
pip install --no-cache-dir torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu
pip install --no-cache-dir -r requirements.txt
pip install --no-cache-dir -e .
```

**2B. Docker image** (build once locally, push, set as the pod image):
```bash
docker build -t <dockerhub-user>/ee-tracking:latest .
docker push <dockerhub-user>/ee-tracking:latest
# then in RunPod, set the pod's image to <dockerhub-user>/ee-tracking:latest
```

Quick sanity check that physics imports work (no GPU, no display needed):
```bash
python -c "import mujoco, stable_baselines3, torch; print('torch cuda:', torch.cuda.is_available())"   # expect False
```

---

## 3. Train (inside tmux)

`tmux` keeps the run alive if the SSH connection drops. On a 32-vCPU pod the
recipe collects with **30 parallel envs** while capping the (sequential,
throughput-limiting) gradient work at **16 steps** per iteration, and pins BLAS
threads so the 30 env processes don't thrash the host's cores:
```bash
tmux new -s train                # start a named session
export OMP_NUM_THREADS=20 MKL_NUM_THREADS=20 OPENBLAS_NUM_THREADS=20 NUMEXPR_NUM_THREADS=20
python scripts/train_sac_residual.py --config configs/mixed_tracking.yaml \
       --n-envs 30 --gradient-steps 16
# detach (leave it running):  press  Ctrl-b  then  d
# re-attach later:            tmux attach -t train
```
Why these numbers (this workload is CPU/gradient-bound, not GPU-bound — training
runs on CPU even on a GPU pod):
- `--n-envs 30` runs 30 sims in parallel (~all 32 vCPUs during collection).
- `--gradient-steps 16` decouples updates from n_envs (~0.5 update/transition);
  the gradient burst is the bottleneck, so capping it raises throughput.
- `OMP_NUM_THREADS=20` lets the gradient matmuls use ~20 cores; envs stay ~1
  thread each (MuJoCo is single-threaded). `nproc` may report the whole host
  (e.g. 256) — pinning is what prevents oversubscription.

A single SAC run alternates collect→train, so it will not pin 32 cores at 100%
(the train burst is sequential); ~60-70% is expected. For full utilisation, run
two seeds in parallel.

---

## 4. Monitor with TensorBoard (optional)
```bash
# on the pod:
tensorboard --logdir runs --port 6006 --host 0.0.0.0
# locally (tunnel the port through SSH, host/port from the dashboard):
ssh -L 6006:localhost:6006 root@<POD_HOST> -p <POD_PORT>
# then open http://localhost:6006 in a browser
```

---

## 5. Bring the results back

**Important:** the pod's disk is ephemeral — download before stopping the pod
(or attach a RunPod network volume for persistence).
```bash
# locally (replace <timestamp> with the new run folder):
rsync -av root@<POD_HOST>:/workspace/RL-Tracking/runs/sac_residual/<timestamp> \
          runs/sac_residual/
```

---

## 6. Evaluate locally
Rendering/plots stay local (the pod has no graphics stack). Copy the trained run
into `results/final/`, then run the full evaluation suite and the videos:
```bash
python scripts/prepare_final_model.py  --run-dir runs/sac_residual/<timestamp>
python scripts/run_final_evaluation.py
python scripts/record_final_videos.py
```

---

## 7. Cost notes
- RunPod bills while the pod is **running** — **stop/terminate it when done.**
- At ~$0.24–$0.5/hr, a multi-hour run is ~$1–2.
- Spot/interruptible pods are cheaper; safe here because training saves
  `best_model/` and checkpoints continuously, so an interruption loses little.
