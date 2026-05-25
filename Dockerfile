# A Docker image is a frozen, ready-to-run "box": a minimal Linux + Python +
# all our libraries + our code + the robot model. Anyone (or any cloud machine)
# that runs this image gets the EXACT same environment, so "works on my laptop"
# becomes "works everywhere". This builds a CPU-only TRAINING image (no graphics
# libraries: we train here and render/plot locally).

# Start from a small official Python 3.11 image (matches the dev machine).
FROM python:3.11-slim

# A few system tools. git lets us pull the code; build-essential covers the rare
# package that compiles from source. No OpenGL/EGL — we never render on the server.
RUN apt-get update && apt-get install -y --no-install-recommends \
        git build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace

# Install the CPU-only build of PyTorch FIRST. The default PyTorch wheel bundles
# ~2.5 GB of NVIDIA/CUDA libraries we don't use (our networks are tiny and run on
# CPU); the CPU build is ~10x smaller and fits a small pod disk.
RUN pip install --no-cache-dir torch==2.2.2 --index-url https://download.pytorch.org/whl/cpu

# Install the remaining pinned dependencies. We copy requirements.txt by itself
# first so that Docker can CACHE this expensive step: as long as requirements.txt
# is unchanged, rebuilds after a code edit skip re-installing everything.
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the project (code, configs, and the robot XML in third_party/). The
# .dockerignore file keeps heavy/irrelevant things (runs/, videos, .git) out.
COPY . .

# Install our package so `import ee_tracking` works from anywhere.
RUN pip install --no-cache-dir -e .

# TensorBoard's default port, for `tensorboard --logdir runs/...` over an SSH tunnel.
EXPOSE 6006

# Default to an interactive shell; start training yourself inside tmux, e.g.:
#   tmux new -s train
#   python scripts/train_sac_residual.py --config configs/mixed_tracking.yaml
CMD ["bash"]
