#!/usr/bin/env bash
# Install everything that a run needs on a new GPU machine with Ubuntu 22.04 or 24.04.
#
#   scripts/setup.sh
#
# It skips what is there already, so the same command continues after an error. Afterwards
# scripts/paper.sh runs as it is, without a new login. Models and packages are downloaded to
# data/ in this repository, so clone it to a disk with at least 200 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/environment.sh

step=0
say() { printf '\n== [%d/8] %s\n' "$((step += 1))" "$*"; }
apt_install() { sudo env DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a apt-get install -y -o Dpkg::Progress-Fancy=1 "$@"; }

source /etc/os-release
if [[ "$ID" != ubuntu || ! "$VERSION_ID" =~ ^(22|24)\.04$ ]]; then
  echo "This script knows Ubuntu 22.04 and 24.04 only, not $PRETTY_NAME. See README.md." >&2
  exit 1
fi

say "Ubuntu packages"
sudo apt-get update
apt_install build-essential ca-certificates curl git rsync openjdk-21-jdk-headless
command -v docker >/dev/null || apt_install docker.io

restart=
say "NVIDIA driver"
if driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null)"; then
  driver="${driver%%$'\n'*}"
  echo "$driver"
  if ((${driver%%.*} < 580)); then
    echo "Driver 580 or later is needed. Remove this one, or choose a system without a driver." >&2
    exit 1
  fi
else
  apt_install "linux-headers-$(uname -r)" nvidia-driver-580-server
  # Load the new driver into the running kernel. Only if that fails is a restart needed.
  sudo modprobe -r nouveau 2>/dev/null || true
  sudo modprobe nvidia 2>/dev/null && sudo modprobe nvidia_uvm 2>/dev/null || true
  if nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; then
    echo "loaded without a restart"
  else
    restart=yes
  fi
fi

say "CUDA toolkit"
if [[ "$(/usr/local/cuda/bin/nvcc --version 2>/dev/null)" != *"release 13."* ]]; then
  keyring="$(mktemp --suffix=.deb)"
  curl -fsSL -o "$keyring" "https://developer.download.nvidia.com/compute/cuda/repos/ubuntu${VERSION_ID/./}/x86_64/cuda-keyring_1.1-1_all.deb"
  sudo dpkg -i "$keyring"
  rm "$keyring"
  sudo apt-get update
  apt_install cuda-toolkit-13-0
fi
/usr/local/cuda/bin/nvcc --version | grep release

say "uv and Rust"
command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
command -v cargo >/dev/null || curl -sSf https://sh.rustup.rs | sh -s -- -y

say "Directories for downloads"
# For the commands that you type yourself. The scripts source the file on their own.
grep -qsF "$PWD/scripts/environment.sh" ~/.bashrc ||
  printf 'source %q\n' "$PWD/scripts/environment.sh" >>~/.bashrc
echo "models in $HF_HOME, packages in $UV_CACHE_DIR"
df -h .

say "Python packages"
git submodule update --init
uv sync --extra gpu

say "Servers"
# vLLM is downloaded and AKV is compiled here, which takes about ten minutes, and not during
# the first run.
uv run --extra gpu kv-retention serve vllm --install
uv run --extra gpu kv-retention serve akv --install

id -nG "$USER" | grep -qw docker || sudo usermod -aG docker "$USER"
if [[ -n "$restart" ]]; then
  printf '\n== The NVIDIA driver could not be loaded into the running system.\n'
  echo "Restart with: sudo reboot. Then run scripts/setup.sh again, which only checks."
  exit
fi

say "Check"
# sg uses the new group before the next login, as scripts/paper.sh does.
sg docker -c "uv run --extra gpu kv-retention doctor"
printf '\nReady. Start a run with scripts/paper.sh, in this terminal or any other.\n'
echo "For other commands, such as uv, open a new terminal or run: source scripts/environment.sh"
