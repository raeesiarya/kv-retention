#!/usr/bin/env bash
# Install everything that a run needs on a new GPU machine with Ubuntu 22.04 or 24.04.
#
#   scripts/setup.sh
#
# It skips what is there already, so the same command continues after a restart or an error.
# It asks for a restart if it had to install the NVIDIA driver. Models and packages are
# downloaded to data/ in this repository, so clone it to a disk with at least 200 GB.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

step=0
say() { printf '\n== [%d/7] %s\n' "$((step += 1))" "$*"; }
apt_install() { sudo env DEBIAN_FRONTEND=noninteractive NEEDRESTART_MODE=a apt-get install -y -o Dpkg::Progress-Fancy=1 "$@"; }

source /etc/os-release
if [[ "$ID" != ubuntu || ! "$VERSION_ID" =~ ^(22|24)\.04$ ]]; then
  echo "This script knows Ubuntu 22.04 and 24.04 only, not $PRETTY_NAME. See README.md." >&2
  exit 1
fi

say "Ubuntu packages"
sudo apt-get update
apt_install build-essential ca-certificates curl git rsync openjdk-21-jre-headless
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
  restart=yes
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
if [[ -z "${HF_HOME:-}" ]] && ! grep -qs 'export HF_HOME=' ~/.bashrc; then
  printf 'export HF_HOME=%q UV_CACHE_DIR=%q\n' "$PWD/data/hf" "$PWD/data/uv" >>~/.bashrc
  export HF_HOME="$PWD/data/hf" UV_CACHE_DIR="$PWD/data/uv"
fi
grep -qs '.cargo/bin:$PATH' ~/.bashrc ||
  echo 'export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"' >>~/.bashrc
df -h .

say "Python packages"
git submodule update --init
uv sync --extra gpu

if ! id -nG "$USER" | grep -qw docker; then
  sudo usermod -aG docker "$USER"
fi
if [[ -n "$restart" ]]; then
  printf '\n== Restart the machine with: sudo reboot\n'
  echo "Then log in and run scripts/setup.sh again. It checks that everything works."
  exit
fi

say "Check"
# sg uses the new group before the next login.
sg docker -c "uv run --extra gpu kv-retention doctor"
echo "Run this once, or log in again:  source ~/.bashrc"
id -nG | grep -qw docker || echo "Log out and in again before a run, so that you may use Docker."
