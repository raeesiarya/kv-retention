# Where the tools and the downloads of a run are. Not a program: the scripts source this file,
# and scripts/setup.sh adds it to ~/.bashrc for the commands that you type yourself.
#
# Models and packages are large, so they go to data/ in this repository and not to the home
# directory, unless HF_HOME or UV_CACHE_DIR say otherwise.
case ":$PATH:" in
  *":$HOME/.cargo/bin:"*) ;;
  *) export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH" ;;
esac
_repository="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export HF_HOME="${HF_HOME:-$_repository/data/hf}"
export UV_CACHE_DIR="${UV_CACHE_DIR:-$_repository/data/uv}"
unset _repository
