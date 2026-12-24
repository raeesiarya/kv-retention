"""Start a model in vLLM, which the agents use, or in AKV, which measures. Needs a GPU.

    kv-retention serve vllm gpt-oss-20b
    kv-retention serve akv gpt-oss-20b --port 30000 -- --tp-size 2

Options after -- go to the server, after those in the file of the model.
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from kv_retention import paths
from kv_retention.models import ConfigError, ModelConfig, find_config

VLLM_VERSION = "0.35.0"
CONTEXT_LENGTH = 131_072  # the limit of gpt-oss
PORTS = {"vllm": 8000, "akv": 30000}
SGLANG = paths.THIRD_PARTY / "AKV" / "akv" / "system" / ".sglang"  # AKV builds it
SPEED_PATCH = paths.THIRD_PARTY / "akv-gpt-oss-a100.patch"


def vllm_command(
    model: ModelConfig, port: int, context_length: int, version: str, options: list[str]
) -> list[str]:
    """Build the command that serves a model in vLLM.

    Args:
        model: The model.
        port: The port of the server.
        context_length: The limit of the prompt and the output together.
        version: The version of vLLM.
        options: More options, which come after those of the model.

    Returns:
        The command as a list.
    """
    command = ["uvx", "--from", f"vllm=={version}", "vllm", "serve", model.name]
    command += ["--port", str(port), "--max-model-len", str(context_length)]
    return [*command, "--enable-auto-tool-choice", *model.vllm_options, *options]


def akv_command(
    model: ModelConfig, port: int, context_length: int, environment: Path, options: list[str]
) -> list[str]:
    """Build the command that serves a model in AKV.

    Args:
        model: The model.
        port: The port of the server.
        context_length: The limit of the prompt and the output together.
        environment: The Python environment from `install_akv`.
        options: More options, which come after those of the model.

    Returns:
        The command as a list.
    """
    command = [str(environment / "bin" / "python"), "-m", "akv.system.launch_server"]
    command += ["--model-path", model.name, "--port", str(port)]
    return [*command, "--context-length", str(context_length), *model.akv_options, *options]


def patch_sglang(source: Path, undo: bool = False) -> None:
    """Apply the patch that only makes gpt-oss faster on an A100, if it is not applied yet.

    Args:
        source: The copy of SGLang that AKV builds.
        undo: Remove the patch instead.

    Raises:
        RuntimeError: If the patch does not fit.
    """

    def git_apply(*options: str) -> bool:
        """Run git apply with the patch.

        Args:
            *options: The options.

        Returns:
            Whether it succeeded.
        """
        command = ["git", "apply", *options, str(SPEED_PATCH)]
        return subprocess.run(command, cwd=source, capture_output=True).returncode == 0

    direction = ["--reverse"] if undo else []
    if git_apply(*direction):
        return
    if not git_apply("--check", *([] if undo else ["--reverse"])):
        raise RuntimeError(f"{SPEED_PATCH} does not fit {source}")


def install_akv(environment: Path) -> None:
    """Install AKV in an environment of its own, once. Compiles Rust and C++.

    The speed patch is applied in any case, also to an older installation.

    Args:
        environment: Directory of the environment.
    """
    if (environment / "installed").exists():
        patch_sglang(SGLANG)
        return
    if SGLANG.exists():
        patch_sglang(SGLANG, undo=True)  # AKV refuses to build changed files
    subprocess.run(
        ["uv", "venv", "--python", "3.12", "--allow-existing", str(environment)], check=True
    )
    subprocess.run(
        ["uv", "pip", "install", "-e", str(paths.THIRD_PARTY / "AKV")],
        env=os.environ | {"VIRTUAL_ENV": str(environment)},
        check=True,
    )
    patch_sglang(SGLANG)
    (environment / "installed").touch()


def main(arguments: list[str] | None = None) -> None:
    """Replace this process by the server.

    Args:
        arguments: The options. Those of the process if None. What follows -- goes to the server.
    """
    arguments = list(sys.argv[1:] if arguments is None else arguments)
    options: list[str] = []
    if "--" in arguments:
        split = arguments.index("--")
        arguments, options = arguments[:split], arguments[split + 1 :]
    parser = argparse.ArgumentParser(
        prog="kv-retention serve",
        description="Start a model in vLLM or AKV. Options after -- go to the server.",
    )
    parser.add_argument("system", choices=PORTS)
    parser.add_argument("model", help="a name in configs/models, or a .yaml file")
    parser.add_argument("--port", type=int, help="default: 8000 for vllm, 30000 for akv")
    parser.add_argument("--context-length", type=int, default=CONTEXT_LENGTH)
    parser.add_argument("--vllm-version", default=VLLM_VERSION)
    parser.add_argument("--data-dir", type=Path, default=paths.DATA, help="for the AKV install")
    args = parser.parse_args(arguments)
    try:
        model = find_config(args.model)
    except ConfigError as error:
        parser.error(str(error))
    port = args.port or PORTS[args.system]
    variables = dict(os.environ)
    if args.system == "vllm":
        command = vllm_command(model, port, args.context_length, args.vllm_version, options)
    else:
        environment = args.data_dir.resolve() / "akv-environment"
        install_akv(environment)
        command = akv_command(model, port, args.context_length, environment, options)
        # As if the environment was activated: AKV starts programs from it, such as ninja.
        variables["VIRTUAL_ENV"] = str(environment)
        variables["PATH"] = f"{environment / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"
    os.execvpe(command[0], command, variables)
