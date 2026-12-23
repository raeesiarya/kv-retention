"""The command `kv-retention`, without a GPU."""

import importlib
import subprocess
import sys

import pytest

from kv_retention import cli


@pytest.mark.parametrize("name", cli.COMMANDS)
def test_every_command_has_help(name, capsys):
    """Show the options of every command.

    Args:
        name: The name of the command.
        capsys: Captures what is printed.
    """
    assert callable(importlib.import_module(f"kv_retention.{cli.COMMANDS[name][0]}").main)
    with pytest.raises(SystemExit) as stopped:
        cli.main([name, "--help"])
    assert stopped.value.code == 0
    assert f"usage: kv-retention {name}" in capsys.readouterr().out


def test_usage_and_unknown_commands(capsys):
    """Show the commands without any argument, and stop at an unknown one.

    Args:
        capsys: Captures what is printed.
    """
    cli.main([])
    assert "doctor" in capsys.readouterr().out
    with pytest.raises(SystemExit, match="unknown command: x"):
        cli.main(["x"])


def test_the_commands_import_no_torch():
    """Reports and figures are made on machines without a GPU."""
    modules = [f"kv_retention.{m}" for m, _ in cli.COMMANDS.values()]
    code = f"import sys, {', '.join(modules)}; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0
