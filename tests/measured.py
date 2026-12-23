"""Measured steps without a server."""


def make_step(task, *, more=None, **drawn):
    """Build a step with the given draws per condition, such as full="aab".

    The others draw as Full, and the random control never does. All actions use the same tool.

    Args:
        task: The id of the task.
        more: Other fields of the step, which replace the usual ones.
        **drawn: The draws by condition, one letter per draw.

    Returns:
        The step as in its JSON file.
    """
    full = drawn.get("full", "aa")
    names = ("new", "text", "kv", "full", "full_again", "text_contiguous")
    draws = dict.fromkeys(names, full) | {"random_control": "z" * len(full)}
    conditions = {
        name: {"actions": [["answer", str(x)] for x in values], "tools": ["bash:ls"] * len(values)}
        for name, values in (draws | drawn).items()
    }
    step = {"task": task, "step": 3, "tokens": {"P": 10, "S": 20, "O": 60, "N": 10}}
    step |= {"tool": "bash:ls", "answered_tool": None, "outcome": "solved"}
    step |= {
        "harness_in_newest": False,
        "harness_tokens_in_old": 20,
        "only_in_old": [],
        "conditions": conditions,
    }
    return step | (more or {})
