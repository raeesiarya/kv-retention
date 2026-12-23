"""Write the tasks of SWE-bench Verified to a file, for the recorder.

    uv run --no-project --with datasets python scripts/export_swebench.py TASKS.jsonl

`kv-retention run` calls this when the file is missing.
"""

import json
import os
import sys

from datasets import load_dataset

out = sys.argv[1]
with open(out + ".part", "w", encoding="utf-8") as stream:
    for row in load_dataset("princeton-nlp/SWE-bench_Verified", split="test"):
        task = {"id": row["instance_id"], "text": row["problem_statement"]}
        stream.write(json.dumps(task) + "\n")
os.replace(out + ".part", out)
