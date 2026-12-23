# Recording trajectories

The agents run unmodified. They use a proxy as their model server, which passes every model call on to vLLM and stores it with the token ids that vLLM returns. The source of every token is read from these ids, at the special tokens that open a message, so the chat template is never rendered a second time.

`kv-retention run --steps record` does all of this. To use the proxy with an agent of your own, start the two servers and point the agent to `http://localhost:8100/v1`:

```bash
uv run kv-retention serve vllm gpt-oss-20b
uv run kv-retention proxy --model gpt-oss-20b --benchmark swebench --tasks TASKS.jsonl --out DIRECTORY
uv run kv-retention check DIRECTORY
```

`TASKS.jsonl` has the fields `id` and `text`. The task of a request is the one whose text occurs in the first user message.

Every task has a directory with two files per model call, and `outcome.json` after the evaluation. `recording.json` in the directory above holds the benchmark and the model. The measurement reads them from there, so the directories can be renamed.

`load_trajectory(directory)` in `kv_retention.trajectories.store` returns the steps with their token ids, sources, sampling settings and times. Conventions:

- The tokens that open and close a message have the source of the message. Tool definitions belong to `P`, and the generation prefix that opens the output belongs to `N_t`.
- Error messages of the harness count as tool responses. Their tokens are marked in `harness`, so that results can also be reported without them.
- A call whose output the agent discarded is stored, but it is not a step.
- The time of a tool call is the time between two model calls and includes the overhead of the harness.
- The gpt-oss agent of BrowseComp-Plus uses the Responses API, for which vLLM returns no token ids. The proxy sends its requests as chat completions.
- mini-swe-agent compacts the context by default. `configs/mini-swe-agent.yaml` turns this off.
