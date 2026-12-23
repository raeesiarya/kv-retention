# Adding a model

Add one file to `configs/models`. Its name is the name of the model in this project:

```yaml
# configs/models/gpt-oss-20b.yaml
name: openai/gpt-oss-20b      # on Hugging Face, or a directory with the model
format: harmony               # see below
vllm_options: [--tool-call-parser, openai, --reasoning-parser, openai_gptoss]
akv_options: []               # optional, options of SGLang
```

Then check it, and start with a few tasks:

```bash
uv run pytest tests/test_configs.py
uv run kv-retention run --models MY-MODEL --tasks 5 --name pilot --dry-run
uv run --extra gpu kv-retention run --models MY-MODEL --tasks 5 --name pilot
```

The file can also be anywhere else: `--models path/to/model.yaml`.

The token ids, the tokens that end an output and the sampling settings are read from the files of the model on Hugging Face. If the chat template does not have the format that the file names, the commands stop and say so.

## Formats

| Format | Models | Tool calls |
| --- | --- | --- |
| `hermes` | Qwen2.5 | `<tool_call>{"name": ..., "arguments": ...}</tool_call>` |
| `hermes-thinking` | Qwen3 models that always reason, such as Qwen3-30B-A3B-Thinking-2507 | the same, after `</think>` |
| `harmony` | gpt-oss | messages with a recipient |

A model with another format needs some code: an entry in `FORMATS` in `src/kv_retention/models/formats.py`. It describes as text how a message opens, and has a function that reads the tool calls and the answer from an output. Add the token ids that you expect to `tests/test_configs.py`.

## Limits

- AKV must support the model. It is based on SGLang.
- A model with a repetition penalty cannot be measured in AKV (`docs/measurement.md`). `kv-retention measure --system transformers` can.
- BrowseComp-Plus has two agents. `harmony` models use the one for gpt-oss, and all others the one for Qwen.
- The context length is 131072 for all models. `--context-length` changes it.
- The first step of a run gives the model tasks with a known answer. It stops there if the model or its file does not work.
