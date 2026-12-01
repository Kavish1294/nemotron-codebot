# nemotron-codebot

A terminal coding assistant backed by a vLLM-served model. It can explore and
change a project folder: the model lists, reads and searches files on its own,
and proposes edits (shown as a diff) and shell commands that you approve with
`y` before anything happens. Two presets are included:

| Preset     | Model                                            | Minimum hardware                                  |
|------------|--------------------------------------------------|---------------------------------------------------|
| `nemotron` | `nvidia/NVIDIA-Nemotron-3-Ultra-550B-A55B-NVFP4` | 4x B200/GB200 or 8x H100 (BF16: 8x B200/H200 or 16x H100) |
| `gemma`    | `google/gemma-4-31B-it`                          | 1x 80GB GPU                                       |

## Server (Linux GPU host)

```bash
pip install vllm
./serve.sh nemotron        # Nemotron 3 Ultra, tensor parallel 8
TP=4 ./serve.sh nemotron   # Nemotron on 4x B200/GB200
./serve.sh gemma           # Gemma 4 31B on one GPU
TP=2 ./serve.sh gemma      # Gemma on 2x A100/H100
```

## Client

```bash
pip install openai
export VLLM_URL=http://<gpu-host>:8000/v1
python codebot.py ~/code/myproject   # project folder; defaults to the current directory
```

Both presets start vLLM with tool calling enabled. The bot can only touch files
inside the project folder you give it.

| Tool           | What it does                                   | Asks first |
|----------------|------------------------------------------------|------------|
| `list_files`   | List files (skips `.git`, `node_modules`, venvs) | no       |
| `read_file`    | Read a file, optionally a line range           | no         |
| `search`       | Regex search across files                      | no         |
| `edit_file`    | Replace one exact snippet, shown as a diff     | yes        |
| `write_file`   | Create or overwrite a file, shown as a diff    | yes        |
| `run_command`  | Run a shell command in the project folder      | yes        |

Old turns are dropped when the conversation passes `CONTEXT_BUDGET` tokens
(default 24000, sized for Gemma's 32K window). Raise it for Nemotron, e.g.
`CONTEXT_BUDGET=200000`.

Chat commands: `/add <path>`, `/save <path>`, `/context`, `/clear`, `/exit`.

## Contributors

- Kavish Imam ([@Kavish1294](https://github.com/Kavish1294))
- Claude (Anthropic)
