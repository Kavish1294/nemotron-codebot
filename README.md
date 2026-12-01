# nemotron-codebot

A terminal coding assistant backed by a vLLM-served model. Two presets are included:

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
python codebot.py          # picks up whichever model the server is serving
```

Chat commands: `/add <path>`, `/save <path>`, `/clear`, `/exit`.

## Contributors

- Kavish Imam ([@Kavish1294](https://github.com/Kavish1294))
- Claude (Anthropic)
