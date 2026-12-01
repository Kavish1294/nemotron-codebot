# nemotron-codebot

A terminal coding assistant backed by NVIDIA Nemotron 3 Ultra, served with vLLM.

## Server (Linux GPU host)

NVFP4 needs 4x B200/GB200 or 8x H100; BF16 needs 8x B200/H200 or 16x H100.

```bash
pip install vllm
./serve.sh                 # NVFP4, tensor parallel 8
TP=4 ./serve.sh            # NVFP4 on 4x B200/GB200
```

## Client

```bash
pip install openai
export VLLM_URL=http://<gpu-host>:8000/v1
python codebot.py
```

Chat commands: `/add <path>`, `/save <path>`, `/clear`, `/exit`.
