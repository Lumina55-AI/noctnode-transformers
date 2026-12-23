<p align="center">
  <img src="./icon.svg" alt="Hugging Face Transformers" width="64" height="64">
</p>

<h1 align="center">NoctNode Hugging Face Transformers</h1>

<p align="center">Load, customize, and run neural networks on NVIDIA GPUs. The first check runs a tiny BERT model offline with no weight downloads.</p>

| Environment | Details |
| --- | --- |
| Version | `5.27.1-py312-cuda13.2-r3` |
| Platform | Ubuntu 24.04 · x86-64 · GPU |
| CUDA Toolkit | Full CUDA Toolkit 13.2.1 (`nvcc` in `/usr/local/cuda/bin`) · NVIDIA R595+ |
| Model stack | Transformers 5.27.1 · Accelerate 1.12.0 · SentencePiece 0.2.1 |
| Runtime | PyTorch 2.15.0 · torchvision 0.29.2 · Python 3.12 |

Includes the **full CUDA Toolkit and `nvcc`**, GCC/G++, and standard shell tools. Pretrained weights and datasets are not bundled. Downloaded weights reuse `~/.cache/huggingface` on `/home/work` by default.

Choose a **GPU** plan. Under **Preinstalled environment**, select **Hugging Face Transformers** and check the version shown above. Once the instance is running, open the web terminal or connect over SSH.

## Offline GPU inference check

This example uses random weights to confirm tensor shapes and GPU execution without network access.

```bash
cd /home/work
python - <<'PY'
import torch
from transformers import BertConfig, BertModel

assert torch.cuda.is_available(), "CUDA unavailable"
config = BertConfig(vocab_size=128, hidden_size=32, num_hidden_layers=1,
                    num_attention_heads=2, intermediate_size=64)
model = BertModel(config).to("cuda").eval()
inputs = torch.tensor([[1, 2, 3, 4]], device="cuda")
with torch.inference_mode():
    result = model(inputs).last_hidden_state
print(result.device, tuple(result.shape))
PY
```

Expect `cuda:0 (1, 4, 32)`.

## Generate text with a pretrained model (optional)

The optional snippet downloads public weights on the first run into `~/.cache/huggingface` on the data disk. Pass `HF_HOME=/home/work/custom-hf` inline only if you want a custom directory.

```bash
cd /home/work
python - <<'PY'
from transformers import pipeline

generate = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct",
                    device=0, dtype="auto")
chat = [{"role": "user", "content": "Name two colors."}]
reply = generate(chat, max_new_tokens=32, do_sample=False)
print(reply[0]["generated_text"][-1]["content"])
PY
```

## Troubleshooting

**CUDA unavailable?** Confirm you chose a GPU plan and run `python -c 'import torch; print(torch.cuda.device_count())'`.

**Installing extra packages?** System Python keeps `externally-managed-environment` protection. Create a project virtual environment that reuses preinstalled libraries: `python -m venv --system-site-packages .venv && source .venv/bin/activate`, then install with `python -m pip install`.

**Out of GPU memory?** Shorten input sequences, reduce batch size, or pick a smaller model. Cached weights remain under `~/.cache/huggingface` across reconnects while the instance exists.

> Save your work in `/home/work` and back it up outside the instance before destroying it. Closing the terminal leaves the instance running and billable.
