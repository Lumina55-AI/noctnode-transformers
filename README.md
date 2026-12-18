<p align="center">
  <img src="./icon.svg" alt="Hugging Face Transformers" width="64" height="64">
</p>

<h1 align="center">NoctNode Hugging Face Transformers</h1>

<p align="center">Use Python to load, modify and run neural networks on a GPU. The first example builds a tiny BERT model without a download.</p>

| Environment | Details |
| --- | --- |
| Version | `5.27.1-py312-cuda13.2-r1` |
| Platform | Ubuntu 24.04 · x86-64 · GPU |
| GPU runtime | CUDA 13.2 · NVIDIA R595+ |
| Libraries | Transformers 5.27.1 · Accelerate 1.12.0 |
| Runtime | PyTorch 2.15.0 · Python 3.12 |
| Tokenizer | SentencePiece 0.2.1 |

Choose a **GPU** plan. Under **Preinstalled environment**, select **Hugging Face Transformers** and check the version above. Open the web terminal or connect over SSH when the instance is running.

## Run an offline forward pass

This example uses randomly initialized weights. It checks shapes and GPU execution. For meaningful predictions, load a trained model.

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

Expect `cuda:0 (1, 4, 32)`. There is one input, four tokens and 32 features per token.

## Generate text with a pretrained model

This optional example downloads public weights from Hugging Face the first time you run it. Set the cache before starting Python.

```bash
export HF_HOME=/home/work/huggingface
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

**CUDA unavailable?** Check that you chose a GPU instance. Run `python -c 'import torch; print(torch.cuda.device_count())'` to see how many devices PyTorch can access.

**Out of memory?** Shorten the input, reduce the batch size or try a smaller model. Keep `HF_HOME` the same across sessions to reuse downloads.

> Keep your files in `/home/work` and back them up outside the instance before destroying it. Closing a terminal does not stop billing for a running instance.
