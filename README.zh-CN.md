<p align="center">
  <img src="./icon.svg" alt="Hugging Face Transformers" width="64" height="64">
</p>

<h1 align="center">NoctNode Hugging Face Transformers</h1>

<p align="center">在 Python 中加载、修改和运行神经网络。第一个示例会在 GPU 上运行一个小型 BERT 模型，无需下载权重。</p>

| 环境 | 说明 |
| --- | --- |
| 镜像版本 | `5.27.1-py312-cuda13.2-r1` |
| 运行平台 | Ubuntu 24.04 · x86-64 · GPU |
| GPU 环境 | CUDA 13.2 · NVIDIA R595+ |
| 模型库 | Transformers 5.27.1 · Accelerate 1.12.0 |
| 运行时 | PyTorch 2.15.0 · Python 3.12 |
| 分词工具 | SentencePiece 0.2.1 |

创建实例时选择 **GPU** 套餐，在「预装环境与应用」中选择 **Hugging Face Transformers**，核对上表中的版本。实例运行后，打开网页终端或通过 SSH 登录。

## 离线验证模型推理

示例使用随机初始化的权重，验证张量形状和 GPU 计算。需要有实际语义的预测时，再加载预训练模型。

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

应输出 `cuda:0 (1, 4, 32)`，代表一条输入、四个词元，每个词元有 32 个特征。

## 使用预训练模型生成文本

下面的可选示例首次运行时会从 Hugging Face 下载公开权重。请在启动 Python 前设置缓存路径。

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

## 常见问题

**提示 CUDA 不可用？** 确认选择的是 GPU 实例。运行 `python -c 'import torch; print(torch.cuda.device_count())'`，查看 PyTorch 可用的设备数量。

**显存不足？** 缩短输入、降低批量大小或换用更小的模型。重新登录后设置相同的 `HF_HOME` 路径即可复用下载的权重。

> 请将文件保存在 `/home/work`，销毁实例前先备份到实例外。关闭终端后，运行中的实例仍会计费。
