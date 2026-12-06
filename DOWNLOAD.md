# 缺失文件下载清单

仓库只包含源码和文档。Seed-VC 包、模型权重、PyTorch wheel 和参考音频都不入库。

## 1. 基础环境

| 组件 | 要求 | 下载 |
|---|---|---|
| Python | 3.10.x | https://www.python.org/downloads/ |
| Git | 任意较新版本 | https://git-scm.com/download/win |
| NVIDIA 驱动 | CUDA 12.1 对应版本 | https://www.nvidia.com/Download/index.aspx |
| VB-CABLE | 实时注入可选 | https://vb-audio.com/Cable/ |

## 2. Python 包

`setup.ps1` 会安装：

```text
seed-vc==0.4.3
sounddevice>=0.5.0
soundfile>=0.12.1
torch==2.3.1+cu121
torchaudio==2.3.1+cu121
```

Seed-VC 是 GPL-3.0：https://pypi.org/project/seed-vc/0.4.3/

## 3. PyTorch wheel

| 文件 | 大小 | 下载 |
|---|---:|---|
| `torch-2.3.1+cu121-cp310-cp310-win_amd64.whl` | 2,423,503,526 B | https://mirrors.nju.edu.cn/pytorch/whl/cu121/torch-2.3.1%2Bcu121-cp310-cp310-win_amd64.whl |
| `torchaudio-2.3.1+cu121-cp310-cp310-win_amd64.whl` | 4,062,356 B | https://mirrors.nju.edu.cn/pytorch/whl/cu121/torchaudio-2.3.1%2Bcu121-cp310-cp310-win_amd64.whl |
| `torchvision-0.18.1+cu121-cp310-cp310-win_amd64.whl` | 5,678,698 B | https://mirrors.nju.edu.cn/pytorch/whl/cu121/torchvision-0.18.1%2Bcu121-cp310-cp310-win_amd64.whl |

放置 `wheels/`；或让 setup 下载。

## 4. Seed-VC 模型（首次运行自动下载）

缓存目录：`checkpoints/`（不要提交）。首次 `convert`/`stream` 会自动从 Hugging Face 下载：

| 仓库 | 文件 | 说明 |
|---|---|---|
| `Plachta/Seed-VC` | `DiT_uvit_tat_xlsr_ema.pth` | V1 实时主模型，约 142 MB |
| `Plachta/Seed-VC` | `config_dit_mel_seed_uvit_xlsr_tiny.yml` | 配置 |
| `funasr/campplus` | `campplus_cn_common.bin` | 音色 embedding，约 28 MB |
| `FunAudioLLM/CosyVoice-300M` | `hift.pt` | HiFT vocoder，约 83 MB |
| `facebook/wav2vec2-xls-r-300m` | 模型/配置 | 内容编码器，约 1.2 GB |

如果 Hugging Face 直连失败，可设置镜像后重试：

```powershell
$env:HF_ENDPOINT = "https://hf-mirror.com"
.\.venv\Scripts\python.exe -m realtime_vc_toolkit.cli convert input.wav -o out.wav
```

手动放置时保持 Hugging Face cache 结构，或使用 `huggingface_hub` 下载到默认缓存。

## 5. 参考音频

`voices/reference.wav` 由用户自行提供，仓库不包含任何个人声音。

- 1–30 秒，建议 3–10 秒
- 干净、单人、少噪声
- 必须拥有克隆授权

## 6. 自检

```powershell
.\.venv\Scripts\python.exe -m realtime_vc_toolkit.cli selftest
```
