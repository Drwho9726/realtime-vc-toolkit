# 第三方组件与许可

本项目是 Seed-VC 的实时/文件封装，**整体按 GPL-3.0 分发**，因为 Seed-VC 是 GPL-3.0。

## Seed-VC

- 项目：`Plachtaa/seed-vc`
- 许可证：GPL-3.0
- PyPI 包：`seed-vc==0.4.3`
- 本项目复用其实时缓冲区、context、SOLA/crossfade 逻辑，并调用其推理接口。
- 本项目不包含 Seed-VC 的模型权重。

## 模型权重（不入库）

首次运行 `convert`/`stream` 时，Seed-VC 会从 Hugging Face 下载：

| 仓库 | 文件 | 用途 |
|---|---|---|
| `Plachta/Seed-VC` | `DiT_uvit_tat_xlsr_ema.pth`、`config_dit_mel_seed_uvit_xlsr_tiny.yml` | VC 主模型 |
| `funasr/campplus` | `campplus_cn_common.bin` | 音色 embedding |
| `FunAudioLLM/CosyVoice-300M` | `hift.pt` | HiFT vocoder |
| `facebook/wav2vec2-xls-r-300m` | 模型/配置 | 内容编码器 |

各权重的许可/使用条款见对应模型卡；本仓库不 redistributing 权重。

## PyTorch / torchaudio

- 许可证：BSD 风格；见 PyTorch 仓库。
- 本仓库不包含 wheel；`setup.ps1` 从镜像下载。

## 其他

- `sounddevice`、`soundfile`、`numpy` 等依赖按各自许可证使用。
- 实时输出可接 VB-CABLE（VB-Audio 捐赠软件，需自行安装）。
- 本文件不是法律意见；发布/商用前请自行确认所有许可证和声音权利。
