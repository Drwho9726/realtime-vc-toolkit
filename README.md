# Realtime VC Toolkit

> 这是一个可复用的 **实时语音转换工具包 / Seed-VC 适配层**，不是基础模型。

**音频输入 → 目标音色音频输出。** 不做 ASR、不经过 LLM、不做 TTS；直接保留说话内容和节奏，只替换音色。

```text
麦克风 / 系统音频 / 文件
  -> Seed-VC 零样本语音转换（流式块）
  -> 目标音色 WAV，或 VB-CABLE 虚拟麦克风
```

这是“实时变声/语音转换”项目，不是文字 TTS。想要“输入文字，用克隆音色朗读”，见另一个项目 `tts-clone-toolkit`。

## 功能

- **零样本**：给 1–30 秒参考音频即可，无需训练
- **实时流式**：默认 0.25 秒块，带 context / crossfade / SOLA
- **文件转换**：`convert input.wav -o out.wav`，输出保持输入采样率
- **实时输出**：`stream` 接麦克风或 loopback，输出到扬声器/VB-CABLE
- 支持 `--diffusion-steps`、`--block-seconds`、`--no-fp16`
- 无遥测、无自动上传

## 环境

- Windows 10/11 x64
- Python 3.10
- NVIDIA GPU 强烈推荐（RTX 3060 级别起；CPU 仅适合文件转换）
- 实时注入到 KOOK 时需要 VB-CABLE（可选）
- 首次运行会下载约 1.5 GB 模型

## 安装

```powershell
git clone https://github.com/Drwho9726/realtime-vc-toolkit
cd realtime-vc-toolkit
powershell -ExecutionPolicy Bypass -File setup.ps1
```

`setup.ps1` 会创建 `.venv`、安装 PyTorch 2.3.1 + cu121、`seed-vc==0.4.3` 和音频依赖。
模型权重不会随仓库分发，首次 `convert`/`stream` 时自动下载到 `checkpoints/`。

需要代理时：

```powershell
powershell -ExecutionPolicy Bypass -File setup.ps1 -Proxy http://127.0.0.1:YOUR_PORT
```

手动下载/模型清单见 [DOWNLOAD.md](DOWNLOAD.md)。

## 准备参考音色

把一个 1–30 秒、干净、单人的音频放到：

```text
voices/reference.wav
```

或在 `config.yaml` / `--ref-audio` 指定路径。参考音频只用于提取目标音色。

## 使用

### 文件转换

```powershell
.\.venv\Scripts\python.exe -m realtime_vc_toolkit.cli convert input.wav -o output.wav --ref-audio voices\reference.wav
```

输出采样率与输入一致。`input.wav` 可以是 WAV/FLAC/MP3 等 soundfile 支持的格式。

### 实时转换

```powershell
# 先列出设备，确认麦克风和 CABLE Input 名称
.\.venv\Scripts\python.exe -m realtime_vc_toolkit.cli devices

# 默认麦克风 -> CABLE Input
.\.venv\Scripts\python.exe -m realtime_vc_toolkit.cli stream --seconds 10

# 指定输入/输出
.\.venv\Scripts\python.exe -m realtime_vc_toolkit.cli stream `
  --input-device "Microphone" `
  --output-device "CABLE Input" `
  --seconds 30
```

实时链路：

```text
麦克风/系统输出 -> 0.25s 块 -> Seed-VC -> CABLE Input -> KOOK/游戏/直播
```

KOOK 麦克风选 `CABLE Output`，并关闭降噪/自动增益/回声消除。

### 自检

```powershell
.\.venv\Scripts\python.exe -m realtime_vc_toolkit.cli selftest
```

## 作为模块接入

项目是可安装的 Python 包；`setup.ps1` 最后会执行 `pip install -e .`。

```python
from pathlib import Path
from realtime_vc_toolkit import RealtimeVC, VCConfig

config = VCConfig(
    ref_audio=Path("voices/reference.wav"),
    output_device="CABLE Input",
)
vc = RealtimeVC(config)
vc.convert_file("input.wav", "output.wav")
# 或 vc.stream(seconds=10)
```

只处理音频块：

```python
vc.load()
converted = vc.process_block(block_at_model_sample_rate)
```

可以注入自己的后端（实现 `load()`、`process_block()`、`convert_file()`、`stream_live()`）：

```python
adapted = RealtimeVC(config, backend=my_backend)
```

不要直接依赖 `cli.py`；它只是示例入口。稳定 API 在 `realtime_vc_toolkit/__init__.py`。

## 配置

编辑 `config.yaml`（从 `config.example.yaml` 复制）：

| 配置 | 默认 | 说明 |
|---|---|---|
| `vc.ref_audio` | `voices/reference.wav` | 参考音色 |
| `vc.diffusion_steps` | 10 | 越低越快；4–10 适合实时 |
| `vc.inference_cfg_rate` | 0.7 | 相似度/可懂度权衡；0 更快 |
| `vc.fp16` | true | GPU 建议 true |
| `vc.block_seconds` | 0.25 | 实时块大小 |
| `vc.crossfade_seconds` | 0.04 | 块间交叉淡化 |
| `vc.extra_context_seconds` | 2.5 | 内容编码器上下文 |
| `vc.extra_dit_seconds` | 0.5 | DiT 额外上下文 |
| `vc.extra_right_seconds` | 0.02 | 右上下文/延迟 |
| `vc.max_prompt_seconds` | 3.0 | 参考音色最大使用长度 |
| `audio.input_device` | 空 | 空=默认麦克风 |
| `audio.output_device` | `CABLE Input` | 空=默认扬声器 |
| `paths.cache_dir` | `checkpoints` | 模型缓存 |

## 实测（RTX 4060 Ti 16GB）

测试条件：Seed-VC V1 tiny、10 步、0.25 秒块、参考音频约 10 秒；输入是一段 9.46 秒的 Edge TTS 语音。

- 文件转换（全上下文，高质量）：9.45 秒音频，耗时约 **0.82 s**，RTF 约 **0.09**
- 实时流式转换：40 块，单块推理约 **100–122 ms**，总耗时约 **4.9 s**，RTF 约 **0.51**
- ASR 回读：内容与输入一致
- 音色相似度（campplus cosine）：
  - 参考音色 vs 转换输出：**0.749**
  - 输入音色 vs 转换输出：**0.361**
- 首块包含预热/参考准备，约 0.8 秒；稳定后每块约 0.1 秒

实际端到端延迟 = 块等待 + 推理 + 声卡/虚拟线缓冲，通常约 **0.5–0.8 秒**；具体取决于设备和块大小。

## 优化建议

- 参考音频 3–10 秒；太短音色不稳，太长首次准备更慢。
- `block_seconds` 越小延迟越低，但必须保证单块推理时间 < 块时间。
- `diffusion_steps` 4–10；降低会更快但音质下降。
- `inference_cfg_rate=0` 可明显加速，但音色相似度可能下降。
- 实时时关闭其他 GPU 负载；使用 WASAPI/ASIO 低缓冲会更好。
- 想要更低延迟/更高相似度，可训练 RVC/Beatrice 固定音色模型；Seed-VC 的优势是零样本。

## 麦“炸”/爆音怎么排查

先别急着换模型，按下面顺序排查：

1. **默认麦克风 + 默认扬声器会形成声学反馈**：输出声音被麦克风再次录进去，听感就是啸叫/爆音。实时测试请用耳机，或把 `audio.output_device` 设为 `CABLE Input`，KOOK 麦克风选 `CABLE Output`。
2. **设备块大小与模型块大小不一致**：旧版本每块会补 441 个零，造成周期性“咔哒/炸”。当前版本已把设备回调块换算成模型 0.24 秒块（44.1 kHz 下 10,584 帧），并加了输出软限幅。
3. **麦克风增益太高**：Windows 麦克风级别建议降到 70–85%，关闭“麦克风增强/自动增益”；输入爆音会原样进入 VC 模型。
4. **静音/底噪也被转换**：当前没有 VAD；安静环境底噪会被放大。建议用带降噪的麦克风，或后续加 VAD。
5. **MME 延迟高/缓冲不稳**：用 `devices` 找到 WASAPI 设备，`--input-device`/`--output-device` 指定 WASAPI 名称，减少缓冲。
6. **模型本身的限制**：实时 V1 tiny 是 25M/22.05 kHz，质量低于离线 TTS/CosyVoice；如果以上都正常仍有金属音/颗粒感，再考虑 Seed-VC V2（更重）或训练 RVC/Beatrice 固定音色模型。

## 测试

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
```

当前 5 个单元测试覆盖配置、WAV 读写和实时块长度换算；文件转换与实时 `stream` 已做真实模型冒烟测试。

## 隐私与许可

- 只转换你有权使用的声音；不要克隆公众人物、未成年人或未经同意的人声。
- 参考音频、输入音频、输出音频都不要提交到公开仓库。
- 本项目整体 **GPL-3.0**，因为依赖 Seed-VC（GPL-3.0）。
- 模型权重许可见各自模型卡；详见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。

## 已知问题

见 [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md)。

## License

GPL-3.0，见 [LICENSE](LICENSE)。
