from __future__ import annotations

"""Streaming Seed-VC adapter.

The streaming buffer/context/SOLA math follows Seed-VC's real-time GUI
(GPL-3.0); this project is therefore GPL-3.0 as well.
"""

import logging
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from .audio import read_audio, write_audio
from .config import PROJECT_ROOT, VCConfig

LOGGER = logging.getLogger(__name__)


class VCError(RuntimeError):
    """A user-facing voice-conversion problem."""


class SeedVCEngine:
    """Zero-shot audio-to-audio conversion with Seed-VC V1 realtime weights."""

    def __init__(self, config: VCConfig) -> None:
        self.config = config
        self.ref_audio = Path(config.ref_audio)
        self.model_set = None
        self.device = None
        self.sr = 0
        self.hop_length = 0
        self._prompt_condition = None
        self._mel2 = None
        self._style2 = None
        self._input_wav = None
        self._input_wav_res = None
        self._sola_buffer = None
        self._fade_in = None
        self._fade_out = None
        self._block_frame = 0
        self._block_frame_16k = 0
        self._crossfade_frame = 0
        self._sola_buffer_frame = 0
        self._sola_search_frame = 0
        self._skip_head = 0
        self._skip_tail = 0
        self._return_length = 0
        self._extra_context = 0.0

    @property
    def loaded(self) -> bool:
        return self.model_set is not None

    def load(self) -> None:
        if self.model_set is not None:
            return
        if not self.ref_audio.is_file():
            raise VCError(
                f"找不到参考音频：{self.ref_audio}\n"
                "请放入 voices/reference.wav，或修改 config.yaml 的 vc.ref_audio。"
            )
        # Seed-VC caches models relative to CWD.  Change directory before
        # importing it, because inference_realtime configures HF_HUB_CACHE at
        # import time.
        old_cwd = Path.cwd()
        os.chdir(PROJECT_ROOT)
        try:
            try:
                import librosa
                import torch
                from seed_vc.inference_realtime import load_models
            except ImportError as exc:  # pragma: no cover
                raise VCError(
                    "无法导入 Seed-VC，请先运行 setup.ps1 安装依赖："
                    f"{exc}"
                ) from exc
            args = SimpleNamespace(
                f0_condition=False,
                checkpoint=None,
                config_path=None,
                fp16=bool(self.config.fp16),
            )
            started = time.perf_counter()
            LOGGER.info("加载 Seed-VC（首次会下载模型，见 DOWNLOAD.md）...")
            self.model_set = load_models(args)
        finally:
            os.chdir(old_cwd)

        import seed_vc.inference_realtime as realtime

        self.device = realtime.device
        self.sr = int(self.model_set[-1]["sampling_rate"])
        self.hop_length = int(self.model_set[-1]["hop_size"])
        if self.config.fp16 and self.device.type != "cuda":
            LOGGER.warning("非 CUDA 设备：已关闭 fp16。")
            self.config.fp16 = False

        # Reference prompt, style and mel are computed once per reference.
        ref_wave, _ = librosa.load(str(self.ref_audio), sr=self.sr)
        self._reference_wave = np.asarray(ref_wave, dtype=np.float32)
        self._prepare_target()
        self._prepare_stream_state()
        LOGGER.info(
            "Seed-VC 已加载（%.1fs），采样率 %d Hz；参考：%s",
            time.perf_counter() - started,
            self.sr,
            self.ref_audio.name,
        )

    def _prepare_target(self) -> None:
        import torch
        import torchaudio

        model, semantic_fn, _f0_fn, _vocoder_fn, campplus_model, to_mel, _ = self.model_set
        wave = self._reference_wave[: int(self.sr * self.config.max_prompt_seconds)]
        wave_t = torch.from_numpy(wave).to(self.device)
        ori_16k = torchaudio.functional.resample(wave_t, self.sr, 16000)
        s_ori = semantic_fn(ori_16k.unsqueeze(0))
        feat = torchaudio.compliance.kaldi.fbank(
            ori_16k.unsqueeze(0), num_mel_bins=80, dither=0, sample_frequency=16000
        )
        feat = feat - feat.mean(dim=0, keepdim=True)
        self._style2 = campplus_model(feat.unsqueeze(0))
        self._mel2 = to_mel(wave_t.unsqueeze(0))
        target_lengths = torch.LongTensor([self._mel2.size(2)]).to(self._mel2.device)
        self._prompt_condition = model.length_regulator(
            s_ori, ylens=target_lengths, n_quantizers=3, f0=None
        )[0]

    def _prepare_stream_state(self) -> None:
        import torch

        sr = self.sr
        zc = sr // 50
        self._zc = zc
        self._block_frame = int(round(self.config.block_seconds * sr / zc)) * zc
        self._block_frame_16k = 320 * self._block_frame // zc
        self._crossfade_frame = int(round(self.config.crossfade_seconds * sr / zc)) * zc
        self._sola_buffer_frame = min(self._crossfade_frame, 4 * zc)
        self._sola_search_frame = zc
        extra_frame = int(round(self.config.extra_context_seconds * sr / zc)) * zc
        extra_right = int(round(self.config.extra_right_seconds * sr / zc)) * zc
        self._extra_context = self.config.extra_context_seconds
        self._skip_head = extra_frame // zc
        self._skip_tail = extra_right // zc
        self._return_length = (
            self._block_frame + self._sola_buffer_frame + self._sola_search_frame
        ) // zc
        total = extra_frame + self._crossfade_frame + self._sola_search_frame + self._block_frame + extra_right
        self._input_wav = torch.zeros(total, device=self.device, dtype=torch.float32)
        self._input_wav_res = torch.zeros(320 * total // zc, device=self.device, dtype=torch.float32)
        self._sola_buffer = torch.zeros(self._sola_buffer_frame, device=self.device, dtype=torch.float32)
        self._fade_in = torch.sin(
            0.5 * np.pi * torch.linspace(0, 1, steps=self._sola_buffer_frame, device=self.device)
        ) ** 2
        self._fade_out = 1 - self._fade_in

    @staticmethod
    def _crossfade(chunk1: np.ndarray, chunk2: np.ndarray, overlap: int) -> np.ndarray:
        fade_out = np.cos(np.linspace(0, np.pi / 2, overlap)) ** 2
        fade_in = np.cos(np.linspace(np.pi / 2, 0, overlap)) ** 2
        chunk2[:overlap] = chunk2[:overlap] * fade_in + chunk1[-overlap:] * fade_out
        return chunk2

    def _infer(self) -> "object":
        import torch

        model, semantic_fn, _f0_fn, vocoder_fn, _campplus, _to_mel, _ = self.model_set
        ce_diff = int((self.config.extra_context_seconds - self.config.extra_dit_seconds) * 50)
        s_alt = semantic_fn(self._input_wav_res.unsqueeze(0))
        s_alt = s_alt[:, ce_diff:]
        target_lengths = torch.LongTensor(
            [
                (self._skip_head + self._return_length + self._skip_tail - ce_diff)
                / 50
                * self.sr
                // self.hop_length
            ]
        ).to(s_alt.device)
        cond = model.length_regulator(s_alt, ylens=target_lengths, n_quantizers=3, f0=None)[0]
        cat_condition = torch.cat([self._prompt_condition, cond], dim=1)
        use_fp16 = bool(self.config.fp16 and self.device.type == "cuda")
        with torch.autocast(device_type=self.device.type, dtype=torch.float16, enabled=use_fp16):
            vc_target = model.cfm.inference(
                cat_condition,
                torch.LongTensor([cat_condition.size(1)]).to(self._mel2.device),
                self._mel2,
                self._style2,
                None,
                n_timesteps=int(self.config.diffusion_steps),
                inference_cfg_rate=float(self.config.inference_cfg_rate),
            )
            vc_target = vc_target[:, :, self._mel2.size(-1):]
            vc_wave = vocoder_fn(vc_target).squeeze()
        output_len = self._return_length * self.sr // 50
        tail_len = self._skip_tail * self.sr // 50
        return vc_wave[-output_len - tail_len: -tail_len]

    def process_block(self, block: np.ndarray) -> np.ndarray:
        """Convert one block at the model sample rate; returns one block."""
        import torch
        import torchaudio

        block = np.asarray(block, dtype=np.float32).reshape(-1)
        if block.size < self._block_frame:
            block = np.pad(block, (0, self._block_frame - block.size))
        elif block.size > self._block_frame:
            block = block[: self._block_frame]
        block_t = torch.from_numpy(block).to(self.device)
        self._input_wav[:-self._block_frame] = self._input_wav[self._block_frame:].clone()
        self._input_wav[-self._block_frame:] = block_t
        # Resampling the full context is simple and fast enough at ~4 blocks/s.
        res = torchaudio.functional.resample(self._input_wav, self.sr, 16000)
        if res.numel() >= self._input_wav_res.numel():
            self._input_wav_res[:] = res[-self._input_wav_res.numel():]
        else:
            self._input_wav_res[-res.numel():] = res
        infer = self._infer()
        conv_input = infer[None, None, : self._sola_buffer_frame + self._sola_search_frame]
        cor_nom = torch.nn.functional.conv1d(conv_input, self._sola_buffer[None, None, :])
        cor_den = torch.sqrt(
            torch.nn.functional.conv1d(
                conv_input ** 2,
                torch.ones(1, 1, self._sola_buffer_frame, device=self.device),
            )
            + 1e-8
        )
        tensor = cor_nom[0, 0] / cor_den[0, 0]
        sola_offset = int(torch.argmax(tensor).item()) if tensor.numel() > 1 else 0
        infer = infer[sola_offset:]
        infer[: self._sola_buffer_frame] *= self._fade_in
        infer[: self._sola_buffer_frame] += self._sola_buffer * self._fade_out
        self._sola_buffer[:] = infer[
            self._block_frame : self._block_frame + self._sola_buffer_frame
        ]
        return infer[: self._block_frame].detach().cpu().numpy()

    def reset(self) -> None:
        if self._input_wav is None:
            return
        self._input_wav.zero_()
        self._input_wav_res.zero_()
        self._sola_buffer.zero_()

    def convert_file(self, source: Path, output: Path) -> tuple[int, float]:
        """High-quality full-context conversion for a complete audio file.

        The live path is chunked for latency; file conversion uses the entire
        source at once, avoiding block-boundary artifacts.  It is not real-time.
        """
        import librosa
        import torch
        import torchaudio

        if not self.loaded:
            self.load()
        samples, source_sr = read_audio(source)
        model_wave = librosa.resample(samples, orig_sr=source_sr, target_sr=self.sr)
        source_t = torch.from_numpy(model_wave).to(self.device)[None, :]
        source_16k = torchaudio.functional.resample(source_t, self.sr, 16000)
        model, semantic_fn, _f0_fn, vocoder_fn, _campplus, to_mel, _ = self.model_set
        started = time.perf_counter()
        with torch.inference_mode():
            s_alt = semantic_fn(source_16k)
            source_mel = to_mel(source_t.float())
            lengths = torch.LongTensor([source_mel.size(2)]).to(self.device)
            cond = model.length_regulator(
                s_alt, ylens=lengths, n_quantizers=3, f0=None
            )[0]
            cat_condition = torch.cat([self._prompt_condition, cond], dim=1)
            use_fp16 = bool(self.config.fp16 and self.device.type == "cuda")
            with torch.autocast(
                device_type=self.device.type,
                dtype=torch.float16,
                enabled=use_fp16,
            ):
                vc_mel = model.cfm.inference(
                    cat_condition,
                    torch.LongTensor([cat_condition.size(1)]).to(self._mel2.device),
                    self._mel2,
                    self._style2,
                    None,
                    n_timesteps=int(self.config.diffusion_steps),
                    inference_cfg_rate=float(self.config.inference_cfg_rate),
                )
                vc_mel = vc_mel[:, :, self._mel2.size(-1):]
                vc_wave = vocoder_fn(vc_mel).squeeze().detach().cpu().numpy()
        audio = librosa.resample(vc_wave, orig_sr=self.sr, target_sr=source_sr)
        expected = int(round(len(samples) / source_sr * source_sr))
        if audio.size > expected:
            audio = audio[:expected]
        write_audio(output, audio, source_sr)
        elapsed = time.perf_counter() - started
        LOGGER.info(
            "文件转换完成：输入 %.2fs，输出 %.2fs，耗时 %.2fs，RTF %.2f",
            len(samples) / source_sr,
            audio.size / source_sr,
            elapsed,
            elapsed / max(1e-9, len(samples) / source_sr),
        )
        return source_sr, audio.size / source_sr

    def _device_block_frames(self, device_sr: int) -> int:
        """Match device callback frames to the model's rounded block length.

        A 0.25 s request at 44.1 kHz becomes 11,025 device frames, while the
        model's 50 Hz-aligned block is 5,292 @ 22,050 Hz (0.24 s).  Padding the
        difference with zeros every block causes periodic clicks.  Convert the
        model block back to device frames instead.
        """
        return max(1, int(round(self._block_frame * device_sr / self.sr)))

    def stream_live(self, seconds: float = 0.0) -> None:
        """Capture a microphone, convert, and play to a speaker/VB-CABLE."""
        import queue
        import threading

        import librosa
        import sounddevice as sd

        if not self.loaded:
            self.load()

        def find_device(name: str, kind: str) -> int | None:
            if not name:
                return None
            needle = name.casefold()
            matches: list[tuple[int, dict]] = []
            for index, device in enumerate(sd.query_devices()):
                channels = device[f"max_{kind}_channels"]
                if channels > 0 and needle in device["name"].casefold():
                    matches.append((index, device))
            if not matches:
                raise VCError(f"找不到{kind}设备：{name!r}")
            # Prefer WASAPI/ASIO over MME when names collide; it has much
            # lower and more stable buffering.
            for index, device in matches:
                host = sd.query_hostapis(device["hostapi"])["name"].casefold()
                if "wasapi" in host or "asio" in host:
                    return index
            return matches[0][0]

        input_index = find_device(self.config.input_device, "input")
        output_index = find_device(self.config.output_device, "output")
        input_index = input_index if input_index is not None else sd.default.device[0]
        output_index = output_index if output_index is not None else sd.default.device[1]
        device = (input_index, output_index)
        info = sd.query_devices(input_index)
        device_sr = int(round(float(info["default_samplerate"])))
        block_frames = self._device_block_frames(device_sr)
        input_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=8)
        output_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=8)
        stop = threading.Event()

        def worker() -> None:
            while not stop.is_set():
                try:
                    block = input_queue.get(timeout=0.2)
                except queue.Empty:
                    continue
                try:
                    model_block = librosa.resample(
                        block,
                        orig_sr=device_sr,
                        target_sr=self.sr,
                    )
                    converted = self.process_block(model_block)
                    converted = librosa.resample(
                        converted,
                        orig_sr=self.sr,
                        target_sr=device_sr,
                    )
                    if output_queue.full():
                        output_queue.get_nowait()
                    output_queue.put_nowait(converted)
                except Exception:  # noqa: BLE001
                    LOGGER.exception("实时转换块失败")

        def callback(indata, outdata, frames, _time, status) -> None:
            if status:
                LOGGER.debug("音频状态：%s", status)
            block = np.clip(indata[:, 0], -1.0, 1.0).copy()
            try:
                input_queue.put_nowait(block)
            except queue.Full:
                LOGGER.debug("实时输入队列已满，丢弃一块")
            try:
                output = output_queue.get_nowait()
                count = min(frames, output.size)
                outdata[:count, 0] = np.clip(output[:count], -0.98, 0.98)
                if count < frames:
                    outdata[count:, 0] = 0
            except queue.Empty:
                outdata.fill(0)

        self.reset()
        thread = threading.Thread(target=worker, name="vc-worker", daemon=True)
        thread.start()
        started = time.perf_counter()
        LOGGER.info(
            "实时转换：输入=%s 输出=%s | %.2fs 块 | Ctrl+C 停止",
            input_index if input_index is not None else "默认",
            output_index if output_index is not None else "默认",
            self.config.block_seconds,
        )
        if input_index == sd.default.device[0] and output_index == sd.default.device[1]:
            LOGGER.warning(
                "当前是默认麦克风+默认扬声器，容易产生回声/啸叫；"
                "请用耳机，或把输出设为 CABLE Input。"
            )
        try:
            with sd.Stream(
                samplerate=device_sr,
                blocksize=block_frames,
                device=device,
                channels=1,
                dtype="float32",
                callback=callback,
            ):
                while seconds <= 0 or time.perf_counter() - started < seconds:
                    time.sleep(0.1)
        except KeyboardInterrupt:
            LOGGER.info("已停止")
        finally:
            stop.set()
            thread.join(timeout=3.0)
