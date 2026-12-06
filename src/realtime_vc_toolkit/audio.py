from __future__ import annotations

"""Audio file helpers for the voice converter."""

from pathlib import Path

import numpy as np
import soundfile as sf


def read_audio(path: Path) -> tuple[np.ndarray, int]:
    data, sample_rate = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data.mean(axis=1)
    return np.asarray(data, dtype=np.float32).reshape(-1), int(sample_rate)


def write_audio(path: Path, samples: np.ndarray, sample_rate: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.95:
        # Peak-normalize instead of hard-clipping the whole file; a raw VC
        # output commonly exceeds 1.0 on plosives and sounds "炸" when clipped.
        audio = audio * (0.95 / peak)
    sf.write(str(path), np.clip(audio, -0.95, 0.95), sample_rate)
