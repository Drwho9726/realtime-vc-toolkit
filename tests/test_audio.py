from __future__ import annotations

import numpy as np

from realtime_vc_toolkit.audio import read_audio, write_audio


def test_wav_roundtrip(tmp_path):
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    samples = 0.2 * np.sin(2 * np.pi * 440 * t)
    path = tmp_path / "test.wav"
    write_audio(path, samples, sr)
    loaded, loaded_sr = read_audio(path)
    assert loaded_sr == sr
    assert loaded.shape == samples.shape
    assert np.max(np.abs(loaded - samples)) < 1e-3
