from __future__ import annotations

import numpy as np

from realtime_vc_toolkit import RealtimeVC, VCConfig


class _Backend:
    sr = 22050

    def __init__(self) -> None:
        self.loaded = False
        self.streamed = False

    def load(self) -> None:
        self.loaded = True

    def process_block(self, block: np.ndarray) -> np.ndarray:
        return np.asarray(block, dtype=np.float32)

    def convert_file(self, source, output):
        output.write_bytes(b"RIFF")
        return 22050, 0.0

    def stream_live(self, seconds: float = 0.0) -> None:
        self.streamed = True


def test_public_facade_delegates(tmp_path):
    backend = _Backend()
    vc = RealtimeVC(config=VCConfig(), backend=backend)
    assert vc.sample_rate == 22050
    vc.load()
    assert backend.loaded is True
    source = tmp_path / "in.wav"
    output = tmp_path / "out.wav"
    source.write_bytes(b"RIFF")
    sr, seconds = vc.convert_file(source, output)
    assert sr == 22050
    assert seconds == 0.0
    assert output.is_file()
    vc.stream(seconds=0.1)
    assert backend.streamed is True
