from __future__ import annotations

from realtime_vc_toolkit.config import VCConfig
from realtime_vc_toolkit.engine import SeedVCEngine


def test_device_block_matches_model_block_after_resample():
    engine = SeedVCEngine(VCConfig())
    engine.sr = 22050
    engine._block_frame = 5292  # 0.24 s, 50 Hz aligned
    assert engine._device_block_frames(44100) == 10584
    assert engine._device_block_frames(48000) == 11520
