from __future__ import annotations

"""Public, embeddable realtime voice-conversion API.

Typical integration:

    from realtime_vc_toolkit import RealtimeVC, VCConfig

    vc = RealtimeVC(VCConfig(ref_audio=..., output_device="CABLE Input"))
    vc.convert_file("input.wav", "output.wav")
    vc.stream(seconds=10)
"""

from pathlib import Path
from typing import Protocol

import numpy as np

from .config import VCConfig
from .engine import SeedVCEngine, VCError


class VCBackend(Protocol):
    sample_rate: int

    def load(self) -> None: ...

    def process_block(self, block: np.ndarray) -> np.ndarray: ...

    def convert_file(self, source: Path, output: Path) -> tuple[int, float]: ...

    def stream_live(self, seconds: float = 0.0) -> None: ...


class RealtimeVC:
    """Facade around a voice-conversion backend."""

    def __init__(
        self,
        config: VCConfig | None = None,
        backend: VCBackend | None = None,
    ) -> None:
        self.config = config or VCConfig()
        self.backend = backend or SeedVCEngine(self.config)

    @property
    def sample_rate(self) -> int:
        return int(getattr(self.backend, "sr", 0) or getattr(self.backend, "sample_rate", 0))

    def load(self) -> None:
        self.backend.load()

    def process_block(self, block: np.ndarray) -> np.ndarray:
        return self.backend.process_block(block)

    def convert_file(self, source: str | Path, output: str | Path) -> tuple[int, float]:
        return self.backend.convert_file(Path(source), Path(output))

    def stream(self, seconds: float = 0.0) -> None:
        self.backend.stream_live(seconds=seconds)


def convert_file(
    source: str | Path,
    output: str | Path,
    *,
    config: VCConfig | None = None,
) -> tuple[int, float]:
    """One-shot file conversion convenience function."""
    vc = RealtimeVC(config=config)
    vc.load()
    return vc.convert_file(source, output)


def stream_microphone(
    *,
    config: VCConfig | None = None,
    seconds: float = 0.0,
) -> None:
    """Capture, convert, and play until interrupted or ``seconds`` elapsed."""
    vc = RealtimeVC(config=config)
    vc.load()
    vc.stream(seconds=seconds)
