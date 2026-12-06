"""Realtime VC Toolkit: reusable audio-to-audio voice conversion.

Public API::

    from realtime_vc_toolkit import RealtimeVC, VCConfig

"""

from .config import Config, ConfigError, VCConfig
from .engine import SeedVCEngine, VCError
from .service import RealtimeVC, VCBackend, convert_file, stream_microphone

__version__ = "0.1.0"

__all__ = [
    "Config",
    "ConfigError",
    "RealtimeVC",
    "SeedVCEngine",
    "VCBackend",
    "VCConfig",
    "VCError",
    "convert_file",
    "stream_microphone",
]
