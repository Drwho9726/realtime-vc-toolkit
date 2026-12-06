from __future__ import annotations

"""Configuration for the real-time voice converter."""

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_ENV_PATTERN = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(RuntimeError):
    """A configuration problem the user can fix."""


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "1", "yes", "on"}:
            return True
        if text in {"false", "0", "no", "off"}:
            return False
    return bool(value)


def _expand_env(value: Any) -> Any:
    if isinstance(value, str):
        def repl(match: re.Match[str]) -> str:
            name, default = match.group(1), match.group(2)
            if name in os.environ:
                return os.environ[name]
            return default if default is not None else ""

        return _ENV_PATTERN.sub(repl, value)
    if isinstance(value, dict):
        return {key: _expand_env(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand_env(item) for item in value]
    return value


def _resolve(path: str | None, root: Path, fallback: Path) -> Path:
    if not path or not str(path).strip():
        return fallback.resolve()
    value = Path(str(path)).expanduser()
    if not value.is_absolute():
        value = root / value
    return value.resolve()


@dataclass
class VCConfig:
    ref_audio: Path = PROJECT_ROOT / "voices" / "reference.wav"
    diffusion_steps: int = 10
    inference_cfg_rate: float = 0.7
    fp16: bool = True
    block_seconds: float = 0.25
    crossfade_seconds: float = 0.04
    extra_context_seconds: float = 2.5
    extra_dit_seconds: float = 0.5
    extra_right_seconds: float = 0.02
    max_prompt_seconds: float = 3.0
    input_device: str = ""
    output_device: str = "CABLE Input"
    # Seed-VC uses ./checkpoints relative to the process working directory.
    cache_dir: Path = PROJECT_ROOT / "checkpoints"
    output_dir: Path = PROJECT_ROOT / "outputs"


@dataclass
class Config:
    vc: VCConfig
    root: Path = PROJECT_ROOT

    @classmethod
    def load(cls, path: str | Path | None = None) -> "Config":
        root = PROJECT_ROOT
        if path is None:
            for name in ("config.yaml", "config.example.yaml"):
                candidate = root / name
                if candidate.is_file():
                    path = candidate
                    break
        if path is None:
            raw: dict[str, Any] = {}
        else:
            config_path = Path(path).expanduser()
            if not config_path.is_absolute():
                config_path = root / config_path
            if not config_path.is_file():
                raise ConfigError(f"配置文件不存在：{config_path}")
            with config_path.open("r", encoding="utf-8") as handle:
                raw = _expand_env(yaml.safe_load(handle) or {})
            if not isinstance(raw, dict):
                raise ConfigError("配置文件顶层必须是映射（key: value）")

        vc_raw = raw.get("vc") or {}
        audio_raw = raw.get("audio") or {}
        paths_raw = raw.get("paths") or {}
        vc = VCConfig(
            ref_audio=_resolve(
                vc_raw.get("ref_audio"),
                root,
                root / "voices" / "reference.wav",
            ),
            diffusion_steps=max(1, int(vc_raw.get("diffusion_steps", 10))),
            inference_cfg_rate=float(vc_raw.get("inference_cfg_rate", 0.7)),
            fp16=_as_bool(vc_raw.get("fp16", True), True),
            block_seconds=float(vc_raw.get("block_seconds", 0.25)),
            crossfade_seconds=float(vc_raw.get("crossfade_seconds", 0.04)),
            extra_context_seconds=float(vc_raw.get("extra_context_seconds", 2.5)),
            extra_dit_seconds=float(vc_raw.get("extra_dit_seconds", 0.5)),
            extra_right_seconds=float(vc_raw.get("extra_right_seconds", 0.02)),
            max_prompt_seconds=float(vc_raw.get("max_prompt_seconds", 3.0)),
            input_device=str(audio_raw.get("input_device", "")),
            output_device=str(audio_raw.get("output_device", "CABLE Input")),
            cache_dir=_resolve(
                paths_raw.get("cache_dir"),
                root,
                root / "checkpoints",
            ),
            output_dir=_resolve(
                paths_raw.get("output_dir"),
                root,
                root / "outputs",
            ),
        )
        if vc.block_seconds < 0.08 or vc.block_seconds > 1.0:
            raise ConfigError("vc.block_seconds 必须在 0.08~1.0 秒之间")
        if vc.crossfade_seconds < 0 or vc.crossfade_seconds >= vc.block_seconds:
            raise ConfigError("vc.crossfade_seconds 必须小于 block_seconds")
        if vc.extra_dit_seconds <= 0 or vc.extra_context_seconds <= vc.extra_dit_seconds:
            raise ConfigError("extra_context_seconds 必须大于 extra_dit_seconds")
        if vc.max_prompt_seconds <= 0:
            raise ConfigError("vc.max_prompt_seconds 必须大于 0")
        vc.output_dir.mkdir(parents=True, exist_ok=True)
        vc.cache_dir.mkdir(parents=True, exist_ok=True)
        return cls(vc=vc, root=root)
