from __future__ import annotations

import yaml

from realtime_vc_toolkit.config import Config


def test_defaults(tmp_path):
    file = tmp_path / "empty.yaml"
    file.write_text("", encoding="utf-8")
    config = Config.load(file)
    assert config.vc.diffusion_steps == 10
    assert config.vc.block_seconds == 0.25
    assert config.vc.fp16 is True


def test_reads_fields(tmp_path):
    file = tmp_path / "config.yaml"
    file.write_text(
        yaml.safe_dump(
            {
                "vc": {
                    "diffusion_steps": 6,
                    "block_seconds": 0.2,
                    "fp16": "false",
                    "ref_audio": "voices/me.wav",
                },
                "audio": {"output_device": "CABLE Input"},
                "paths": {
                    "cache_dir": str(tmp_path / "cache"),
                    "output_dir": str(tmp_path / "out"),
                },
            }
        ),
        encoding="utf-8",
    )
    config = Config.load(file)
    assert config.vc.diffusion_steps == 6
    assert config.vc.block_seconds == 0.2
    assert config.vc.fp16 is False
    assert config.vc.ref_audio.name == "me.wav"
    assert config.vc.output_dir == (tmp_path / "out").resolve()
