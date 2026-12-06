from __future__ import annotations

"""Command-line entry point for real-time zero-shot voice conversion."""

import argparse
import logging
import os
import sys
import time
from datetime import datetime
from pathlib import Path

from .config import Config, ConfigError
from .engine import SeedVCEngine, VCError

LOGGER = logging.getLogger("rtvc")


def _enable_utf8_console() -> None:
    if sys.platform == "win32":
        try:
            import ctypes

            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
            ctypes.windll.kernel32.SetConsoleCP(65001)
        except Exception:  # noqa: BLE001
            pass
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001
            pass


def setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    for noisy in ("httpx", "httpcore", "urllib3", "transformers", "modelscope", "seed_vc", "huggingface_hub", "filelock"):
        logging.getLogger(noisy).setLevel(logging.WARNING)


def _apply_overrides(config: Config, args: argparse.Namespace) -> None:
    if args.ref_audio:
        config.vc.ref_audio = Path(args.ref_audio).expanduser()
        if not config.vc.ref_audio.is_absolute():
            config.vc.ref_audio = config.root / config.vc.ref_audio
        config.vc.ref_audio = config.vc.ref_audio.resolve()
    if args.diffusion_steps is not None:
        config.vc.diffusion_steps = args.diffusion_steps
    if args.block_seconds is not None:
        config.vc.block_seconds = args.block_seconds
    if args.no_fp16:
        config.vc.fp16 = False


def cmd_convert(args: argparse.Namespace) -> int:
    config = Config.load(args.config)
    _apply_overrides(config, args)
    source = Path(args.source).expanduser()
    if not source.is_absolute():
        source = Path.cwd() / source
    if not source.is_file():
        raise ConfigError(f"输入音频不存在：{source}")
    if args.output:
        output = Path(args.output).expanduser()
        if not output.is_absolute():
            output = Path.cwd() / output
    else:
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output = config.vc.output_dir / f"vc-{stamp}.wav"

    engine = SeedVCEngine(config.vc)
    engine.load()
    sample_rate, seconds = engine.convert_file(source, output)
    print(f"已写入：{output}")
    print(f"{seconds:.2f}s @ {sample_rate} Hz")
    return 0


def cmd_stream(args: argparse.Namespace) -> int:
    config = Config.load(args.config)
    _apply_overrides(config, args)
    if args.input_device is not None:
        config.vc.input_device = args.input_device
    if args.output_device is not None:
        config.vc.output_device = args.output_device
    engine = SeedVCEngine(config.vc)
    engine.load()
    engine.stream_live(seconds=args.seconds)
    return 0


def cmd_devices(args: argparse.Namespace) -> int:
    import sounddevice as sd

    for index, device in enumerate(sd.query_devices()):
        print(
            f"[{index}] {device['name']!r} "
            f"in={device['max_input_channels']} out={device['max_output_channels']} "
            f"sr={device['default_samplerate']}"
        )
    print(f"默认输入/输出：{sd.default.device}")
    return 0


def cmd_selftest(args: argparse.Namespace) -> int:
    config = Config.load(args.config)
    problems: list[str] = []
    print("配置：")
    print(f"  项目根目录：{config.root}")
    print(f"  参考音频：{config.vc.ref_audio}")
    print(f"  输出设备：{config.vc.output_device!r}")
    print(f"  块大小：{config.vc.block_seconds:.2f}s")
    if config.vc.ref_audio.is_file():
        print("  [OK] 参考音频")
    else:
        print("  [!!] 参考音频不存在")
        problems.append("参考音频不存在")
    try:
        import seed_vc  # noqa: F401
        print("  [OK] seed-vc 包")
    except ImportError as exc:
        print(f"  [!!] seed-vc 导入失败：{exc}")
        problems.append("seed-vc 未安装")
    try:
        import torch
        print(f"  [OK] torch {torch.__version__} CUDA={torch.cuda.is_available()}")
        if not torch.cuda.is_available():
            print("  [!!] CUDA 不可用；实时转换会很慢")
            problems.append("CUDA 不可用")
    except ImportError:
        print("  [!!] torch 未安装")
        problems.append("torch 未安装")
    try:
        import sounddevice as sd
        print(f"  [OK] sounddevice；默认输入/输出={sd.default.device}")
    except Exception as exc:  # noqa: BLE001
        print(f"  [!!] sounddevice/设备：{exc}")
        problems.append("sounddevice/设备不可用")
    if problems:
        print("\n需要处理：")
        for item in problems:
            print(f"  - {item}")
        return 1
    print("\n自检通过。")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="realtime-vc",
        description="实时零样本声音转换：音频输入 -> 目标音色音频输出（Seed-VC）",
    )
    parser.add_argument("--config", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("convert", help="把音频文件转换成目标音色")
    p.add_argument("source", help="输入音频（WAV/FLAC/MP3 等 soundfile 支持的格式）")
    p.add_argument("-o", "--output", help="输出 WAV")
    p.add_argument("--ref-audio", help="参考音色音频（1–30 秒）")
    p.add_argument("--diffusion-steps", type=int, help="扩散步数，默认 10；越低越快")
    p.add_argument("--block-seconds", type=float, help="流式块大小，默认 0.25")
    p.add_argument("--no-fp16", action="store_true")
    p.set_defaults(func=cmd_convert)

    p = sub.add_parser("stream", help="麦克风/loopback -> 目标音色 -> 扬声器/VB-CABLE")
    p.add_argument("--ref-audio", help="参考音色音频（1–30 秒）")
    p.add_argument("--input-device", help="输入设备名的一部分；空=默认麦克风")
    p.add_argument("--output-device", help="输出设备名的一部分；空=默认扬声器")
    p.add_argument("--seconds", type=float, default=0, help="运行 N 秒后退出；0=一直运行")
    p.add_argument("--diffusion-steps", type=int)
    p.add_argument("--block-seconds", type=float)
    p.add_argument("--no-fp16", action="store_true")
    p.set_defaults(func=cmd_stream)

    p = sub.add_parser("devices", help="列出音频设备")
    p.set_defaults(func=cmd_devices)

    p = sub.add_parser("selftest", help="检查依赖、参考音频和设备")
    p.set_defaults(func=cmd_selftest)
    return parser


def main(argv: list[str] | None = None) -> int:
    _enable_utf8_console()
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.verbose)
    try:
        return int(args.func(args) or 0)
    except (ConfigError, VCError) as exc:
        LOGGER.error("%s", exc)
        return 2
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
