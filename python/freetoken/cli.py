# Modified by William Martin (2026) for ruskinfer (Apache-2.0).
"""Umbrella CLI for ``ruskinfer`` (torch-free dispatcher for serve, shell, ctl, daemon, launch, checkpoint, bench)."""
from __future__ import annotations

import sys
from collections.abc import Sequence
from typing import TextIO


def _print_help(file: TextIO) -> None:
    from freetoken.version import __version__

    print(
        f"""RuskInfer (ruskinfer) v{__version__} — Low-VRAM MoE inference engine with native GGUF LoRA serving

Usage:
  ruskinfer <command> [args]

Commands:
  serve       Hardware-aware GGUF/HF server with auto-tuned MoE offload & LoRA (alias: ruskin-serve)
  doctor      Check GPU, NVIDIA driver, PyTorch CUDA match, extensions, and kernel cache
  cache       Inspect, fetch, or clear prebuilt CUDA kernel caches
  shell       Chat with a running RuskInfer server in the terminal
  ctl         Query and manage a running server over HTTP
  daemon      Run the supervisor (persistent engine service)
  launch      Configure and launch a coding agent against a server
  checkpoint  Convert an HF safetensors checkpoint to FTW
  bench       Run a benchmark ("bench bw" = CPU vs PCIe bandwidth, "bench serve" = API speed)

Examples:
  ruskinfer serve model.gguf --lora my-lora=runs/sft/adapter.gguf
  ruskinfer bench bw --model model.gguf
  ruskinfer shell --server http://127.0.0.1:8000

Run "ruskinfer <command> --help" for command options, or "ruskinfer --version".""",
        file=file,
    )


def _run_serve(argv: list[str]) -> int:
    from freetoken.ruskin_serve import main as serve_main

    serve_main(argv, prog="ruskinfer serve")
    return 0


def _run_doctor(argv: list[str]) -> int:
    from freetoken.doctor import main as doctor_main

    return doctor_main(argv, prog="ruskinfer doctor")


def _run_cache(argv: list[str]) -> int:
    from freetoken.kernel.cache_fetch import main as cache_main

    return cache_main(argv, prog="ruskinfer cache")


def _run_shell(argv: list[str]) -> int:
    from freetoken.shell import main

    return main(argv, prog="ruskinfer shell")


def _run_launch(argv: list[str]) -> int:
    from freetoken.launch import main

    return main(argv, prog="ruskinfer launch")


def _run_checkpoint(argv: list[str]) -> int:
    from freetoken.checkpoint.__main__ import main

    return main(argv, prog="ruskinfer checkpoint")


def _run_ctl(argv: list[str]) -> int:
    from freetoken.control_cli import main

    return main(argv, prog="ruskinfer ctl")


def _run_daemon(argv: list[str]) -> int:
    from freetoken.daemon import main  # torch-free supervisor

    return main(argv, prog="ruskinfer daemon")


def _print_bench_help(file: TextIO) -> None:
    print(
        """usage: ruskinfer bench <subcommand> [args]

Subcommands:
  bw      Benchmark CPU vs PCIe bandwidth and pick the MoE backend (hybrid/offload)
  serve   Benchmark prefill / decode speed of a running server through its API

Use "ruskinfer bench <subcommand> --help" for subcommand-specific options.""",
        file=file,
    )


def _run_bench(argv: list[str]) -> int:
    if not argv:
        _print_bench_help(sys.stdout)
        return 0
    sub = argv[0]
    if sub in {"-h", "--help"}:
        _print_bench_help(sys.stdout)
        return 0
    if sub == "bw":
        from freetoken.moe.benchbw import main

        return main(argv[1:], prog="ruskinfer bench bw")
    if sub == "serve":
        from freetoken.benchmark.serve import main

        return main(argv[1:], prog="ruskinfer bench serve")
    print(f"Error: unknown bench subcommand: {sub}", file=sys.stderr)
    _print_bench_help(sys.stderr)
    return 2


COMMANDS = {
    "serve": "_run_serve",
    "doctor": "_run_doctor",
    "cache": "_run_cache",
    "shell": "_run_shell",
    "ctl": "_run_ctl",
    "daemon": "_run_daemon",
    "launch": "_run_launch",
    "checkpoint": "_run_checkpoint",
    "bench": "_run_bench",
}


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or args[0] in {"-h", "--help", "help"}:
        if len(args) >= 2 and args[0] == "help" and args[1] in COMMANDS:
            runner = globals()[COMMANDS[args[1]]]
            return runner(["--help"])
        _print_help(sys.stdout)
        return 0
    if args[0] in {"-V", "--version"}:
        from freetoken.version import __version__

        print(f"ruskinfer {__version__}")
        return 0

    command = args[0]
    runner_name = COMMANDS.get(command)
    if runner_name is None:
        print(f"Error: unknown command: {command}", file=sys.stderr)
        print("Run `ruskinfer --help` to see available commands.", file=sys.stderr)
        return 2

    runner = globals()[runner_name]
    return runner(args[1:])


if __name__ == "__main__":
    raise SystemExit(main())
