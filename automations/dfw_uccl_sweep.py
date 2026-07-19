#!/usr/bin/env python3
#
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Sweep UCCL-EP proxy threads, channels per proxy, and experts per rank."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import signal
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Sequence


REPO_ROOT = Path(__file__).resolve().parents[1]
EP_DIR = REPO_ROOT / "ep"
BENCHMARK_SCRIPT = EP_DIR / "bench" / "test_low_latency.py"

DEFAULT_NUM_RANKS = 4
CUDA_VISIBLE_DEVICES = "0,1,5,6"
DEFAULT_NUM_TOKENS = 128
DEFAULT_HIDDEN = 7168
DEFAULT_NUM_TOPK = 8
DEFAULT_EXPERTS_PER_RANK = 64
DEFAULT_PROXY_THREAD_COUNTS = (1, 2, 4, 8, 16)
DEFAULT_CHANNELS_PER_PROXY = (2, 4, 8, 16)
DEFAULT_TIMEOUT_SECONDS = 180.0
TERMINATION_GRACE_SECONDS = 1.0

SWEEP_ENVIRONMENT_VARIABLES = (
    "CUDA_VISIBLE_DEVICES",
    "UCCL_SOCKET_IFNAME",
    "NCCL_SOCKET_IFNAME",
    "UCCL_IB_HCA",
    "NCCL_IB_HCA",
    "UCCL_IB_GID_INDEX",
    "NCCL_IB_GID_INDEX",
)

DISPATCH_ONLY_BW_RE = re.compile(
    r"\[rank (?P<rank>\d+)\] Dispatch-only bandwidth: "
    r"(?P<bandwidth>\d+(?:\.\d+)?) GB/s, "
    r"avg_t=(?P<avg_t>\d+(?:\.\d+)?) us, "
    r"min_t=(?P<min_t>\d+(?:\.\d+)?) us, "
    r"max_t=(?P<max_t>\d+(?:\.\d+)?) us"
)
CORRECTNESS_RE = re.compile(r"✓ All dispatch correctness tests passed!")
RDMA_NIC_RE = re.compile(
    r"\[RDMA\] Selected NIC (?P<nic>mlx5_\d+) \(index \d+\) "
    r"for affinity rank \d+, CUDA device (?P<device>\d+),"
)


@dataclass
class RankMetrics:
    bandwidth_gbps: float
    avg_latency_us: float
    min_latency_us: float
    max_latency_us: float


@dataclass
class RunResult:
    num_proxy_threads: int
    channels_per_proxy: int
    experts_per_rank: int
    num_ranks: int
    repeat_index: int
    repeat_count: int
    status: str
    exit_code: int | None
    timed_out: bool
    elapsed_seconds: float
    rank_metrics: dict[int, RankMetrics]
    bandwidth_mean: float | None
    bandwidth_min: float | None
    bandwidth_max: float | None
    avg_latency_mean_us: float | None
    selected_nics: dict[int, str]
    correctness_passed: bool
    log_path: str
    error: str | None = None


@dataclass
class PointResult:
    num_proxy_threads: int
    channels_per_proxy: int
    experts_per_rank: int
    requested_repeats: int
    successful_repeats: int
    status: str
    repeat_bandwidths: list[float]
    bandwidth_mean: float | None
    bandwidth_variance: float | None
    bandwidth_stddev: float | None


@dataclass
class SweepConfig:
    num_ranks: int
    num_tokens: int
    hidden: int
    num_topk: int
    dispatch_use_fp8: bool
    socket_ifname: str | None


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return parsed


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")


def create_unique_directory(parent: Path, name: str) -> Path:
    parent.mkdir(parents=True, exist_ok=True)
    candidate = parent / name
    suffix = 1
    while True:
        try:
            candidate.mkdir()
            return candidate
        except FileExistsError:
            candidate = parent / f"{name}_{suffix}"
            suffix += 1


def validate_unique(values: Sequence[int], argument: str) -> None:
    if len(values) != len(set(values)):
        raise ValueError(f"{argument} contains duplicate values")


def expected_ranks(num_ranks: int) -> frozenset[int]:
    return frozenset(range(num_ranks))


def build_parameter_points(
    proxy_thread_counts: Sequence[int],
    channels_per_proxy_counts: Sequence[int],
    experts_per_rank_values: Sequence[int],
) -> list[tuple[int, int, int]]:
    return [
        (proxy_threads, channels, experts)
        for proxy_threads, channels, experts in product(
            proxy_thread_counts,
            channels_per_proxy_counts,
            experts_per_rank_values,
        )
    ]


def build_command(
    config: SweepConfig,
    num_proxy_threads: int,
    channels_per_proxy: int,
    experts_per_rank: int,
) -> list[str]:
    num_experts = experts_per_rank * config.num_ranks
    command = [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={config.num_ranks}",
        str(BENCHMARK_SCRIPT.relative_to(EP_DIR)),
        "--num-tokens",
        str(config.num_tokens),
        "--hidden",
        str(config.hidden),
        "--num-topk",
        str(config.num_topk),
        "--num-experts",
        str(num_experts),
        "--num-proxy-threads",
        str(num_proxy_threads),
        "--channels-per-proxy",
        str(channels_per_proxy),
        "--dispatch-only",
        "--disable-ll-nvlink",
    ]
    if not config.dispatch_use_fp8:
        command.append("--no-dispatch-use-fp8")
    return command


def build_environment(config: SweepConfig) -> dict[str, str]:
    environment = os.environ.copy()
    for name in SWEEP_ENVIRONMENT_VARIABLES:
        environment.pop(name, None)

    environment["CUDA_VISIBLE_DEVICES"] = CUDA_VISIBLE_DEVICES
    if config.socket_ifname is not None:
        environment["UCCL_SOCKET_IFNAME"] = config.socket_ifname
        environment["NCCL_SOCKET_IFNAME"] = config.socket_ifname
    return environment


def verify_uccl_ep() -> str:
    probe_prefix = "UCCL_EP="
    probe_command = [
        "python3",
        "-c",
        (
            "import torch; "
            "from uccl import ep; "
            f"print('{probe_prefix}' + ep.__file__)"
        ),
    ]
    try:
        probe = subprocess.run(
            probe_command,
            cwd=str(EP_DIR),
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as error:
        raise RuntimeError(f"could not import and inspect uccl.ep: {error}") from error

    if probe.returncode != 0:
        details = probe.stderr.strip() or probe.stdout.strip() or "no output"
        raise RuntimeError(
            f"could not import and inspect uccl.ep (exit {probe.returncode}): "
            f"{details}"
        )

    module_paths = [
        line.removeprefix(probe_prefix)
        for line in probe.stdout.splitlines()
        if line.startswith(probe_prefix)
    ]
    if len(module_paths) != 1:
        raise RuntimeError(
            "uccl.ep probe did not return exactly one module path"
        )
    return module_paths[0]


def terminate_process_group(process: subprocess.Popen[bytes]) -> None:
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return

    termination_deadline = time.monotonic() + TERMINATION_GRACE_SECONDS
    try:
        process.wait(timeout=TERMINATION_GRACE_SECONDS)
    except subprocess.TimeoutExpired:
        pass

    remaining_grace = termination_deadline - time.monotonic()
    if remaining_grace > 0:
        time.sleep(remaining_grace)

    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        return
    if process.poll() is None:
        process.wait()


def run_process(
    command: Sequence[str],
    cwd: Path,
    environment: dict[str, str],
    log_path: Path,
    timeout_seconds: float,
) -> tuple[int | None, bool, float]:
    start_time = time.monotonic()
    timed_out = False
    exit_code: int | None = None

    with log_path.open("w", encoding="utf-8") as log_file:
        log_file.write(f"# started_utc={datetime.now(timezone.utc).isoformat()}\n")
        log_file.write(f"# cwd={cwd}\n")
        for name in SWEEP_ENVIRONMENT_VARIABLES:
            log_file.write(f"# env {name}={environment.get(name, '<unset>')}\n")
        log_file.write(f"# command={shlex.join(command)}\n\n")
        log_file.flush()

        try:
            process = subprocess.Popen(
                command,
                cwd=cwd,
                env=environment,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        except OSError as error:
            elapsed_seconds = time.monotonic() - start_time
            log_file.write(f"# launch_error={error}\n")
            log_file.write("# exit_code=None\n")
            log_file.write(f"# elapsed_seconds={elapsed_seconds:.3f}\n")
            return None, False, elapsed_seconds

        try:
            exit_code = process.wait(timeout=timeout_seconds)
        except subprocess.TimeoutExpired:
            timed_out = True
            log_file.write(
                f"\n# TIMEOUT after {timeout_seconds:g} seconds; "
                "terminating process group\n"
            )
            log_file.flush()
            terminate_process_group(process)
            exit_code = process.returncode

        elapsed_seconds = time.monotonic() - start_time
        log_file.write(f"\n# exit_code={exit_code}\n")
        log_file.write(f"# elapsed_seconds={elapsed_seconds:.3f}\n")

    return exit_code, timed_out, elapsed_seconds


def parse_dispatch_only_metrics(log_text: str) -> dict[int, RankMetrics]:
    rank_metrics: dict[int, RankMetrics] = {}
    duplicate_ranks: set[int] = set()

    for match in DISPATCH_ONLY_BW_RE.finditer(log_text):
        rank = int(match.group("rank"))
        if rank in rank_metrics:
            duplicate_ranks.add(rank)
        rank_metrics[rank] = RankMetrics(
            bandwidth_gbps=float(match.group("bandwidth")),
            avg_latency_us=float(match.group("avg_t")),
            min_latency_us=float(match.group("min_t")),
            max_latency_us=float(match.group("max_t")),
        )

    if duplicate_ranks:
        duplicates = ", ".join(str(rank) for rank in sorted(duplicate_ranks))
        raise ValueError(
            f"duplicate dispatch-only bandwidth results for ranks: {duplicates}"
        )
    return rank_metrics


def parse_selected_nics(log_text: str) -> dict[int, str]:
    selected_nics: dict[int, str] = {}
    for match in RDMA_NIC_RE.finditer(log_text):
        device = int(match.group("device"))
        selected_nics.setdefault(device, match.group("nic"))
    return selected_nics


def parse_correctness_passed(log_text: str) -> bool:
    return CORRECTNESS_RE.search(log_text) is not None


def classify_result(
    exit_code: int | None,
    timed_out: bool,
    rank_metrics: dict[int, RankMetrics],
    num_ranks: int,
    correctness_passed: bool,
    selected_nics: dict[int, str],
) -> tuple[str, str | None]:
    if timed_out:
        return "TIMEOUT", "experiment exceeded its wall-clock timeout"
    if exit_code is None:
        return "FAILED", "failed to launch torchrun benchmark"
    if exit_code != 0:
        return "FAILED", f"benchmark exited with code {exit_code}"
    if not correctness_passed:
        return "INCOMPLETE", "dispatch correctness marker not found in log"

    expected = expected_ranks(num_ranks)
    observed_ranks = set(rank_metrics)
    if observed_ranks != expected:
        missing = sorted(expected - observed_ranks)
        unexpected = sorted(observed_ranks - expected)
        details = []
        if missing:
            details.append(f"missing ranks {missing}")
        if unexpected:
            details.append(f"unexpected ranks {unexpected}")
        return "INCOMPLETE", ", ".join(details)

    # UCCL reports logical CUDA ordinals after CUDA_VISIBLE_DEVICES remapping,
    # not the physical IDs in CUDA_VISIBLE_DEVICES.
    local_devices = set(range(num_ranks))
    if local_devices:
        missing_devices = sorted(local_devices - set(selected_nics))
        if missing_devices:
            return (
                "INCOMPLETE",
                f"missing NIC selection logs for CUDA devices {missing_devices}",
            )
        nic_values = {selected_nics[device] for device in local_devices}
        if len(nic_values) != len(local_devices):
            return (
                "INCOMPLETE",
                f"expected {len(local_devices)} distinct NICs, "
                f"observed {len(nic_values)} ({sorted(nic_values)})",
            )
    return "SUCCESS", None


def run_experiment(
    sweep_dir: Path,
    run_index: int,
    config: SweepConfig,
    num_proxy_threads: int,
    channels_per_proxy: int,
    experts_per_rank: int,
    repeat_index: int,
    repeat_count: int,
    timeout_seconds: float,
) -> RunResult:
    run_name = (
        f"{run_index:03d}_{utc_timestamp()}_"
        f"threads-{num_proxy_threads}_channels-{channels_per_proxy}_"
        f"ep-{experts_per_rank}_repeat-{repeat_index}-of-{repeat_count}"
    )
    run_dir = create_unique_directory(sweep_dir, run_name)
    log_path = run_dir / "run.log"
    command = build_command(
        config, num_proxy_threads, channels_per_proxy, experts_per_rank
    )
    environment = build_environment(config)

    exit_code, timed_out, elapsed_seconds = run_process(
        command, EP_DIR, environment, log_path, timeout_seconds
    )

    rank_metrics: dict[int, RankMetrics] = {}
    parse_error = None
    log_text = log_path.read_text(encoding="utf-8", errors="replace")
    try:
        rank_metrics = parse_dispatch_only_metrics(log_text)
    except ValueError as error:
        parse_error = str(error)

    selected_nics = parse_selected_nics(log_text)
    correctness_passed = parse_correctness_passed(log_text)
    status, error = classify_result(
        exit_code,
        timed_out,
        rank_metrics,
        config.num_ranks,
        correctness_passed,
        selected_nics,
    )
    if parse_error is not None:
        if status == "SUCCESS":
            status = "INCOMPLETE"
        error = "; ".join(part for part in (error, parse_error) if part)

    bandwidth_values = [metrics.bandwidth_gbps for metrics in rank_metrics.values()]
    avg_latency_values = [
        metrics.avg_latency_us for metrics in rank_metrics.values()
    ]
    result = RunResult(
        num_proxy_threads=num_proxy_threads,
        channels_per_proxy=channels_per_proxy,
        experts_per_rank=experts_per_rank,
        num_ranks=config.num_ranks,
        repeat_index=repeat_index,
        repeat_count=repeat_count,
        status=status,
        exit_code=exit_code,
        timed_out=timed_out,
        elapsed_seconds=elapsed_seconds,
        rank_metrics=rank_metrics,
        bandwidth_mean=(
            statistics.fmean(bandwidth_values) if bandwidth_values else None
        ),
        bandwidth_min=min(bandwidth_values) if bandwidth_values else None,
        bandwidth_max=max(bandwidth_values) if bandwidth_values else None,
        avg_latency_mean_us=(
            statistics.fmean(avg_latency_values) if avg_latency_values else None
        ),
        selected_nics=selected_nics,
        correctness_passed=correctness_passed,
        log_path=str(log_path),
        error=error,
    )

    metadata = asdict(result)
    metadata["command"] = command
    metadata["cwd"] = str(EP_DIR)
    metadata["environment"] = {
        name: environment.get(name) for name in SWEEP_ENVIRONMENT_VARIABLES
    }
    metadata["benchmark"] = {
        "num_tokens": config.num_tokens,
        "hidden": config.hidden,
        "num_topk": config.num_topk,
        "dispatch_use_fp8": config.dispatch_use_fp8,
    }
    (run_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return result


def aggregate_results(results: Sequence[RunResult]) -> list[PointResult]:
    grouped_results: dict[tuple[int, int, int], list[RunResult]] = {}
    for result in results:
        key = (
            result.num_proxy_threads,
            result.channels_per_proxy,
            result.experts_per_rank,
        )
        grouped_results.setdefault(key, []).append(result)

    points: list[PointResult] = []
    for group in grouped_results.values():
        first = group[0]
        successful = [result for result in group if result.status == "SUCCESS"]
        repeat_bandwidths = [
            result.bandwidth_mean
            for result in successful
            if result.bandwidth_mean is not None
        ]
        successful_repeats = len(repeat_bandwidths)
        point_complete = successful_repeats == first.repeat_count
        points.append(
            PointResult(
                num_proxy_threads=first.num_proxy_threads,
                channels_per_proxy=first.channels_per_proxy,
                experts_per_rank=first.experts_per_rank,
                requested_repeats=first.repeat_count,
                successful_repeats=successful_repeats,
                status="SUCCESS" if point_complete else "INCOMPLETE",
                repeat_bandwidths=repeat_bandwidths,
                bandwidth_mean=(
                    statistics.fmean(repeat_bandwidths)
                    if repeat_bandwidths
                    else None
                ),
                bandwidth_variance=(
                    statistics.pvariance(repeat_bandwidths)
                    if repeat_bandwidths
                    else None
                ),
                bandwidth_stddev=(
                    statistics.pstdev(repeat_bandwidths)
                    if repeat_bandwidths
                    else None
                ),
            )
        )
    return points


def _format_optional_float(value: float | None) -> str:
    return "" if value is None else f"{value:.3f}"


def write_summary(
    results: Sequence[RunResult],
    summary_path: Path,
    num_ranks: int,
) -> None:
    rank_fields = [
        f"rank_{rank}_dispatch_bw_gbps" for rank in range(num_ranks)
    ] + [f"rank_{rank}_avg_latency_us" for rank in range(num_ranks)]
    fieldnames = [
        "num_proxy_threads",
        "channels_per_proxy",
        "experts_per_rank",
        "num_ranks",
        "repeat_index",
        "repeat_count",
        "status",
        "exit_code",
        "timed_out",
        "elapsed_seconds",
        "correctness_passed",
        "dispatch_bw_mean_gbps",
        "dispatch_bw_min_gbps",
        "dispatch_bw_max_gbps",
        "avg_latency_mean_us",
        "selected_nics",
        *rank_fields,
        "log_path",
        "error",
    ]
    with summary_path.open("w", encoding="utf-8", newline="") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=fieldnames)
        writer.writeheader()
        for result in results:
            row = {
                "num_proxy_threads": result.num_proxy_threads,
                "channels_per_proxy": result.channels_per_proxy,
                "experts_per_rank": result.experts_per_rank,
                "num_ranks": result.num_ranks,
                "repeat_index": result.repeat_index,
                "repeat_count": result.repeat_count,
                "status": result.status,
                "exit_code": result.exit_code,
                "timed_out": result.timed_out,
                "elapsed_seconds": f"{result.elapsed_seconds:.3f}",
                "correctness_passed": result.correctness_passed,
                "dispatch_bw_mean_gbps": _format_optional_float(
                    result.bandwidth_mean
                ),
                "dispatch_bw_min_gbps": _format_optional_float(
                    result.bandwidth_min
                ),
                "dispatch_bw_max_gbps": _format_optional_float(
                    result.bandwidth_max
                ),
                "avg_latency_mean_us": _format_optional_float(
                    result.avg_latency_mean_us
                ),
                "selected_nics": ";".join(
                    f"cuda{device}:{nic}"
                    for device, nic in sorted(result.selected_nics.items())
                ),
                "log_path": result.log_path,
                "error": result.error or "",
            }
            for rank in range(num_ranks):
                metrics = result.rank_metrics.get(rank)
                row[f"rank_{rank}_dispatch_bw_gbps"] = _format_optional_float(
                    metrics.bandwidth_gbps if metrics is not None else None
                )
                row[f"rank_{rank}_avg_latency_us"] = _format_optional_float(
                    metrics.avg_latency_us if metrics is not None else None
                )
            writer.writerow(row)


def write_aggregate_summary(
    points: Sequence[PointResult], summary_path: Path
) -> None:
    fieldnames = [
        "num_proxy_threads",
        "channels_per_proxy",
        "experts_per_rank",
        "status",
        "requested_repeats",
        "successful_repeats",
        "dispatch_bw_mean_gbps",
        "dispatch_bw_variance_gbps_squared",
        "dispatch_bw_stddev_gbps",
        "repeat_dispatch_bw_gbps",
    ]
    with summary_path.open("w", encoding="utf-8", newline="") as summary_file:
        writer = csv.DictWriter(summary_file, fieldnames=fieldnames)
        writer.writeheader()
        for point in points:
            writer.writerow(
                {
                    "num_proxy_threads": point.num_proxy_threads,
                    "channels_per_proxy": point.channels_per_proxy,
                    "experts_per_rank": point.experts_per_rank,
                    "status": point.status,
                    "requested_repeats": point.requested_repeats,
                    "successful_repeats": point.successful_repeats,
                    "dispatch_bw_mean_gbps": _format_optional_float(
                        point.bandwidth_mean
                    ),
                    "dispatch_bw_variance_gbps_squared": _format_optional_float(
                        point.bandwidth_variance
                    ),
                    "dispatch_bw_stddev_gbps": _format_optional_float(
                        point.bandwidth_stddev
                    ),
                    "repeat_dispatch_bw_gbps": ";".join(
                        f"{bandwidth:.3f}"
                        for bandwidth in point.repeat_bandwidths
                    ),
                }
            )


def write_plots(
    points: Sequence[PointResult],
    channel_counts: Sequence[int],
    proxy_thread_counts: Sequence[int],
    experts_per_rank_values: Sequence[int],
    plot_path: Path,
) -> list[Path]:
    try:
        import matplotlib
    except ImportError as error:
        raise RuntimeError(
            "matplotlib is required to generate dispatch bandwidth plots; "
            "install it with 'python3 -m pip install matplotlib'"
        ) from error

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    successful_points = {
        (
            point.experts_per_rank,
            point.num_proxy_threads,
            point.channels_per_proxy,
        ): point
        for point in points
        if point.status == "SUCCESS"
    }
    ordered_channels = sorted(channel_counts)
    channel_positions = {
        channels: position for position, channels in enumerate(ordered_channels)
    }

    written_paths: list[Path] = []
    for experts in experts_per_rank_values:
        current_plot_path = plot_path.with_name(
            f"{plot_path.stem}_ep_{experts}{plot_path.suffix}"
        )
        figure, axis = plt.subplots(figsize=(9, 6))
        plotted_series = False
        for proxy_threads in sorted(proxy_thread_counts):
            series = [
                successful_points[(experts, proxy_threads, channels)]
                for channels in ordered_channels
                if (experts, proxy_threads, channels) in successful_points
            ]
            if not series:
                continue

            x_values = [
                channel_positions[point.channels_per_proxy] for point in series
            ]
            y_values = [point.bandwidth_mean for point in series]
            standard_deviations = [point.bandwidth_stddev for point in series]
            axis.errorbar(
                x_values,
                y_values,
                yerr=standard_deviations,
                marker="o",
                capsize=4,
                linewidth=2,
                label=f"{proxy_threads} threads",
            )
            plotted_series = True

        if plotted_series:
            axis.legend(title="Proxy Threads")
        else:
            axis.text(
                0.5,
                0.5,
                "No successful experiments",
                horizontalalignment="center",
                verticalalignment="center",
                transform=axis.transAxes,
            )

        axis.set_title(
            f"UCCL CX7 EP{experts} Dispatch-Only Bandwidth\n"
            "Mean across repeats; error bars show ±1 standard deviation"
        )
        axis.set_xlabel("Channels per Proxy")
        axis.set_ylabel("Dispatch BW (GB/s)")
        axis.set_xticks(range(len(ordered_channels)), labels=ordered_channels)
        axis.grid(True, alpha=0.3)
        figure.tight_layout()
        figure.savefig(current_plot_path, dpi=160)
        plt.close(figure)
        written_paths.append(current_plot_path)

    return written_paths


def parse_args(arguments: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sweep UCCL-EP proxy thread counts, channels per proxy, and "
            "experts per rank on a forced CX-7 dispatch-only benchmark."
        )
    )
    parser.add_argument(
        "--num-proxy-threads",
        nargs="+",
        type=positive_int,
        choices=DEFAULT_PROXY_THREAD_COUNTS,
        default=list(DEFAULT_PROXY_THREAD_COUNTS),
        help=(
            "positive integer proxy thread counts per rank "
            f"(default: {' '.join(map(str, DEFAULT_PROXY_THREAD_COUNTS))})"
        ),
    )
    parser.add_argument(
        "--channels-per-proxy",
        nargs="+",
        type=positive_int,
        choices=DEFAULT_CHANNELS_PER_PROXY,
        default=list(DEFAULT_CHANNELS_PER_PROXY),
        help=(
            "positive integer GPU submission channels per proxy "
            f"(default: {' '.join(map(str, DEFAULT_CHANNELS_PER_PROXY))})"
        ),
    )
    parser.add_argument(
        "--experts-per-rank",
        nargs="+",
        type=positive_int,
        default=[DEFAULT_EXPERTS_PER_RANK],
        help=f"positive integer experts-per-rank values (default: {DEFAULT_EXPERTS_PER_RANK})",
    )
    parser.add_argument(
        "--num-ranks",
        type=positive_int,
        default=DEFAULT_NUM_RANKS,
        help=f"number of local GPU ranks (default: {DEFAULT_NUM_RANKS})",
    )
    parser.add_argument(
        "--num-tokens",
        type=positive_int,
        default=DEFAULT_NUM_TOKENS,
        help=f"tokens per rank (default: {DEFAULT_NUM_TOKENS})",
    )
    parser.add_argument(
        "--hidden",
        type=positive_int,
        default=DEFAULT_HIDDEN,
        help=f"hidden dimension size (default: {DEFAULT_HIDDEN})",
    )
    parser.add_argument(
        "--num-topk",
        type=positive_int,
        default=DEFAULT_NUM_TOPK,
        help=f"top-k experts per token (default: {DEFAULT_NUM_TOPK})",
    )
    parser.add_argument(
        "--dispatch-use-fp8",
        type=bool,
        default=True,
        action=argparse.BooleanOptionalAction,
        help="whether dispatch path uses FP8 casting (default: true)",
    )
    parser.add_argument(
        "--socket-ifname",
        default=os.environ.get("UCCL_SOCKET_IFNAME"),
        help=(
            "bootstrap interface for UCCL/NCCL; defaults to the caller's "
            "UCCL_SOCKET_IFNAME when set"
        ),
    )
    parser.add_argument(
        "--timeout",
        type=positive_float,
        default=DEFAULT_TIMEOUT_SECONDS,
        help=(
            "wall-clock timeout in seconds for each experiment "
            f"(default: {DEFAULT_TIMEOUT_SECONDS:g})"
        ),
    )
    parser.add_argument(
        "--repeats",
        type=positive_int,
        default=1,
        help="number of repeated runs for each parameter combination (default: 1)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "automations" / "results",
        help="parent directory for timestamped sweep results",
    )
    parsed = parser.parse_args(arguments)

    try:
        validate_unique(parsed.num_proxy_threads, "--num-proxy-threads")
        validate_unique(parsed.channels_per_proxy, "--channels-per-proxy")
        validate_unique(parsed.experts_per_rank, "--experts-per-rank")
    except ValueError as error:
        parser.error(str(error))
    return parsed


def build_sweep_config(args: argparse.Namespace) -> SweepConfig:
    return SweepConfig(
        num_ranks=args.num_ranks,
        num_tokens=args.num_tokens,
        hidden=args.hidden,
        num_topk=args.num_topk,
        dispatch_use_fp8=args.dispatch_use_fp8,
        socket_ifname=args.socket_ifname,
    )


def main(arguments: Sequence[str] | None = None) -> int:
    args = parse_args(arguments)
    config = build_sweep_config(args)
    parameter_points = build_parameter_points(
        args.num_proxy_threads,
        args.channels_per_proxy,
        args.experts_per_rank,
    )

    if not BENCHMARK_SCRIPT.is_file():
        print(
            f"error: required file does not exist: {BENCHMARK_SCRIPT}",
            file=sys.stderr,
        )
        return 2

    try:
        uccl_ep_path = verify_uccl_ep()
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    print(f"Verified uccl.ep: {uccl_ep_path}", flush=True)

    sweep_dir = create_unique_directory(
        args.output_dir, f"{utc_timestamp()}_uccl_cx7_proxy_sweep"
    )
    runs = [
        (proxy_threads, channels, experts, repeat_index)
        for proxy_threads, channels, experts in parameter_points
        for repeat_index in range(1, args.repeats + 1)
    ]
    print(f"Sweep output: {sweep_dir}", flush=True)
    print(
        f"Running {len(parameter_points)} CX7 proxy combinations, "
        f"{args.repeats} repeats each ({len(runs)} total runs), with "
        f"{args.timeout:g}s timeout per run",
        flush=True,
    )

    results: list[RunResult] = []
    for run_index, (
        proxy_threads,
        channels,
        experts,
        repeat_index,
    ) in enumerate(runs, start=1):
        print(
            f"[{run_index}/{len(runs)}] "
            f"threads={proxy_threads}, channels={channels}, "
            f"experts_per_rank={experts}, "
            f"repeat={repeat_index}/{args.repeats}",
            flush=True,
        )
        result = run_experiment(
            sweep_dir,
            run_index,
            config,
            proxy_threads,
            channels,
            experts,
            repeat_index,
            args.repeats,
            args.timeout,
        )
        results.append(result)
        result_detail = (
            f", mean={result.bandwidth_mean:.2f} GB/s"
            if result.bandwidth_mean is not None
            else ""
        )
        print(
            f"  {result.status} in {result.elapsed_seconds:.2f}s{result_detail}",
            flush=True,
        )

    points = aggregate_results(results)
    summary_path = sweep_dir / "summary.csv"
    aggregate_summary_path = sweep_dir / "aggregate_summary.csv"
    plot_path = sweep_dir / "dispatch_bw.png"
    write_summary(results, summary_path, config.num_ranks)
    write_aggregate_summary(points, aggregate_summary_path)
    try:
        plot_paths = write_plots(
            points,
            args.channels_per_proxy,
            args.num_proxy_threads,
            args.experts_per_rank,
            plot_path,
        )
    except RuntimeError as error:
        print(f"error: {error}", file=sys.stderr)
        print(f"Per-run summary: {summary_path}", flush=True)
        print(f"Aggregate summary: {aggregate_summary_path}", flush=True)
        return 2

    print(f"Per-run summary: {summary_path}", flush=True)
    print(f"Aggregate summary: {aggregate_summary_path}", flush=True)
    for written_plot_path in plot_paths:
        print(f"Plot: {written_plot_path}", flush=True)
    failed_results = [result for result in results if result.status != "SUCCESS"]
    if failed_results:
        print(
            f"{len(failed_results)} of {len(results)} experiments did not succeed",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
