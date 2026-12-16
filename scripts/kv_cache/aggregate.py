"""
Check PSRL cache restoration evidence and summarize request logs by run and phase.
"""

import argparse
import csv
import json
import math
import shlex
import statistics
import sys
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any, TypeAlias

Row: TypeAlias = dict[str, Any]
Counters: TypeAlias = dict[str, float | None]
GROUP = ("source", "run_id", "repeat", "backend", "phase")
TOKEN_SOURCES = ("gpu_hit_tokens", "external_hit_tokens", "computed_tokens")
GPU_LAYOUT = ("gpu_blocks", "block_size", "gpu_cache_bytes")
SMOKE_PHASES = ("cold", "gpu_hit", "restore", "reset", "reset_restore")


def counter_deltas(before: Counters, after: Counters) -> Row:
    """
    Subtract cumulative metrics across one batch, marking interrupted measurements.
    """
    result: Row = {"counter_reset": False}
    for key in before.keys() | after.keys():
        start, end = before.get(key), after.get(key)
        if start is None or end is None or not math.isfinite(start) or not math.isfinite(end):
            result[key] = None
        elif end < start:
            result[key] = None
            result["counter_reset"] = True
        else:
            result[key] = end - start
    return result


def _unique(rows: Iterable[Row]) -> list[Row]:
    seen = {}
    for row in rows:
        key = tuple(row[field] for field in (*GROUP, "request_id"))
        if seen.setdefault(key, row) != row:
            raise ValueError(f"Conflicting records for request {key!r}.")
    return list(seen.values())


def _valid_prefill(row: Row) -> bool:
    fields = ("prompt_tokens", "prefix_tokens", *TOKEN_SOURCES)
    return (
        all(type(row.get(k)) is int and row[k] >= 0 for k in fields)
        and 0 < row["prompt_tokens"] == sum(row[k] for k in TOKEN_SOURCES)
        and row["prefix_tokens"] <= row["prompt_tokens"]
    )


def _completed(row: Row) -> bool:
    return (
        row["status"] == "ok"
        and _valid_prefill(row)
        and not row.get("counter_reset")
        and row.get("transfer_failures") in (None, 0)
    )


def validate_smoke(rows: Iterable[Row]) -> list[str]:
    """
    Return evidence failures for one repeat, including its matched APC control.
    """
    errors = []
    samples = {}
    traces = defaultdict(dict)
    runs = defaultdict(set)
    layouts = set()
    capacities = set()
    repeats = set()
    for row in _unique(rows):
        backend, phase = row["backend"], row["phase"]
        runs[backend].add(row["run_id"])
        repeats.add(row["repeat"])
        layouts.add(tuple(row.get(field) for field in GPU_LAYOUT))
        if backend != "apc":
            capacities.add(row.get("cpu_kv_bytes"))
        traces[backend][phase, row["request_id"]] = (
            row.get("prompt_sha256"),
            row.get("prompt_tokens"),
            row.get("prefix_tokens"),
            row.get("batch_id"),
            row.get("trace_id"),
        )
        if not row.get("prompt_sha256"):
            errors.append(f"Missing prompt digest for {backend!r} request {row['request_id']!r}.")
        if row["source"] != "psrl_grpc" or not _completed(row):
            errors.append(f"Invalid PSRL sample for {backend!r} request {row['request_id']!r}.")
        if phase in SMOKE_PHASES:
            if (backend, phase) in samples:
                errors.append(f"Ambiguous {phase!r} evidence for {backend!r}.")
            samples[backend, phase] = row

    if len(repeats) != 1 or "apc" not in runs or not runs.keys() <= {"apc", "lmcache", "mooncake"}:
        errors.append("Provide one repeat of PSRL measurements including an APC control.")
    if len(layouts) != 1 or any(type(n) is not int or n <= 0 for n in next(iter(layouts))):
        errors.append("Missing or inconsistent GPU KV block counts, block sizes or memory budgets.")
    if len(capacities) != 1 or any(type(n) is not int or n <= 0 for n in capacities):
        errors.append("Provide an external backend with matching positive CPU KV capacity across stores.")

    for backend in sorted(runs):
        if len(runs[backend]) != 1 or traces[backend] != traces.get("apc"):
            errors.append(f"Expected one run with the APC request trace for {backend!r}.")
        for phase in SMOKE_PHASES:
            row = samples.get((backend, phase))
            if row is None or not _valid_prefill(row):
                errors.append(f"Missing or inconsistent token counts for {backend!r} in {phase!r}.")
                continue
            reference = "restore" if phase in ("restore", "reset_restore") else "cold"
            if row.get("prompt_sha256") != samples.get((backend, reference), {}).get("prompt_sha256"):
                errors.append(f"Unexpected input for {backend!r} in {phase!r}.")
            gpu, external = row["gpu_hit_tokens"], row["external_hit_tokens"]
            if backend == "apc" and external:
                errors.append(f"Unexpected external APC hit in {phase!r}.")
            if backend != "apc" and row.get("transfer_failures") != 0:
                errors.append(f"Missing evidence of zero transfer failures for {backend!r} in {phase!r}.")
            if phase in ("cold", "reset"):
                if gpu or external:
                    errors.append(f"Expected a cold prefix for {backend!r} in {phase!r}.")
                if backend != "apc" and not (row.get("store_bytes") or 0) > 0:
                    errors.append(f"No completed store for {backend!r} in {phase!r}.")
            elif phase == "gpu_hit":
                if not gpu or not row["prefix_tokens"]:
                    errors.append(f"Missing GPU hit for {backend!r}.")
            else:
                if gpu or not row["prefix_tokens"]:
                    errors.append(f"Expected a reusable prefix with no GPU hits for {backend!r} in {phase!r}.")
                if backend != "apc" and (not external or not (row.get("load_bytes") or 0) > 0):
                    errors.append(f"No completed external restore for {backend!r} in {phase!r}.")
                control = samples.get(("apc", phase), {})
                if (
                    not row.get("output_ids")
                    or len(row["output_ids"]) != row.get("output_tokens")
                    or row["output_ids"] != control.get("output_ids")
                ):
                    errors.append(f"Unmatched APC control or greedy output for {backend!r} in {phase!r}.")
    return errors


def _total(values: Iterable[float | None]) -> float | None:
    data = list(values)
    return sum(data) if data and None not in data else None


def _ratio(value: float | None, divisor: float | None) -> float | None:
    return value / divisor if value is not None and divisor is not None and divisor > 0 else None


def _transfer_metrics(rows: list[Row]) -> Row:
    # Concurrent requests share one pair of snapshots per batch.
    batches = defaultdict(list)
    for row in rows:
        batches[row.get("batch_id", row["request_id"])].append(row)

    def total(field: str) -> float | None:
        values = []
        for batch in batches.values():
            if any(r.get("counter_reset") for r in batch):
                return None
            observed = [r[field] for r in batch if r.get(field) is not None]
            if len(observed) != 1:
                return None
            values.append(observed[0])
        return sum(values)

    result = {
        field: total(field)
        for field in ("transfer_failures", "transfer_failed_keys", "lookup_query_tokens", "lookup_hit_tokens")
    }
    for op in ("store", "load", "lookup"):
        seconds = result[f"{op}_s"] = total(f"{op}_s")
        count = result[f"{op}_operations"] = total(f"{op}_operations")
        result[f"{op}_mean_s"] = _ratio(seconds, count)
        if op != "lookup":
            size = result[f"{op}_bytes"] = total(f"{op}_bytes")
            result[f"{op}_bytes_per_s"] = _ratio(size, seconds)
    return result


def _summarize(rows: list[Row]) -> Row:
    completed = [r for r in rows if _completed(r)]
    summary = {key: rows[0][key] for key in GROUP}
    summary.update(
        requests=len(rows),
        completed=len(completed),
        failed=len(rows) - len(completed),
        timeouts=sum(r["status"] == "timeout" for r in rows),
        unverified=sum(r["status"] == "unverified" for r in rows),
        counter_resets=sum(bool(r.get("counter_reset")) for r in rows),
    )
    for field in ("prompt_tokens", "prefix_tokens", *TOKEN_SOURCES, "output_tokens"):
        summary[field] = _total(r.get(field) for r in completed)
    summary["reprefill_tokens"] = _total(
        max(0, r["prefix_tokens"] - r["gpu_hit_tokens"] - r["external_hit_tokens"]) for r in completed
    )
    for field in (
        *GPU_LAYOUT,
        "cpu_kv_bytes",
        "private_buffer_bytes",
        "startup_s",
        "peak_rss_bytes",
        "peak_pss_bytes",
    ):
        summary[field] = max((r[field] for r in rows if r.get(field) is not None), default=None)

    for name in ("ttft", "latency"):
        field = f"{name}_s"
        values = [r[field] for r in completed if r.get(field) is not None]
        cuts = statistics.quantiles(values, n=100, method="inclusive") if len(values) > 1 else []
        summary[f"{name}_samples"] = len(values)
        for p in (50, 95, 99):
            summary[f"{name}_p{p}_s"] = cuts[p - 1] if cuts else next(iter(values), None)

    duration = None
    if all(r.get("started_s") is not None and r.get("ended_s") is not None for r in rows):
        duration = max(r["ended_s"] for r in rows) - min(r["started_s"] for r in rows)
    traces = {r["trace_id"] for r in completed if r.get("trace_id") is not None}
    traces.difference_update(r.get("trace_id") for r in rows if not _completed(r))
    summary.update(
        rollout_s=duration,
        tool_wait_s=_total(r.get("tool_wait_s") for r in rows),
        requests_per_s=_ratio(len(completed), duration),
        traces_per_s=_ratio(len(traces), duration) if all(r.get("trace_id") is not None for r in rows) else None,
        output_tokens_per_s=_ratio(summary["output_tokens"], duration),
        **_transfer_metrics(rows),
    )
    return summary


def aggregate(rows: Iterable[Row]) -> list[Row]:
    """
    Keep repetitions, distinct sources and cold starts separate from steady state.
    """
    groups = defaultdict(list)
    for row in _unique(rows):
        groups[tuple(row[k] for k in GROUP)].append(row)
    return [_summarize(group) for group in groups.values()]


def _display(value: str | float | None) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, float):
        return f"{value:.5g}"
    return str(value).replace("|", "\\|")


def write_summary(rows: Iterable[Row], output_dir: Path) -> None:
    """
    Write the detailed CSV and a compact comparison in Markdown.
    """
    records = aggregate(rows)
    if not records:
        raise ValueError("No request samples were recorded.")
    output_dir.mkdir(exist_ok=True, parents=True)
    with (output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(records[0]))
        writer.writeheader()
        for row in records:
            writer.writerow({key: value if value is not None else "N/A" for key, value in row.items()})

    columns = {
        "Source": ("source",),
        "Run": ("run_id",),
        "Repeat": ("repeat",),
        "Backend": ("backend",),
        "Phase": ("phase",),
        "Failed / total": ("failed", "requests"),
        "GPU / external / computed tokens": TOKEN_SOURCES,
        "Re-prefill": ("reprefill_tokens",),
        "TTFT p50 / p95 / p99 (s)": ("ttft_p50_s", "ttft_p95_s", "ttft_p99_s"),
        "Latency p95 (s)": ("latency_p95_s",),
        "Requests/s": ("requests_per_s",),
        "Output tokens/s": ("output_tokens_per_s",),
        "Transfer failures": ("transfer_failures",),
    }
    with (output_dir / "summary.md").open("w", encoding="utf-8") as file:
        file.write("# KV cache comparison\n\n")
        file.write("| " + " | ".join(columns) + " |\n")
        file.write("|" + "---|" * len(columns) + "\n")
        for row in records:
            cells = [" / ".join(_display(row[field]) for field in group) for group in columns.values()]
            file.write("| " + " | ".join(cells) + " |\n")
        file.write(
            "\nN/A indicates missing telemetry, interrupted counters, or an undefined rate. "
            "TTFT uses observed first tokens only. Failed samples include timeouts, unverified requests, "
            "counter resets, transfer failures and inconsistent prefill counts. "
            "See `summary.csv` for operation times, bandwidth, memory peaks and sample counts.\n"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="*", type=Path, help="Request JSONL files from the benchmark.")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("."), help="Destination for summary.csv and summary.md."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Show input and output paths without reading or writing."
    )
    args = parser.parse_args()
    if args.dry_run:
        logs = [str(path) for path in args.logs] or ["requests.jsonl"]
        command = ["python", "-m", "scripts.kv_cache.aggregate", *logs, "--output-dir", str(args.output_dir)]
        outputs = [str(args.output_dir / name) for name in ("summary.csv", "summary.md")]
        json.dump({"command": shlex.join(command), "outputs": outputs}, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return
    if not args.logs:
        parser.error("Provide at least one request JSONL file.")
    rows = []
    for path in args.logs:
        with path.open(encoding="utf-8") as file:
            rows.extend(json.loads(line) for line in file if line.strip())
    write_summary(rows, args.output_dir)


if __name__ == "__main__":
    main()
