"""
Replay deterministic multi-turn requests through one PSRL gRPC rollout replica.
"""

import argparse
import json
import logging
import math
import os
import shlex
import signal
import sys
import uuid
from pathlib import Path

from omegaconf import OmegaConf
from psrl.utils.kv_cache.config import LMCacheConfig, MooncakeConfig, resolve_backend
from scripts.kv_cache.aggregate import validate_smoke, write_summary

psrl_logger = logging.getLogger(__file__)
ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "psrl/trainer/config/psrl"
BACKENDS = ("apc", "lmcache", "mooncake")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["smoke", "compare"])
    parser.add_argument("--backend", choices=["lmcache", "mooncake", "all"], help="Smoke always includes APC.")
    parser.add_argument("--model", type=Path, help="Local Hugging Face checkpoint directory.")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--tp", type=int, choices=[1], default=1)
    parser.add_argument("--gpu-blocks", type=int, default=512)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--cpu-gib", type=int, default=8, help="Total DRAM KV capacity per backend.")
    parser.add_argument("--buffer-gib", type=int, default=1, help="Extra private Mooncake buffer.")
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument("--chunk-size", type=int, default=256)
    parser.add_argument("--prefix-tokens", type=int, default=1024)
    parser.add_argument("--output-tokens", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--turns", type=int, default=3)
    parser.add_argument("--tool-wait-s", type=float, default=0.05)
    parser.add_argument("--repeats", type=int, help="Defaults to one smoke or three comparison runs.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--master-port", type=int, default=0)
    parser.add_argument("--timeout-s", type=float, default=120, help="Deadline per request and transfer drain.")
    parser.add_argument("--output-dir", type=Path, default=Path("results/kv_cache"))
    parser.add_argument("--dry-run", action="store_true", help="Inspect resolved plans without starting any process.")
    args = parser.parse_args(argv)
    if args.mode == "compare" and args.backend not in (None, "all"):
        parser.error("Comparison requires all three backends.")
    if args.repeats is None:
        args.repeats = 3 if args.mode == "compare" else 1
    if not args.dry_run:
        if args.model is None or not args.model.is_dir():
            parser.error("Set --model to a local checkpoint directory.")
        args.model = args.model.resolve()
    if (
        min(
            args.gpu_blocks,
            args.block_size,
            args.cpu_gib,
            args.buffer_gib,
            args.context_length,
            args.chunk_size,
            args.prefix_tokens,
            args.output_tokens,
            args.concurrency,
            args.repeats,
        )
        < 1
        or args.gpu < 0
        or not 0 <= args.seed < 2**31
    ):
        parser.error("Provide positive sizes, a nonnegative GPU index and a nonnegative int32 seed.")
    if args.turns < 2 or not math.isfinite(args.tool_wait_s) or args.tool_wait_s < 0:
        parser.error("Use at least two turns and a finite nonnegative tool wait.")
    if not math.isfinite(args.timeout_s) or args.timeout_s <= 0:
        parser.error("Use a positive finite timeout.")
    if (
        args.chunk_size % args.block_size
        or args.prefix_tokens % args.chunk_size
        or args.prefix_tokens < 2 * args.block_size
    ):
        parser.error("Use a whole number of LMCache chunks spanning multiple GPU blocks.")
    if args.output_tokens >= args.block_size:
        parser.error("Keep decode shorter than one GPU block to align the reusable prompt range.")
    if args.context_length > (args.gpu_blocks - 1) * args.block_size:
        parser.error("Allow enough GPU blocks for one full context plus the reserved null block.")
    if args.prefix_tokens + (args.turns - 1) * args.chunk_size + 1 + args.output_tokens > args.context_length:
        parser.error("Increase the context length or shorten the trace.")
    return args


def rollout_settings(args: argparse.Namespace) -> dict:
    return {
        "tensor_model_parallel_size": args.tp,
        "max_model_len": args.context_length,
        "max_num_seqs": args.concurrency,
        "max_num_batched_tokens": args.context_length,
        "enable_prefix_caching": True,
        "disable_log_stats": False,
        "enforce_eager": True,
        "seed": args.seed,
        "response_length": args.output_tokens,
        "agent": {"default_agent_loop": "multi_turn_agent"},
        "engine_kwargs": {"vllm": {"block_size": args.block_size, "num_gpu_blocks_override": args.gpu_blocks}},
    }


def backend_settings(args: argparse.Namespace, backend: str, directory: Path):
    """
    Load both PSRL configuration groups and align one server with one contributing rank.
    """
    cfg = OmegaConf.create(
        {
            "logging_path": str(directory),
            "lmcache": OmegaConf.load(CONFIG / "lmcache.yaml"),
            "mooncake": OmegaConf.load(CONFIG / "mooncake.yaml"),
            "rollout_coordination": {
                "redundant_rollout": {"enable": False},
                "routing_strategy": OmegaConf.load(CONFIG / "rollout_coordination/routing_strategy.yaml"),
            },
            "deployment": {"n_rollout_instances": 1},
            "staleness_buffer_entries": args.concurrency,
            "rollout_n": 1,
            "profile": {"prefill_composition": {"enable": True}, "fix_weight": True},
            "status_collection": {"enable": False},
            "rollout_gateway": {"enable_kv_event_replay": False},
        }
    )
    cfg.lmcache.update(
        {
            "enable": backend == "lmcache",
            "offload_size_gb": args.cpu_gib,
            "l1_init_size_gb": args.cpu_gib,
            "l1_use_lazy": False,
            "chunk_size": args.chunk_size,
            "clear_on_weight_update": True,
            "multi_version_kv": False,
            "coordinator_host": "",
            "coordinator_health_timeout_s": math.ceil(args.timeout_s),
        }
    )
    cfg.mooncake.update(
        {
            "enable": backend == "mooncake",
            "master_server_address": f"127.0.0.1:{args.master_port}",
            "global_segment_size": args.cpu_gib * 2**30,
            "local_buffer_size": args.buffer_gib * 2**30,
            "cache_prefix": directory.name,
            "drain_timeout_s": args.timeout_s,
        }
    )
    expected = "none" if backend == "apc" else backend
    if resolve_backend(cfg, rollout_settings(args)) != expected:
        raise ValueError(f"Rollout pool did not select {backend!r}.")
    return cfg


def plan(args: argparse.Namespace, backend: str) -> dict:
    cfg = backend_settings(args, backend, Path("benchmark"))
    settings = rollout_settings(args)
    engine = settings.pop("engine_kwargs")["vllm"]
    private = capacity = 0
    services = ["PSRL_vLLMHttpServer", "PSRLVllmEngineServicer"]
    cache = {}
    if backend == "lmcache":
        lm = LMCacheConfig(**cfg.lmcache)
        # Only the dry plan needs a placeholder. The Ray actor allocates both live ports.
        lm.server_port = 1
        engine.update(lm.to_engine_kwargs())
        engine["kv_transfer_config"]["kv_connector_extra_config"]["lmcache.mp.port"] = "allocated at launch"
        services.append("LMCache MP")
        capacity = int(lm.offload_size_gb * lm.n_servers * 2**30)
        cache = dict(cfg.lmcache)
    elif backend == "mooncake":
        mc = MooncakeConfig(**cfg.mooncake)
        engine.update(mc.to_engine_kwargs())
        capacity, private = mc.memory_budget(args.tp)
        services.append("mooncake_master")
        cache = dict(cfg.mooncake)
    return {
        "backend": backend,
        "pool": "rollout",
        "services": services,
        "cache": cache,
        "rollout": settings,
        "engine_kwargs": engine,
        "cpu_kv_bytes": capacity,
        "private_buffer_bytes": private,
    }


def run(args: argparse.Namespace, order: list[list[str]], directory: Path) -> None:
    import ray
    from psrl.utils.common.http_utils import get_host_info
    from psrl.utils.nixl.port_scanner import create_port_scanners
    from scripts.kv_cache.preflight import check_environment
    from scripts.kv_cache.rollout import Trial

    versions = {name: check_environment(name) for name in order[0]}
    (directory / "versions.json").write_text(json.dumps(versions, indent=2))
    ray.init(address="local", include_dashboard=False, num_gpus=1)
    rows = []
    samples = []
    scanners = {}
    try:
        if "lmcache" in order[0]:
            scanners = create_port_scanners({get_host_info()[1]: ray.get_runtime_context().get_node_id()})
        for repeat, sequence in enumerate(order):
            for backend in sequence:
                job = ray.remote(num_gpus=1, max_restarts=0)(Trial).remote()
                try:
                    log_dir = directory / f"{backend}-{repeat}"
                    log_dir.mkdir()
                    config = backend_settings(args, backend, log_dir)
                    result = ray.get(job.run.remote(args, config, rollout_settings(args), backend, repeat))
                    if not result:
                        raise RuntimeError(f"No samples from {backend!r}.")
                    samples.extend(result)
                except KeyboardInterrupt:
                    ray.get(job.stop.remote(), timeout=args.timeout_s + 60)
                    raise
                except Exception as exc:
                    samples.append(
                        {
                            "source": "psrl_grpc",
                            "run_id": directory.name,
                            "repeat": repeat,
                            "backend": backend,
                            "phase": "error",
                            "request_id": "error",
                            "status": "failed",
                            "error": repr(exc),
                        }
                    )
                    raise
                finally:
                    ray.kill(job, no_restart=True)
                if any(row["status"] != "ok" for row in result):
                    break
            errors = validate_smoke(samples)
            if errors:
                (directory / "errors.json").write_text(json.dumps(errors, indent=2))
                raise RuntimeError(f"Invalid comparison for repeat {repeat}. {' '.join(errors)}")
            rows.extend(samples)
            samples.clear()
    finally:
        for scanner in scanners.values():
            ray.kill(scanner, no_restart=True)
        ray.shutdown()
        for sample in samples:
            if sample["status"] == "ok":
                sample["status"] = "unverified"
        rows.extend(samples)
        if rows:
            with (directory / "requests.jsonl").open("w") as log:
                for row in rows:
                    log.write(json.dumps(row) + "\n")
            write_summary(rows, directory)


def main() -> None:
    args = parse_args(sys.argv[1:])
    group = BACKENDS if args.mode == "compare" or args.backend == "all" else ("apc", args.backend or "mooncake")
    order = [list(group[i:] + group[:i]) for i in (index % len(group) for index in range(args.repeats))]
    manifest = {
        "command": shlex.join(
            ["python", "-m", "scripts.kv_cache.benchmark", *(v for v in sys.argv[1:] if v != "--dry-run")]
        ),
        "options": vars(args),
        "order": order,
        "arms": [plan(args, name) for name in group],
    }
    if args.dry_run:
        if args.model is None:
            manifest["command"] += ' --model "$MODEL"'
        json.dump(manifest, sys.stdout, default=str, indent=2)
        sys.stdout.write("\n")
        return
    directory = args.output_dir.resolve() / uuid.uuid4().hex
    directory.mkdir(parents=True)
    psrl_logger.info(f"Writing rollout evidence under {str(directory)!r}.")
    (directory / "plan.json").write_text(json.dumps(manifest, indent=2, default=str))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [str(ROOT), os.getenv("PYTHONPATH")]))
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    run(args, order, directory)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
