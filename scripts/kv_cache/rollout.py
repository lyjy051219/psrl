"""
Run one benchmark arm inside a fresh, single-GPU Ray actor.
"""

import asyncio
import hashlib
import json
import logging
import math
import os
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from scripts.kv_cache.aggregate import counter_deltas
from scripts.kv_cache.telemetry import MemorySampler, install_observer, observe_prefill, worker_snapshot

psrl_logger = logging.getLogger(__file__)


@dataclass
class Request:
    request_id: str
    tokens: list[int]
    prefix: int = 0
    trace_id: str | None = None
    wait: float = 0.0


def pressure_count(args) -> int:
    return math.ceil(args.gpu_blocks * args.block_size / args.prefix_tokens) + 1


def trace(args) -> dict[str, list[Request]]:
    """
    Precompute all turns so no backend can change later prompts through its generated output.
    """
    rng = random.Random(args.seed)

    def tokens(n):
        return [rng.randrange(256, 4096) for _ in range(n)]

    prefix = tokens(args.prefix_tokens)
    r1 = prefix + [100]
    r2 = prefix + [101]
    count = pressure_count(args)
    pressure = [tokens(args.prefix_tokens + 1) for _ in range(count)]
    phases = {
        "warmup": [Request("warmup", tokens(args.chunk_size + 1))],
        "cold": [Request("cold", r1)],
        "gpu_hit": [Request("gpu_hit", r1, len(prefix))],
        "pressure": [Request(f"pressure-{i}", ids) for i, ids in enumerate(pressure)],
        "restore": [Request("restore", r2, len(prefix))],
        "reset": [Request("reset", r1)],
        "reset_pressure": [Request(f"reset-pressure-{i}", ids) for i, ids in enumerate(pressure)],
        "reset_restore": [Request("reset-restore", r2, len(prefix))],
    }
    if args.mode == "compare":
        size = math.ceil(count / args.concurrency) * args.concurrency
        sessions = [tokens(args.prefix_tokens + 1) for _ in range(size)]
        replay = []
        for turn in range(args.turns):
            for idx, ids in enumerate(sessions):
                common = len(ids) if turn else 0
                if turn:
                    ids = sessions[idx] = ids + tokens(args.chunk_size)
                replay.append(Request(f"t{turn}-s{idx}", ids, common, f"s{idx}", args.tool_wait_s if turn else 0.0))
        phases["replay"] = replay
    return phases


def create_server(args, cfg, settings):
    from psrl.workers.config.rollout import AgentLoopConfig, RolloutConfig
    from psrl.workers.gen.vllm_async_server import GenInterface, PSRL_vLLMHttpServer
    from verl.workers.config import HFModelConfig
    from verl.workers.rollout.replica import RolloutMode

    class FixedCheckpointServer(PSRL_vLLMHttpServer):
        def _is_reward_model(self):
            # A standalone rollout has no parameter server.
            return False

    model = HFModelConfig(path=str(args.model))
    if len(model.tokenizer) < 4096:
        raise ValueError("Use a tokenizer with at least 4096 tokens for the fixed trace.")
    settings["agent"] = AgentLoopConfig(**settings["agent"])
    server = FixedCheckpointServer(
        psrl_config=cfg,
        config=RolloutConfig(**settings),
        model_config=model,
        rollout_mode=RolloutMode.STANDALONE,
        workers=[],
        replica_rank=0,
        node_rank=0,
        gpus_per_node=1,
        nnodes=1,
        cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"],
        gen_interface=GenInterface("rollout", 0),
    )
    # Training normally starts with dummy weights and pulls the first snapshot from PS.
    server.config.load_format = "auto"
    return server


async def check_engine(server, args, backend: str) -> dict:
    manager = server.kv_cache_manager
    expected = {"apc": None, "lmcache": "LMCacheMPConnector", "mooncake": "MooncakeStoreConnector"}[backend]
    if manager.backend != ("none" if backend == "apc" else backend):
        raise RuntimeError(f"Resolved rollout backend {manager.backend!r} differs from {backend!r}.")
    engine = server.engine.vllm_config
    transfer = engine.kv_transfer_config
    if not engine.cache_config.enable_prefix_caching or getattr(transfer, "kv_connector", None) != expected:
        raise RuntimeError("Engine prefix caching or KV connector selection is incorrect.")
    if transfer:
        configured = manager.get_engine_kwargs()["kv_transfer_config"]
        if transfer.kv_role != "kv_both" or any(getattr(transfer, key) != value for key, value in configured.items()):
            raise RuntimeError("Effective KVTransferConfig differs from the selected PSRL backend.")
    (geometry,) = await asyncio.wait_for(
        server.collective_rpc(install_observer, args=(expected,), timeout=args.timeout_s), args.timeout_s
    )
    if geometry["gpu_blocks"] != args.gpu_blocks or geometry["block_size"] != args.block_size:
        raise RuntimeError(f"GPU KV geometry does not match the requested budget. Found {geometry!r}.")
    capacity = private = 0
    if backend == "mooncake":
        path = Path(os.environ["MOONCAKE_CONFIG_PATH"])
        if geometry["store_config_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
            raise RuntimeError("Worker and actor read different Mooncake configurations.")
        capacity = geometry["store_config"]["global_segment_size"]
        private = geometry["store_config"]["local_buffer_size"]
    if backend == "lmcache":
        capacity = int(manager.config.offload_size_gb * manager.config.n_servers * 2**30)
    if backend != "apc" and capacity != args.cpu_gib * 2**30:
        raise RuntimeError("Effective CPU KV capacity differs from the requested budget.")
    if transfer:
        required_tokens = (pressure_count(args) + 1) * args.prefix_tokens + args.chunk_size
        budget_tokens = capacity * args.gpu_blocks * args.block_size // geometry["gpu_cache_bytes"]
        if budget_tokens < required_tokens:
            raise ValueError("Raise --cpu-gib or lower --gpu-blocks to retain the target during pressure.")
        geometry["connector_role"] = transfer.kv_role
        geometry["connector_options"] = transfer.kv_connector_extra_config
    return dict(geometry, cpu_kv_bytes=capacity, private_buffer_bytes=private)


async def snapshot(server, timeout: float) -> dict:
    deadline = time.monotonic() + timeout
    while remaining := max(0, deadline - time.monotonic()):
        (metrics,) = await asyncio.wait_for(server.collective_rpc(worker_snapshot, timeout=remaining), remaining)
        if metrics is not None:
            return metrics
        await asyncio.sleep(0.01)
    raise TimeoutError("Worker transfers did not complete before the measurement deadline.")


async def invalidate(server) -> None:
    """
    Exercise the production synchronization fence while keeping the same checkpoint.
    """
    await server.pause_for_sync()
    await server.clear_kv_cache()
    manager = server.kv_cache_manager
    if manager.backend == "lmcache":
        await manager.clear()
    await server.resume_after_sync()


class Trial:
    def __init__(self):
        self.stopping = False
        self.stopped = asyncio.Event()

    async def stop(self):
        self.stopping = True
        await self.stopped.wait()

    async def _generate(self, request: Request) -> dict:
        from smg_grpc_proto import vllm_engine_pb2 as proto

        import grpc

        prompt = proto.TokenizedInput(input_ids=request.tokens)
        rpc = proto.GenerateRequest(
            request_id=request.request_id,
            tokenized=prompt,
            stream=True,
            sampling_params=self.params,
        )
        row = {
            "request_id": request.request_id,
            "trace_id": request.trace_id or request.request_id,
            "prefix_tokens": request.prefix,
            "prompt_tokens": len(request.tokens),
            "prompt_sha256": hashlib.sha256(json.dumps(request.tokens).encode()).hexdigest(),
            "tool_wait_s": request.wait,
            "ttft_s": None,
            "status": "ok",
        }
        started = time.perf_counter()
        ids = []
        finished = False
        try:
            async for response in self.stub.Generate(rpc, timeout=self.args.timeout_s):
                if response.HasField("chunk") and response.chunk.token_ids:
                    if not ids:
                        row["ttft_s"] = time.perf_counter() - started
                    ids.extend(response.chunk.token_ids)
                if response.HasField("complete"):
                    finished = response.complete.finish_reason in ("length", "stop")
        except grpc.aio.AioRpcError as exc:
            row.update(
                status="timeout" if exc.code() == grpc.StatusCode.DEADLINE_EXCEEDED else "failed", error=str(exc)
            )
        end = time.perf_counter()
        row.update(started_s=started, ended_s=end, latency_s=end - started, output_ids=ids, output_tokens=len(ids))
        stats = self.prefills.pop(request.request_id, [])
        if len(stats) == 1 and stats[0]["prompt_tokens"] == len(request.tokens):
            row.update(stats[0])
        elif row["status"] == "ok":
            row.update(status="unverified", error="Missing or ambiguous native PrefillStats.")
        if row["status"] == "ok" and (not finished or len(ids) != self.args.output_tokens):
            row.update(status="failed", error="Generation terminated before the requested token count.")
        return row

    async def _phase(self, name: str, requests: list[Request]) -> list[dict]:
        args = self.args
        before = await snapshot(self.server, args.timeout_s)
        self.lookups.clear()
        rows = []
        for start in range(0, len(requests), args.concurrency):
            if self.stopping:
                raise InterruptedError("Benchmark stopped.")
            batch = requests[start : start + args.concurrency]
            if batch[0].wait:
                await asyncio.sleep(batch[0].wait)
            rows.extend(await asyncio.gather(*(self._generate(item) for item in batch)))
        after = await snapshot(self.server, args.timeout_s)
        for row in rows:
            row.update(
                self.metadata,
                phase=name,
                batch_id=name,
                peak_rss_bytes=self.memory.peak_rss,
                peak_pss_bytes=self.memory.peak_pss,
            )
        delta = counter_deltas(before, after)
        rows[-1].update(delta)
        rows[-1].update(self.lookups)
        missing_write = (
            self.metadata["backend"] != "apc" and name in ("cold", "reset") and not delta.get("store_bytes")
        )
        if missing_write or delta["counter_reset"] or delta.get("transfer_failures"):
            for row in rows:
                if row["status"] == "ok":
                    row.update(status="unverified", error="Missing, interrupted or failed external KV transfer.")
        return rows

    async def run(self, args, cfg, settings: dict, backend: str, repeat: int) -> list[dict]:
        from smg_grpc_proto import vllm_engine_pb2 as proto
        from smg_grpc_proto import vllm_engine_pb2_grpc

        import grpc

        directory = Path(cfg.logging_path)
        self.args = args
        self.params = proto.SamplingParams(
            temperature=0,
            top_p=1,
            repetition_penalty=1,
            n=1,
            ignore_eos=True,
            max_tokens=args.output_tokens,
            seed=args.seed,
        )
        self.memory = MemorySampler()
        self.memory.start()
        started = time.perf_counter()
        self.server = None
        try:
            self.server = create_server(args, cfg, settings)
            await self.server.launch_server()
            await self.server.is_init_model()
            await self.server._wait_for_grpc_servicer_ready()
            geometry = await check_engine(self.server, args, backend)
            self.metadata = dict(
                geometry,
                source="psrl_grpc",
                backend=backend,
                repeat=repeat,
                run_id=directory.parent.name,
                startup_s=time.perf_counter() - started,
            )
            self.lookups = Counter()
            self.prefills = observe_prefill(self.server.engine, self.lookups)
            rows = []
            async with grpc.aio.insecure_channel(self.server._grpc_health_probe_target()) as channel:
                self.stub = vllm_engine_pb2_grpc.VllmEngineStub(channel)
                for name, requests in trace(args).items():
                    try:
                        if name == "reset":
                            await invalidate(self.server)
                        result = await self._phase(name, requests)
                    except Exception as exc:
                        psrl_logger.exception(f"Failed to complete {name!r} for {backend!r}.")
                        rows.append(
                            dict(
                                self.metadata,
                                phase=name,
                                request_id="error",
                                status="timeout" if isinstance(exc, TimeoutError) else "failed",
                                error=repr(exc),
                            )
                        )
                        break
                    rows.extend(result)
                    if any(row["status"] != "ok" for row in result):
                        break
            return rows
        finally:
            self.memory.finished.set()
            try:
                if self.server is not None:
                    await self.server.shutdown()
            finally:
                self.memory.join()
                self.stopped.set()
