"""
Observe completed transfers and prefills inside an isolated benchmark replica.
"""

import hashlib
import json
import os
import threading
import time
from collections import Counter
from pathlib import Path

import psutil


def observe_prefill(engine, lookups: Counter) -> dict:
    """
    Read each native prefill record before the output processor retires its request.
    """
    records = {}
    processor = engine.output_processor
    update = processor._update_stats_from_output
    scheduler_stats = processor.update_scheduler_stats

    def record(state, output, *args):
        stats = output.prefill_stats
        if stats is not None:
            records.setdefault(state.external_req_id, []).append(
                {
                    "prompt_tokens": stats.num_prompt_tokens,
                    "computed_tokens": stats.num_computed_tokens,
                    "gpu_hit_tokens": stats.num_local_cached_tokens,
                    "external_hit_tokens": stats.num_external_cached_tokens,
                }
            )
        return update(state, output, *args)

    def record_lookup(stats):
        lookup = stats.connector_prefix_cache_stats if stats is not None else None
        if lookup is not None:
            lookups["lookup_query_tokens"] += lookup.queries + lookup.preempted_queries
            lookups["lookup_hit_tokens"] += lookup.hits + lookup.preempted_hits
        return scheduler_stats(stats)

    processor._update_stats_from_output = record
    processor.update_scheduler_stats = record_lookup
    return records


def add_mooncake(counters: Counter, data: dict) -> None:
    operations = {"save_put": "store", "load_get": "load", "lookup_exists": "lookup"}
    for operation, records in data.items():
        for record in records:
            if record["status"] != "ok" or record["num_failed_keys"]:
                counters["transfer_failures"] += 1
                counters["transfer_failed_keys"] += record["num_failed_keys"]
            elif operation in operations:
                name = operations[operation]
                counters[f"{name}_operations"] += 1
                counters[f"{name}_s"] += record["duration_seconds"]
                if name != "lookup":
                    counters[f"{name}_bytes"] += record["num_bytes"]


def mooncake_observer(worker):
    """
    Mirror vLLM's native connector statistics, including transfers after the last decode.
    """
    counters = Counter(store_bytes=0, load_bytes=0, transfer_failures=0, transfer_failed_keys=0)
    for name in ("store", "load", "lookup"):
        counters.update({f"{name}_s": 0.0, f"{name}_operations": 0})
    collect = worker.get_kv_connector_stats

    def record():
        stats = collect()
        if stats is not None:
            add_mooncake(counters, stats.data)
        return stats

    worker.get_kv_connector_stats = record

    def snapshot():
        if any(t.request_queue.unfinished_tasks for t in (worker.kv_send_thread, *worker.kv_recv_threads)):
            return None
        # The worker runs this RPC between steps. Pending records still belong to the next native poll.
        current = counters.copy()
        with worker._kv_connector_stats_lock:
            add_mooncake(current, worker.kv_connector_stats.data)
        return dict(current)

    return snapshot


def lmcache_observer(adapter):
    """
    Measure the MP engine-driven copy path using acknowledged commits and completed scatter futures.
    """
    ctx = adapter.transfer_ctx
    transport = ctx.engine_driven_context
    counters = Counter(
        store_bytes=0,
        load_bytes=0,
        store_operations=0,
        load_operations=0,
        store_s=0.0,
        load_s=0.0,
        transfer_failures=0,
    )
    starts = {}
    pending = []
    sizes = {}
    commit = transport.commit_store
    prepare = transport.prepare_retrieve
    submit_store = ctx.submit_store
    submit_retrieve = ctx.submit_retrieve
    lock = threading.Lock()

    def store(request_id, key, *args, **kwargs):
        with lock:
            starts[id(key)] = time.perf_counter()
        future = submit_store(request_id, key, *args, **kwargs)
        pending.append((key, future))
        return future

    def committed(key, instance_id, chunks):
        size = sum(t.nbytes for t in chunks)
        ok = commit(key, instance_id, chunks)
        if ok:
            with lock:
                counters["store_bytes"] += size
                counters["store_s"] += time.perf_counter() - starts[id(key)]
                counters["store_operations"] += 1
        return ok

    def prepared(key, instance_id):
        chunks = prepare(key, instance_id)
        sizes[id(key)] = sum(t.nbytes for t in chunks or [])
        return chunks

    def retrieve(request_id, key, *args, **kwargs):
        started = time.perf_counter()
        future = submit_retrieve(request_id, key, *args, **kwargs)
        size = sizes.pop(id(key))
        # The pinned MP release completes the scatter synchronously, even with async stores.
        if future.result(timeout=0) and size:
            counters["load_bytes"] += size
            counters["load_s"] += time.perf_counter() - started
            counters["load_operations"] += 1
        else:
            counters["transfer_failures"] += 1
        return future

    transport.commit_store = committed
    transport.prepare_retrieve = prepared
    ctx.submit_store = store
    ctx.submit_retrieve = retrieve

    def snapshot():
        if ctx is not adapter.transfer_ctx or not adapter.is_healthy:
            raise RuntimeError("Lost the instrumented LMCache MP connection.")
        if any(not future.query() for _, future in pending):
            return None
        for key, future in pending:
            starts.pop(id(key))
            if not future.result():
                counters["transfer_failures"] += 1
        pending.clear()
        return dict(counters)

    return snapshot


def install_observer(worker, expected: str | None) -> dict:
    """
    Check the effective connector, cache geometry and environment in the actual GPU worker.
    """
    from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group

    connector = get_kv_transfer_group() if has_kv_transfer_group() else None
    name = type(connector).__name__ if connector else None
    if name != expected:
        raise RuntimeError(f"Worker expected {expected!r} but found {name!r}.")
    cache = worker.model_runner.kv_cache_config
    if len(cache.kv_cache_groups) != 1:
        raise ValueError("Use a single KV cache group for a comparable block budget.")
    result = {
        "connector": name,
        "gpu_blocks": cache.num_blocks,
        "block_size": cache.kv_cache_groups[0].kv_cache_spec.block_size,
        "gpu_cache_bytes": sum(t.size for t in cache.kv_cache_tensors),
    }
    if name == "MooncakeStoreConnector":
        path = Path(os.environ["MOONCAKE_CONFIG_PATH"])
        result["store_config_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        result["store_config"] = json.loads(path.read_text())
        worker.psrl_snapshot = mooncake_observer(connector.connector_worker)
    elif name == "LMCacheMPConnector":
        worker.psrl_snapshot = lmcache_observer(connector.worker_adapter)
    else:
        worker.psrl_snapshot = dict
    return result


def worker_snapshot(worker):
    return worker.psrl_snapshot()


class MemorySampler(threading.Thread):
    """
    Track actor and descendant process memory outside the gRPC event loop.
    """

    def __init__(self):
        super().__init__(daemon=True)
        self.finished = threading.Event()
        self.peak_rss = 0
        self.peak_pss = None

    def run(self):
        actor = psutil.Process()
        while not self.finished.is_set():
            rss = 0
            pss = 0
            complete = True
            for process in [actor, *actor.children(recursive=True)]:
                try:
                    rss += process.memory_info().rss
                    pss += process.memory_full_info().pss
                except (psutil.Error, AttributeError):
                    complete = False
            self.peak_rss = max(self.peak_rss, rss)
            if complete:
                self.peak_pss = max(self.peak_pss or 0, pss)
            self.finished.wait(0.25)
