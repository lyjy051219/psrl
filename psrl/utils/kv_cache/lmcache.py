"""
Own LMCache's node-local MP server and its coordinator and peer operations.
"""

import asyncio
import logging
import os
import time

import aiohttp

from psrl.utils.kv_cache.backend import KVCacheBackend
from psrl.utils.kv_cache.config import LMCacheConfig
from psrl.utils.kv_cache.runtime import LMCacheMPRuntime

psrl_logger = logging.getLogger(__file__)

_MANAGEMENT_TIMEOUT_S = 30.0
_PEER_REGISTRY_TTL_S = 5.0
_PREFETCH_POLL_INTERVAL_S = 0.2
_PREFETCH_TIMEOUT_S = 60.0


class LMCacheBackend(KVCacheBackend):
    """
    Manage the MP connector and the node-local L1 cache for one rollout replica.
    """

    name = "lmcache"

    def __init__(self, config: LMCacheConfig, *, log_dir: str, model: str, replica: int, node_rank: int) -> None:
        if not config.enable:
            raise ValueError("LMCacheBackend requires an enabled LMCache configuration.")
        self.config = config
        self._log_path = os.path.join(log_dir, f"lmcache_server_{replica}_n{node_rank}.log")
        self._runtime: LMCacheMPRuntime | None = None
        self._http: aiohttp.ClientSession | None = None
        self.model_name = model
        self.kv_world_size: int | None = None

        # SMG can seed endpoints directly. The coordinator also groups nodes into replicas.
        self.peer_registry: dict[str, list[str]] = {}
        self._replica_nodes: dict[str, list[str]] = {}
        self._replica_of_node: dict[str, str] = {}
        self._peer_registry_refreshed_at = 0.0
        self.last_transfer_error = ""

    async def start(self) -> None:
        """
        Allocate node-local ports and wait for the MP server to accept requests.
        """
        import ray

        from psrl.utils.common.http_utils import get_host_info
        from psrl.utils.nixl.port_scanner import get_port_scanner

        if self._runtime is not None:
            return
        config = self.config
        _, node_ip = get_host_info()
        port_scanner = get_port_scanner(node_ip)
        num_ports = 3 if config.enable_p2p else 2
        ports = ray.get([port_scanner.find_free_port.remote() for _ in range(num_ports)])
        config.server_host = "127.0.0.1"
        config.server_port, config.http_port = ports[:2]
        if config.enable_p2p or config.coordinator_event_reporting:
            config.http_host = "0.0.0.0"
            config.http_advertise_host = node_ip
        if config.enable_p2p:
            config.p2p_advertise_host = node_ip
            config.p2p_transfer_port = ports[2]

        runtime = LMCacheMPRuntime(config)
        await runtime.start(self._log_path)
        self._runtime = runtime

    def get_engine_kwargs(self) -> dict:
        return self.config.to_engine_kwargs()

    def configure_engine(self, vllm_config) -> None:
        """
        Use the connector's rank fan-out when resolving token sequences to per-rank cache keys.
        """
        from lmcache.integration.vllm.lmcache_mp_connector import build_parallel_strategy_from_vllm_config

        strategy = build_parallel_strategy_from_vllm_config(vllm_config, self.config.n_servers)
        if strategy.kv_world_size < 1:
            raise ValueError(f"Expected a positive LMCache KV world size, got {strategy.kv_world_size!r}.")
        self.kv_world_size = strategy.kv_world_size

    async def invalidate(self, engine, *, reset_connector: bool, weight_update: bool) -> None:
        """
        Release obsolete pin groups on every weight update, including when version tags isolate cached KV.
        """
        await engine.reset_prefix_cache(reset_connector=reset_connector)
        if weight_update:
            if self.config.clear_on_weight_update:
                await self.clear()
            await self.release_pin_groups()

    async def close(self) -> None:
        """
        Close the management client and stop the owned MP process after engine shutdown.
        """
        try:
            if self._http is not None:
                await self._http.close()
        finally:
            self._http = None
            if self._runtime is not None:
                self._runtime.stop()
                self._runtime = None

    @property
    def coordinator_url(self) -> str:
        return f"http://{self.config.coordinator_host}:{self.config.coordinator_port}"

    async def _request_url(self, method: str, url: str, payload: dict | None = None) -> dict:
        if self._http is None or self._http.closed:
            self._http = aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=_MANAGEMENT_TIMEOUT_S))
        async with self._http.request(method, url, json=payload) as resp:
            resp.raise_for_status()
            if resp.content_length == 0:
                return {}
            return await resp.json(content_type=None)

    async def _request(self, method: str, path: str) -> dict:
        if self._runtime is None:
            raise RuntimeError("Start the LMCache MP server before calling its management API.")
        return await self._request_url(method, f"{self._runtime.base_url}{path}")

    async def clear(self) -> None:
        await self._request("POST", "/cache/clear")
        psrl_logger.info("[LMCache] Cleared MP server cache for this node.")

    async def release_pin_groups(self) -> dict:
        result = await self._request("DELETE", "/cache/l1/pins/groups")
        psrl_logger.info(f"[LMCache] Released {result.get('released', 0)} pin group(s) after a weight pull.")
        return result

    async def pin_group_stats(self) -> dict:
        return await self._request("GET", "/cache/l1/pins/stats")

    def set_peer_registry(self, registry: dict[str, list[str]]) -> None:
        """
        Seed peer endpoints discovered by SMG before the next coordinator refresh.
        """
        self.peer_registry.update(registry)

    async def refresh_peer_registry(self, max_age_s: float = _PEER_REGISTRY_TTL_S) -> None:
        """
        Refresh MP endpoints and replica membership from the coordinator.
        """
        if not self.config.coordinator_host:
            return
        now = time.monotonic()
        if self.peer_registry and now - self._peer_registry_refreshed_at < max_age_s:
            return
        try:
            resp = await self._request_url("GET", f"{self.coordinator_url}/instances")
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            psrl_logger.warning(f"[LMCache] Failed to refresh the peer registry with error {e!r}.")
            return

        instances = resp.get("instances", []) if isinstance(resp, dict) else resp
        replica_nodes: dict[str, list[str]] = {}
        replica_of_node: dict[str, str] = {}
        for instance in sorted(instances or [], key=lambda item: str(item.get("instance_id", ""))):
            instance_id = instance.get("instance_id")
            ip = instance.get("ip")
            http_port = instance.get("http_port")
            if not (instance_id and ip and http_port):
                continue
            self.peer_registry[instance_id] = [f"http://{ip}:{http_port}"]
            replica_id = (instance.get("metadata") or {}).get("replica_id")
            if replica_id:
                replica_nodes.setdefault(replica_id, []).append(instance_id)
                replica_of_node[instance_id] = replica_id

        self._replica_nodes = replica_nodes
        self._replica_of_node = replica_of_node
        self._peer_registry_refreshed_at = now

    def _node_ids(self, instance_id: str) -> list[str]:
        """
        Resolve a node or replica name to every node holding a shard of the replica's KV.
        """
        replica_id = self._replica_of_node.get(instance_id, instance_id)
        return self._replica_nodes.get(replica_id, [instance_id])

    async def transfer_direct(
        self,
        tokens: list[int],
        src: tuple[str, str],
        dst: tuple[str, str],
        copy: bool = False,
        dst_model_version: int = -1,
    ) -> bool:
        """
        Warm every destination node's L1 from peers and optionally delete the source prefix.

        Args:
            tokens (list[int]): Full token sequence for the trajectory.
            src (tuple[str, str]): Source instance ID and tier from SMG.
            dst (tuple[str, str]): Destination instance ID and tier from SMG.
            copy (bool): Retain the source prefix after successful prefetch.
            dst_model_version (int): Destination version tag, or -1 to omit it.

        Returns:
            bool: True when every destination node has the complete prefix.
        """
        self.last_transfer_error = ""
        if not self.config.enable_p2p:
            self.last_transfer_error = "LMCache P2P is disabled."
            psrl_logger.warning(f"[LMCache] {self.last_transfer_error}")
            return False
        assert tokens, "Expected at least one token for an LMCache transfer."
        if not self.model_name or self.kv_world_size is None:
            raise RuntimeError("Configure the LMCache parallel geometry before transfers.")

        await self.refresh_peer_registry()
        dst_urls = [url for node in self._node_ids(dst[0]) for url in self.peer_registry.get(node, [])]
        if not dst_urls:
            self.last_transfer_error = f"No MP endpoint known for destination {dst[0]!r}."
            psrl_logger.warning(f"[LMCache] {self.last_transfer_error} The destination will re-prefill.")
            return False

        body = {
            "model_name": self.model_name,
            "world_size": self.kv_world_size,
            "token_ids": tokens,
            "cache_salt": "",
            "source_tier": "l2",
            "target_tier": "l1",
            "request_configs": (
                {"lmcache.tag.model_version": str(dst_model_version)} if dst_model_version >= 0 else None
            ),
        }

        results = await asyncio.gather(*(self._prefetch(url, body) for url in dst_urls))
        failures = [error for error in results if error]
        if failures:
            self.last_transfer_error = (
                f"Destination prefetch failed on {len(failures)}/{len(dst_urls)} nodes ({failures[0]})."
            )
            psrl_logger.warning(f"[LMCache] {self.last_transfer_error} The destination will re-prefill.")
            return False
        if not copy:
            await self._delete_at_source(src[0], body)
        return True

    async def _prefetch(self, base_url: str, body: dict) -> str:
        """
        Return the failure reason for one destination node, or an empty string on success.
        """
        url = f"{base_url}/cache/prefetches"
        try:
            submitted = await self._request_url("POST", url, body)
            request_id = submitted.get("request_id")
            chunks = int(submitted.get("chunks", 0))
            if not request_id or chunks <= 0:
                return f"{base_url} accepted no chunks"

            loop = asyncio.get_running_loop()
            deadline = loop.time() + _PREFETCH_TIMEOUT_S
            while loop.time() < deadline:
                status = await self._request_url("GET", f"{url}/{request_id}")
                state = status.get("status")
                if state == "completed":
                    found = int(status.get("found_keys", 0))
                    return "" if found >= chunks else f"{base_url} acquired {found}/{chunks} chunks"
                if state not in ("pending", "submitted"):
                    return f"{base_url} returned status {state!r}"
                await asyncio.sleep(_PREFETCH_POLL_INTERVAL_S)
            return f"{base_url} timed out after {_PREFETCH_TIMEOUT_S:.0f}s"
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            return f"{base_url} failed with error {e!r}"

    async def _delete_at_source(self, src_instance_id: str, body: dict) -> None:
        """
        Ask the coordinator to delete each source shard, respecting pins and locks.
        """
        if not src_instance_id or not self.config.coordinator_host:
            return
        for node_id in self._node_ids(src_instance_id):
            request = {
                "instance_id": node_id,
                "model_name": body["model_name"],
                "world_size": body["world_size"],
                "token_ids": body["token_ids"],
                "cache_salt": body["cache_salt"],
                "request_configs": body["request_configs"],
                "tier": "l1",
                "force": False,
            }
            try:
                result = await self._request_url("POST", f"{self.coordinator_url}/cache/delete", request)
            except (aiohttp.ClientError, asyncio.TimeoutError) as e:
                psrl_logger.warning(f"[LMCache] Source delete on {node_id!r} failed with error {e!r}.")
                continue
            skipped = int(result.get("skipped", 0))
            if skipped:
                psrl_logger.info(f"[LMCache] Source {node_id!r} retained {skipped} locked or pinned keys.")
