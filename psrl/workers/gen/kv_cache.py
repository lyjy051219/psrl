"""Build the cache selected for a rollout pool and expose its capabilities to SMG."""

import logging

from omegaconf import DictConfig, OmegaConf

from psrl.utils.kv_cache import (
    KVCacheBackend,
    KVCacheManager,
    LMCacheBackend,
    LMCacheConfig,
    MooncakeBackend,
    MooncakeConfig,
    resolve_backend,
)
from psrl.workers.gen.smg_adapter import resolve_lmcache_event_flags

psrl_logger = logging.getLogger(__file__)


def _lmcache_config(
    psrl_config: DictConfig, rollout_config, replica: int, node_rank: int, nnodes: int
) -> LMCacheConfig:
    raw = OmegaConf.to_container(psrl_config.lmcache, resolve=True)
    replica_id = f"psrl_instance_{replica}"
    raw["replica_id"] = replica_id
    raw["lmcache_instance_id"] = f"{replica_id}_n{node_rank}" if nnodes > 1 else replica_id
    flags = resolve_lmcache_event_flags(psrl_config)
    raw["enable_kv_events"] = flags.kv_events
    raw["coordinator_event_reporting"] = flags.coordinator_reporting
    if raw.get("enable_p2p") or flags.coordinator_reporting:
        raw["coordinator_host"] = raw.get("coordinator_host") or str(psrl_config.get("ps_manager_ip", "127.0.0.1"))

    config = LMCacheConfig(**raw)
    if config.n_servers > 1:
        if rollout_config.data_parallel_size != 1:
            raise ValueError("LMCacheMPConnector requires data_parallel_size=1 when using multiple MP servers.")
        if config.n_servers != nnodes:
            raise ValueError(f"Expected one LMCache MP server per node, got {config.n_servers} for {nnodes} nodes.")
    return config


async def build_kv_cache_manager(
    psrl_config: DictConfig,
    rollout_config,
    *,
    tag: str,
    is_reward_model: bool,
    model: str,
    replica: int,
    node_rank: int,
    nnodes: int,
    gpus_per_node: int,
) -> KVCacheManager:
    """Resolve a single backend before starting any service in this actor."""
    selected = resolve_backend(psrl_config, rollout_config, tag, is_reward_model=is_reward_model)
    psrl_logger.info(f"[KVCache] Resolved backend={selected!r} for pool={tag!r}, replica={replica}.")
    backend: KVCacheBackend | None = None
    if selected == "lmcache":
        config = _lmcache_config(psrl_config, rollout_config, replica, node_rank, nnodes)
        backend = LMCacheBackend(
            config, log_dir=str(psrl_config.logging_path), model=model, replica=replica, node_rank=node_rank
        )
    elif selected == "mooncake":
        if nnodes != 1 or gpus_per_node != 1 or node_rank != 0:
            raise ValueError("Mooncake requires one actor on one GPU.")
        backend = MooncakeBackend(
            MooncakeConfig(**psrl_config.mooncake), log_dir=str(psrl_config.logging_path), model=model, replica=replica
        )
    elif selected != "none":
        raise ValueError(f"Unknown CPU KV cache backend {selected!r}.")

    budget = (psrl_config.get("lmcache") or {}).get("gpu_pin_block_budget", 0)
    manager = KVCacheManager(backend, gpu_pin_block_budget=budget)
    await manager.start()
    return manager


class SMGKVCacheAdapter:
    """Expose GPU pins to every pool and the LMCache transfer API only to LMCache pools."""

    def __init__(self, manager: KVCacheManager) -> None:
        self._manager = manager
        self.pin = manager.pin
        self.unpin = manager.unpin
        self.config = None
        self._lmcache = None
        if isinstance(manager.backend, LMCacheBackend):
            self._lmcache = manager.backend
            self.config = self._lmcache.config
            self.peer_registry = self._lmcache.peer_registry
            self.set_peer_registry = self._lmcache.set_peer_registry
            self.transfer_direct = self._lmcache.transfer_direct

    @property
    def current_version(self) -> int:
        return self._manager.current_version

    @property
    def _last_transfer_error(self) -> str:
        return self._lmcache.last_transfer_error if self._lmcache is not None else "LMCache transfer is disabled."
