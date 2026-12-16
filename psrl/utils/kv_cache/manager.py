"""Shared engine state and GPU prefix-cache operations for one rollout replica."""

import logging
from collections import deque

from psrl.utils.kv_cache.backend import KVCacheBackend

psrl_logger = logging.getLogger(__file__)

_BACKEND_TARGET_WARNED = False


def _check_pin_targets(targets: list[str], action: str) -> None:
    """The SMG wire format accepts both targets. Only GPU pins are token-addressable."""
    assert all(t in ("gpu", "backend") for t in targets), (
        f"Invalid {action} targets: {targets!r}. Must be a subset of ['gpu', 'backend']."
    )
    global _BACKEND_TARGET_WARNED
    if "backend" in targets and not _BACKEND_TARGET_WARNED:
        _BACKEND_TARGET_WARNED = True
        psrl_logger.warning("[KVCache] Ignoring token-addressed backend %s requests.", action)


class KVCacheManager:
    """Coordinate GPU prefix caching and one optional CPU cache backend."""

    def __init__(self, backend: KVCacheBackend | None = None, *, gpu_pin_block_budget: int = 0) -> None:
        self.backend = backend
        self._gpu_pin_budget = gpu_pin_block_budget
        self._pinned_gpu_blocks = 0
        self._gpu_pinned_order: deque[list[int]] = deque()
        self.current_version = 0
        self._inference_engine = None
        self._blocked = False

    @property
    def backend_name(self) -> str:
        return self.backend.name if self.backend is not None else "none"

    @property
    def drain_timeout_s(self) -> float | None:
        return self.backend.drain_timeout_s if self.backend is not None else None

    @property
    def requires_barrier(self) -> bool:
        return self.backend is not None and self.backend.requires_barrier

    @property
    def is_attached(self) -> bool:
        return self._inference_engine is not None

    async def start(self) -> None:
        if self.backend is not None:
            try:
                await self.backend.start()
            except BaseException:
                await self.close()
                raise

    def get_engine_kwargs(self) -> dict:
        return self.backend.get_engine_kwargs() if self.backend is not None else {}

    def validate_engine(self, vllm_config) -> None:
        """
        Reject any connector or parallel layout changed by vLLM argument processing.
        """
        transfer = vllm_config.kv_transfer_config
        if self.backend is None:
            if transfer is not None:
                raise ValueError("The selected pool must run without a KV connector.")
            return
        expected = self.backend.get_engine_kwargs()["kv_transfer_config"]
        if (
            not vllm_config.cache_config.enable_prefix_caching
            or transfer is None
            or transfer.kv_connector_module_path != expected.get("kv_connector_module_path")
            or any(getattr(transfer, key) != value for key, value in expected.items())
        ):
            raise ValueError(f"Expected APC and the configured {expected['kv_connector']} for this pool.")
        self.backend.configure_engine(vllm_config)

    def attach_engine(self, inference_engine) -> None:
        self._inference_engine = inference_engine
        psrl_logger.info(f"[KVCache] Engine attached with backend={self.backend_name!r}.")

    def set_current_version(self, version: int) -> None:
        """Commit the local version only after this replica has loaded its weights."""
        self.current_version = version
        psrl_logger.info(f"[KVCache] current_version set to {version}.")

    def require_healthy(self) -> None:
        if self._blocked:
            raise RuntimeError("Cache invalidation failed. Restart the quarantined rollout actor.")
        if self.backend is not None:
            self.backend.require_healthy()

    async def watch(self) -> None:
        if self.backend is not None:
            await self.backend.watch()

    async def drain(self, *, require_empty: bool = False) -> None:
        self._assert_engine()
        self.require_healthy()
        if self.backend is not None:
            try:
                await self.backend.drain(self._inference_engine, require_empty=require_empty)
            except BaseException:
                self._blocked = True
                raise

    async def reset_caches(self, *, reset_connector: bool = True, weight_update: bool = False) -> None:
        """Fence connector I/O and release GPU pins before resetting the cache hierarchy."""
        await self.drain()
        engine = self._inference_engine
        try:
            freed = await self.unpin_all_gpu()
            if self.requires_barrier and (type(freed) is not int or freed < 0):
                raise RuntimeError(f"Invalid GPU unpin acknowledgement {freed!r}.")
            if self.backend is None:
                await engine.reset_prefix_cache(reset_connector=False)
            else:
                await self.backend.invalidate(engine, reset_connector=reset_connector, weight_update=weight_update)
            await engine.reset_mm_cache()
            await engine.reset_encoder_cache()
        except BaseException:
            self._blocked = self.requires_barrier
            raise

    async def close(self) -> None:
        self._inference_engine = None
        if self.backend is not None:
            await self.backend.close()

    async def pin(self, tokens: list[int], targets: list[str]) -> bool:
        """Pin GPU blocks, evicting the oldest pins first when the budget is exceeded."""
        self._assert_engine()
        assert tokens, "tokens must be a non-empty list."
        assert targets, "targets must be a non-empty list."
        _check_pin_targets(targets, "pin")
        if "gpu" not in targets:
            return True
        return await self._pin_gpu(tokens)

    async def unpin(self, tokens: list[int], targets: list[str]) -> bool:
        """
        Unpin a trajectory's cached prefix, allowing LRU eviction.

        Args:
            tokens (list[int]): Full token sequence for the trajectory.
            targets (list[str]): Subset of `["gpu"]`. `"backend"` is accepted for
                wire compatibility and ignored.

        Returns:
            bool: True if the GPU unpin completed.
        """
        self._assert_engine()
        assert tokens, "tokens must be a non-empty list."
        assert targets, "targets must be a non-empty list."
        _check_pin_targets(targets, "unpin")
        if "gpu" not in targets:
            return True
        return await self._unpin_gpu(tokens)

    def _assert_engine(self) -> None:
        assert self._inference_engine is not None, (
            "KVCacheManager inference engine is not attached. Call attach_engine() after the rollout is initialised."
        )

    async def _utility(self, method: str, *args) -> object:
        """
        Call a `psrl_*` method on the vLLM `EngineCore` via `call_utility_async`.

        GPU block-pool operations must run in the EngineCore process, next to
        `block_pool`, so they are dispatched there rather than to a worker.
        This is safe for TP>1 because the state is never copied across
        process boundaries.

        Args:
            method (str): The `RolloutScheduler` method name to call on EngineCore.
            *args: Positional arguments forwarded to the method.

        Returns:
            object: The return value of the called method.
        """
        return await self._inference_engine.engine_core.call_utility_async(method, *args)

    async def _pin_gpu(self, tokens: list[int]) -> bool:
        """
        Pin GPU prefix-cache blocks for `tokens`, enforcing the budget.

        `psrl_pin_gpu` returns the number of blocks actually pinned by PSRL.
        Budget enforcement uses that authoritative count, avoiding any separate
        cache-info query path.

        Args:
            tokens (list[int]): Full token sequence for the trajectory.

        Returns:
            bool: True if the pin succeeded, False if the budget cannot accommodate it.
        """
        pinned: int = await self._utility("psrl_pin_gpu", tokens)
        if pinned <= 0:
            psrl_logger.debug("[KVCache] GPU pin: no matching prefix-cache blocks pinned.")
            return True

        self._pinned_gpu_blocks += pinned
        self._gpu_pinned_order.append(tokens)

        if self._gpu_pin_budget > 0:
            # Evict oldest-pinned trajectories until the budget is satisfied.
            newest_evicted = False
            while self._pinned_gpu_blocks > self._gpu_pin_budget and self._gpu_pinned_order:
                oldest_tokens = self._gpu_pinned_order.popleft()
                if oldest_tokens is tokens:
                    newest_evicted = True
                freed: int = await self._utility("psrl_unpin_gpu", oldest_tokens)
                self._pinned_gpu_blocks = max(0, self._pinned_gpu_blocks - freed)
                psrl_logger.debug(
                    f"[KVCache] GPU pin budget: evicted oldest trajectory "
                    f"({freed} blocks freed, budget={self._gpu_pin_budget})."
                )

            # If the newest trajectory alone exceeds the budget, the eviction
            # loop eventually unpins it. Report the budget miss to the caller.
            if newest_evicted:
                psrl_logger.warning(
                    f"[KVCache] GPU pin budget exceeded after pinning {pinned} blocks (budget={self._gpu_pin_budget})."
                )
                return False

        psrl_logger.debug(
            f"[KVCache] GPU pin: {pinned} blocks pinned, "
            f"total={self._pinned_gpu_blocks}, budget={self._gpu_pin_budget}."
        )
        return True

    async def _unpin_gpu(self, tokens: list[int]) -> bool:
        """
        Unpin GPU prefix-cache blocks for `tokens`.

        Args:
            tokens (list[int]): Full token sequence for the trajectory.

        Returns:
            bool: True if the unpin succeeded.
        """
        freed: int = await self._utility("psrl_unpin_gpu", tokens)
        self._pinned_gpu_blocks = max(0, self._pinned_gpu_blocks - freed)
        # Remove from order tracking (`deque` does not support arbitrary removal,
        # so rebuild without the evicted entry).
        self._gpu_pinned_order = deque(t for t in self._gpu_pinned_order if t != tokens)
        psrl_logger.debug(f"[KVCache] GPU unpin: {freed} blocks freed, total={self._pinned_gpu_blocks}.")
        return True

    async def unpin_all_gpu(self) -> int:
        """
        Release every GPU block PSRL pinned.

        vLLM refuses to reset the prefix cache while any block is still
        referenced, so a weight update has to drop PSRL's own pins first or the
        cache keeps serving KV produced by the previous weights.

        Returns:
            int: Number of blocks unpinned.
        """
        if self._inference_engine is None:
            return 0
        freed: int = await self._utility("psrl_unpin_all_gpu")
        self._gpu_pinned_order.clear()
        self._pinned_gpu_blocks = 0
        psrl_logger.debug(f"[KVCache] Released every GPU pin: {freed} blocks freed.")
        return freed
