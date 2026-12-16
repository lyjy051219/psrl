# Mooncake Store for multi-turn rollout

Use vLLM APC for GPU prefixes and select one optional DRAM store per rollout pool.
Run the smoke check before comparing performance. A successful smoke run requires a
completed external read after GPU eviction and exact agreement with the APC control.

## Prepare the environment

Run from the root of this checkout in a PSRL GPU environment. Set the following
variables in the shell that launches the experiment.

| Variable | Value |
| --- | --- |
| `MODEL` | Local Hugging Face checkpoint and tokenizer directory, with at least 4096 token IDs |
| `RUN` | The run directory printed by the benchmark, under `results/kv_cache` by default |

Run the standalone benchmark on one Linux GPU host with one rollout replica,
the multiprocessing executor and TP, PP, EP and DP of one. It requires a single KV cache group. Use
a dense, full-attention model that fits alongside the requested GPU blocks.
The training recipe can require other GPUs for training and validation.

Use PSRL's patched vLLM 0.30.0, its `custom_patches` plugin, veRL and the
PSRL build of SMG. For LMCache use the patched 0.5.5 MP package from the
GPU image or the project's [LMCache installer](../../scripts/install_lmcache.sh)
in a matching CUDA 12 environment. The GPU Dockerfile installs the CUDA 13
Mooncake wheel for its cu130 build. The CPU Dockerfile uses the non-CUDA wheel.
The Dockerfiles fetch PSRL from upstream. Mount this checkout and install both
the package and its plugin from here before running a local branch.

```bash
python -m pip install --no-deps -e patch/vllm/vllm_plugin -e .
bash scripts/install_mooncake.sh --dry-run
bash scripts/install_mooncake.sh
python -m scripts.kv_cache.preflight --backend apc
python -m scripts.kv_cache.preflight --backend mooncake
python -m scripts.kv_cache.preflight --backend lmcache
```

Run the installer and Mooncake check only on hosts that need Mooncake.
The installer checks the Python ABI, architecture, PyTorch CUDA version,
container CUDA version when set, and loaded `libcudart`. CUDA 12 selects
`mooncake-transfer-engine==0.3.14`. CUDA 13 selects
`mooncake-transfer-engine-cuda13==0.3.14`. Use a clean environment if
another distribution provides `mooncake`. Keep `setpriv` from util-linux
on PATH. The actor checks the C++ Store API and runs the Master binary
from that same distribution.

Leave `MOONCAKE_CONFIG_PATH`, `MOONCAKE_ENABLE_EMBEDDED_MASTER` and
`MOONCAKE_PREFERRED_SEGMENT` unset. Give the job its own network namespace
and writable log directory. Keep worker processes in the actor's namespace.
No standalone storage daemon is needed.

## Select the backend

Preview the three Hydra configurations without starting training. The common
arguments select a multi-turn agent and a single rollout GPU.

```bash
common=(
    gen_actor_rollout_ref.rollout.agent.default_agent_loop=multi_turn_agent
    gen_actor_rollout_ref.rollout.multi_turn.enable=true
    gen_actor_rollout_ref.rollout.enable_prefix_caching=true
    gen_actor_rollout_ref.rollout.tensor_model_parallel_size=1
    gen_actor_rollout_ref.rollout.pipeline_model_parallel_size=1
    gen_actor_rollout_ref.rollout.data_parallel_size=1
    psrl.deployment.n_rollout_instances=1
    psrl.deployment.rollout_nnodes_per_instance=1
    psrl.deployment.rollout_ngpus_per_node_per_instance=1
)
apc=(psrl.lmcache.enable=false psrl.mooncake.enable=false)
lm=(psrl.lmcache.enable=true psrl.mooncake.enable=false psrl.lmcache.offload_size_gb=8 psrl.lmcache.l1_init_size_gb=8)
mc=(psrl.lmcache.enable=false psrl.mooncake.enable=true psrl.mooncake.global_segment_size=8GB)
python -m psrl.trainer.main_ppo --cfg job "${common[@]}" "${apc[@]}"
python -m psrl.trainer.main_ppo --cfg job "${common[@]}" "${lm[@]}"
python -m psrl.trainer.main_ppo --cfg job "${common[@]}" "${mc[@]}"
```

For training, add one backend array to the existing `python -m psrl.trainer.main_ppo`
command in a working multi-turn recipe. Keep the recipe's agent, environment,
dataset, model and trainer settings, match the parallel layout above and omit
`--cfg job`. Check the resolved pool in the server log with `PSRL_LOGGING_LEVEL=INFO`.

For eight independent rollout GPUs, change `psrl.deployment.n_rollout_instances`
to `8` in the common arguments for all three runs. Keep one GPU and one node
per replica. Each Mooncake actor owns its own Master, keys and segment.
Use `psrl.mooncake.master_server_address=127.0.0.1:0` so the node's port
scanner assigns distinct RPC and admin ports. A reset affects only that replica.

| Resolved backend | Engine connector | CPU services |
| --- | --- | --- |
| `none` | None | None |
| `lmcache` | `LMCacheMPConnector` from the patched LMCache package | MP server and configured LMCache services |
| `mooncake` | Native `MooncakeStoreConnector` with `kv_both` | Private Master and embedded worker segment |

The [Hydra group](../../psrl/trainer/config/psrl/mooncake.yaml) defaults to
disabled. The [selector](../../psrl/utils/kv_cache/config.py) runs during
configuration validation and again in the rollout actor. Mooncake excludes
validation, teacher, reward and `generate_only_agent` pools. LMCache retains
its own pool overrides. Both switches enabled together are an error.
Remove separate vLLM config files, KV transfer or KV offloading arguments
and routed expert replay when selecting a connector. Keep TransferQueue on
`SimpleStorage` with Mooncake. Disable weight offloading, LMCache events,
P2P, pin groups, L2 adapters, KV migration and LMCache overlap scoring.
The ordinary GPU KV event stream, PSRL scheduler and TITO routing remain available.

## How Mooncake connects to PSRL

The [rollout factory](../../psrl/workers/gen/kv_cache.py) creates a
[manager](../../psrl/utils/kv_cache/manager.py) with zero or one
[CPU backend](../../psrl/utils/kv_cache/backend.py). The manager owns GPU
pins and the local weight version. The backend owns the service, connector
settings and invalidation policy. vLLM moves KV tensors directly through
its native connector.

```mermaid
flowchart LR
    subgraph PSRL
        M[KVCacheManager] --> B[MooncakeBackend]
        B --> R[MooncakeRuntime]
    end
    subgraph vLLM
        C[MooncakeStoreConnector]
    end
    subgraph Mooncake
        S[Store]
        A[Master]
    end
    B -->|configures| C
    R -->|starts and monitors| A
    C <-->|KV blocks| S
    S -->|metadata| A
```

The [LMCache backend](../../psrl/utils/kv_cache/lmcache.py) owns its MP
server, HTTP operations and peer registry. The [SMG servicer](../../psrl/workers/gen/lmcache_servicer.py)
uses the same cache manager as direct generation. Only LMCache pools expose
peer transfers and off-GPU events. With multi-version caching enabled,
requests receive the loaded model version when they enter the engine.

## Configure and own the store

| Setting under `psrl.mooncake` | Meaning |
| --- | --- |
| `master_server_address` | `127.0.0.1:0` allocates a local RPC port. A fixed port is allowed only for one replica |
| `runtime_dir` | Private subdirectory parent, defaulting to `psrl.logging_path` |
| `global_segment_size` | Shared KV capacity per contributing rank, default `8GB` |
| `local_buffer_size` | Additional private buffer per rank, default `1GB` |
| `cache_prefix` | Namespace stem. PSRL adds the model digest, layout, replica and launch identity |
| `mode`, `protocol`, `device_name`, `enable_offload` | Embedded DRAM, TCP, empty device string and disk offload disabled |
| `load_async`, `lookup_async`, `save_decode_cache` | Required async load, optional async lookup and optional decode saves. The latter two default to false |
| `startup_timeout_s`, `drain_timeout_s` | Master readiness and individual drain or reset deadlines |

Sizes accept positive bytes or binary B, KB, MB and GB units. Budget the sum
of the segment and buffer for every replica on the same host. Eight replicas
with `50GB` segments and `1GB` buffers need 408 GiB before the model, Ray,
metadata and the operating system. PSRL checks available host and cgroup
memory and verifies mounted capacity per actor. Concurrent startup checks
do not reserve memory for other actors.

The [runtime](../../psrl/utils/kv_cache/mooncake.py) checks both listeners
against its child PID, the Master version and leader readiness. It writes
`store.json` atomically and sets its absolute path inside the Ray actor before
vLLM creates EngineCore and Worker processes. Both must see that path.
The Master RPC port also distinguishes the local lookup and reset IPC endpoint.

**Keep the Master exclusive.** A native connector reset removes all keys.
A cache prefix cannot isolate that operation. A weight pull closes generation
admission, pauses scheduling without an implicit reset and drains lookups,
loads and saves. After loading weights, PSRL releases GPU pins, checks the
GPU and connector reset acknowledgement, verifies an empty Store and clears
MM and encoder caches. Changed segments, missing ownership or a failed reset
block service. Restart the affected actor with a fresh Master. Level 2 sleep
drops local KV and requires a weight pull before serving again. Disable
`psrl.profile.fix_weight` when using level 2 sleep. Clearing caches after wake
cannot substitute for reloading the weights. A failed manual sync disables
routing to the affected replica and releases waiting requests.

## Verify recovery on the GPU

```bash
python -m scripts.kv_cache.benchmark compare --dry-run
python -m scripts.kv_cache.benchmark smoke --model "$MODEL" --gpu 0 --backend mooncake
python -m scripts.kv_cache.benchmark smoke --model "$MODEL" --gpu 0 --backend lmcache
```

Each smoke includes its own APC control. Use `--backend all` to check both
stores with one control. The driver starts a local Ray instance. Each arm runs
a fresh PSRL rollout server with fixed checkpoint weights, the production
scheduler and the SMG streaming gRPC servicer. The client sends precomputed
token IDs directly to that worker. This isolates cache behavior from gateway
selection, prompt rendering and training. Full TITO, distributed synchronization
and real changes between weight snapshots require separate training validation.

1. An unrelated request warms the engine. The cold request uses a chunk-aligned
   prefix plus one suffix token. A completed store must be observed.
2. A repeat must hit GPU APC. Independent prompts then compete for more blocks
   than the GPU budget. No cache clear occurs during this eviction test.
3. The same prefix with a different suffix must miss GPU APC. Each store must
   complete a positive-byte load and restore prompt tokens with zero transfer
   failures. The APC control computes the whole prompt. Greedy output IDs must
   match exactly. A missing observation or mismatch invalidates the repeat.
4. A separate synchronization pause and reset keeps the checkpoint fixed.
   The next request must be cold, then write and recover its prefix again.

If the CPU budget cannot retain the prefix under pressure, increase `--cpu-gib`
or reduce `--gpu-blocks` for every arm. Leave space for one full context and
the GPU null block. Set `--master-port` only when a fixed free port is required.

## Compare and summarize

```bash
python -m scripts.kv_cache.benchmark compare --model "$MODEL" --gpu 0 --tp 1 \
    --cpu-gib 8 --buffer-gib 1 --gpu-blocks 512 --block-size 16 --chunk-size 256 \
    --prefix-tokens 1024 --output-tokens 8 --context-length 4096 --concurrency 2 \
    --turns 3 --tool-wait-s 0.05 --seed 42 --repeats 3 --timeout-s 120 \
    --master-port 0 --output-dir results/kv_cache
python -m scripts.kv_cache.aggregate "$RUN/requests.jsonl" --output-dir "$RUN"
```

Comparison rotates backend order and includes the recovery checks in each
repeat. The `replay` phase grows fixed prompts across concurrent trajectories.
Generated output never changes the next input. Only prompt reuse is measured.
Decode reuse is unavailable. Keep output shorter than one block, prefixes
aligned to chunks and chunks divisible by the GPU block size.

The benchmark sets one LMCache MP server's capacity and initial allocation to
the same GiB as the Mooncake rank's segment, with lazy allocation disabled.
It uses engine-driven transfers, no pin groups, no L2 adapters, no P2P, no
lazy offload or eager prefetch, and clears LMCache during the reset check.
The Mooncake private buffer and process overhead are separate from KV capacity.

| Output in the run directory | Interpretation |
| --- | --- |
| `plan.json`, `versions.json` | Options, seed, order, service plan and preflight details |
| `requests.jsonl` | PSRL gRPC samples, prompt digests, output IDs, actual geometry and phase counters |
| `summary.csv`, `summary.md` | Automatic per-repeat, per-phase metrics and compact comparison |
| `errors.json` | Evidence checks that stopped a comparison, when present |
| Per-arm directories | Server logs, prefill composition and the dedicated Master or MP log |

The aggregate command also accepts multiple JSONL files. It deduplicates
identical request records and rejects conflicting duplicates. Inspect failed
and unverified samples before using timings. Missing telemetry, interrupted
counters and undefined rates appear as `N/A`.

- Native PrefillStats count each prompt once. GPU hits, external hits and
  computed tokens must sum to prompt length. Re-prefill subtracts both hit
  counts from the candidate historical prefix and floors the result at zero.
- Lookup hit tokens measure scheduler queries. Transfer metrics use one delta
  per phase on its final row. Mooncake reports successful `save_put`,
  `load_get` and `lookup_exists` operations, failures and failed keys.
  A failed load followed by recomputation invalidates the measurement.
- LMCache measures from submission to acknowledged store commit or completed
  retrieval scatter. Its intervals include staging and dispatch. Lookup time
  and failed key counts are unavailable. Compare end-to-end latency and
  throughput across backends. Operation bandwidth is diagnostic.
- TTFT starts at request submission and ends at the first streamed token.
  Request latency includes completion. Throughput uses phase wall time with
  waits. Tool waits are summed across requests and can overlap.
- Startup is separate. RSS and available PSS are sampled every 250 ms across
  the actor and its descendants. Peaks accumulate through the current phase.
  Shared memory can appear multiple times in RSS. Metadata is included in
  process memory and has no independent counter.

## Stop or roll back

Let the benchmark finish or send Ctrl-C or SIGTERM to its driver. A normal
shutdown stops gRPC and the engine, terminates only the owned cache child
and removes its worker JSON. Logs and experiment files remain. Training uses
coordinator shutdown. If the actor dies abruptly, the Master receives a parent
death signal. Inspect the job's private directory for stale files after a hard
kill. Never issue a global process kill or clear another job's Master.

To roll back, stop the job and restart with the APC or LMCache array above.
Neither path loads the native Mooncake client. Keep a separately pinned image
if other workloads depend on a different Mooncake distribution.

For implementation details see the
[vLLM Store guide](https://docs.vllm.ai/en/v0.30.0/features/mooncake_store_connector_usage/),
[worker](https://docs.vllm.ai/en/v0.30.0/api/vllm/distributed/kv_transfer/kv_connector/v1/mooncake/store/worker/)
and [Mooncake 0.3.14 release](https://github.com/kvcache-ai/Mooncake/releases/tag/v0.3.14).
