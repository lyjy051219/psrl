"""
Check PSRL rollout dependencies or install the matching Mooncake wheel.
"""

import argparse
import json
import os
import shlex
import subprocess
import sys
from importlib import import_module, metadata
from pathlib import Path

from psrl.utils.kv_cache.config import MP_CONNECTOR_MODULE, MP_CONNECTOR_NAME
from psrl.utils.kv_cache.mooncake_install import (
    CUDA_WHEELS,
    MOONCAKE_VERSION,
    check_mooncake_installation,
    cuda_environment,
    mooncake_wheel,
)


def _check_version(package: str, expected: str, revision: str) -> str:
    version = metadata.version(package)
    # Patched editable checkouts can carry a development version from `setuptools_scm`.
    source = Path(import_module(package).__file__).resolve().parents[1]
    if (source / ".git").exists():
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
        if head != revision:
            raise RuntimeError(f"Expected {package} v{expected} at {revision!r}. Found {head!r}.")
    elif version.split("+")[0] != expected:
        raise RuntimeError(f"Install the PSRL build of {package}=={expected}. Found {version!r}.")
    return version


def check_environment(backend: str) -> dict[str, str]:
    """
    Verify the requested GPU backend before starting a rollout replica.
    """
    if backend not in {"apc", "lmcache", "mooncake"}:
        raise ValueError(f"Unknown KV cache backend {backend!r}.")
    import torch

    info = check_mooncake_installation() if backend == "mooncake" else cuda_environment()
    if not torch.cuda.is_available():
        raise RuntimeError(
            "No GPU is visible to PyTorch. Check the container device mapping and CUDA_VISIBLE_DEVICES."
        )
    info.update(
        backend=backend,
        torch=torch.__version__,
        vllm=_check_version("vllm", "0.30.0", "ced6857afa0ea7b2e3f0846a62e1394e90f15607"),
    )
    from vllm.v1.metrics.stats import SchedulerStats

    plugins = os.environ.get("VLLM_PLUGINS")
    if (
        "req_id_to_prompt_token_num" not in SchedulerStats.__annotations__
        or not metadata.entry_points(group="vllm.general_plugins", name="custom_patches")
        or (plugins is not None and "custom_patches" not in plugins.split(","))
    ):
        raise RuntimeError("Apply the PSRL vLLM patch and enable the custom_patches plugin in VLLM_PLUGINS.")
    import_module("vllm_patches")
    import_module("smg.router")
    if backend == "lmcache":
        info["lmcache"] = _check_version("lmcache", "0.5.5", "05a013b29da78cf2321b9b46ec5039dde2fb0bb0")
        import_module("lmcache.c_ops")
        import_module("lmcache.v1.distributed.pin_groups")
        info["connector"] = getattr(import_module(MP_CONNECTOR_MODULE), MP_CONNECTOR_NAME).__name__
    elif backend == "mooncake":
        from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.connector import MooncakeStoreConnector

        info["connector"] = MooncakeStoreConnector.__name__
    return info


def _install_command(package: str) -> list[str]:
    return [sys.executable, "-m", "pip", "install", "--only-binary=:all:", f"{package}=={MOONCAKE_VERSION}"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=["mooncake", "lmcache", "apc"], default="mooncake")
    parser.add_argument("--install", action="store_true", help="Install and check the selected Mooncake wheel.")
    parser.add_argument("--dry-run", action="store_true", help="Show the plan without loading GPU libraries.")
    args = parser.parse_args()
    if args.install and args.backend != "mooncake":
        parser.error("Only the Mooncake installer is available.")
    try:
        if args.dry_run:
            result = {"command": f"python -m scripts.kv_cache.preflight --backend {args.backend}"}
            if args.install:
                result["command"] = "bash scripts/install_mooncake.sh"
            if args.backend == "mooncake":
                result.update({f"CUDA {major}": shlex.join(_install_command(p)) for major, p in CUDA_WHEELS.items()})
        elif args.install:
            package = mooncake_wheel(cuda_environment()["torch_cuda"])
            subprocess.run(_install_command(package), check=True)
            result = check_mooncake_installation()
        else:
            result = check_environment(args.backend)
    except (ImportError, OSError, AttributeError, RuntimeError, subprocess.CalledProcessError) as exc:
        parser.error(f"Dependency check failed for {args.backend!r}. {exc}")
    json.dump(result, sys.stdout, indent=2)
    sys.stdout.write("\n")


if __name__ == "__main__":
    main()
