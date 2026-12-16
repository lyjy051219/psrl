"""Start and reap subprocesses owned by a cache service."""

import logging
import os
import subprocess

psrl_logger = logging.getLogger(__file__)

_TERMINATE_GRACE_S = 10.0


class CacheRuntimeError(RuntimeError):
    """Raised when a cache service fails to start or become ready."""


def spawn_process(argv: list[str], log_path: str, what: str) -> subprocess.Popen:
    """
    Launch a detached cache process with its output redirected to a file.

    Args:
        argv (list[str]): Full command line.
        log_path (str): File to append stdout/stderr to.
        what (str): Human-readable process name for logging.

    Returns:
        subprocess.Popen: The running process handle.

    Raises:
        CacheRuntimeError: If the process could not be spawned.
    """
    log_dir = os.path.dirname(log_path)
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)
    psrl_logger.info(f"[KVCache] Starting {what}: {' '.join(argv)} (log: {log_path})")
    try:
        with open(log_path, "ab") as log_file:
            return subprocess.Popen(
                argv,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
    except OSError as e:
        raise CacheRuntimeError(f"Failed to start {what}: {e}") from e


def stop_process(process: subprocess.Popen, what: str) -> None:
    """
    Terminate a child process, escalating to SIGKILL after a grace period.

    Args:
        process (subprocess.Popen): The process to stop.
        what (str): Human-readable process name for logging.
    """
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=_TERMINATE_GRACE_S)
    except subprocess.TimeoutExpired:
        psrl_logger.warning(f"[KVCache] {what} ignored SIGTERM. Killing it.")
        process.kill()
        process.wait()
