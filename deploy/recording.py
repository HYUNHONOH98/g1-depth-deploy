"""Pass tick snapshots through a bounded ring to a separate disk writer."""

import json
import multiprocessing
import os
import signal
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from loguru import logger


class RolloutWriter:
    """The producer reserves a slot without waiting, then writes directly into it."""

    def __init__(self, root: Path, metadata: dict, dtype: np.dtype, *, inference_fields=(), run_id: str = "",
                 chunk_rows: int = 50, queue_rows: int = 150):
        if dtype.hasobject or chunk_rows <= 0 or queue_rows <= 0:
            raise ValueError("Rollout recording needs a fixed-width dtype and positive buffer sizes")
        root.mkdir(parents=True, exist_ok=True)
        stat = root.stat()
        owner = (stat.st_uid, stat.st_gid)
        if run_id:
            if run_id in (".", "..") or Path(run_id).name != run_id:
                raise ValueError("G1_TRACE_RUN_ID must be a directory name")
            self.path = root / run_id
            self.path.mkdir(mode=0o750)
        else:
            prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-")
            self.path = Path(tempfile.mkdtemp(prefix=prefix, dir=root))
        _assign_owner(self.path, owner)

        context = multiprocessing.get_context("spawn")
        buffer = context.RawArray("B", queue_rows * dtype.itemsize)
        self._ring = np.ndarray(queue_rows, dtype=dtype, buffer=buffer)
        self._free = context.Semaphore(queue_rows)
        self._pending = context.Semaphore(0)
        self._closing = context.Event()
        self._failed = context.RawValue("b", False)
        self._dropped = context.RawValue("q", 0)
        self._deadline_drops = context.RawValue("q", 0)
        self._write_at = 0
        self._reserved = False
        store = _ChunkStore(self.path, owner, metadata, inference_fields)
        self._worker = context.Process(
            target=_consume,
            args=(store, buffer, dtype, queue_rows, chunk_rows, self._free, self._pending,
                  self._closing, self._failed, self._dropped, self._deadline_drops),
            name="g1-rollout-writer",
            daemon=True,
        )
        self._worker.start()
        logger.info(f"[Rollout] recording at {self.path}")

    def reserve(self) -> np.void | None:
        if self._failed.value or not self._free.acquire(block=False):
            self._dropped.value += 1
            return None
        self._reserved = True
        return self._ring[self._write_at]

    def commit(self) -> None:
        self._reserved = False
        self._write_at = (self._write_at + 1) % len(self._ring)
        self._pending.release()

    def discard(self, *, deadline: bool = False) -> None:
        if self._reserved:
            self._reserved = False
            self._dropped.value += 1
            if deadline:
                self._deadline_drops.value += 1
            self._free.release()

    def close(self) -> None:
        self._closing.set()
        self._worker.join(timeout=10)
        if self._worker.is_alive():
            logger.error(f"[Rollout] final flush timed out. Finished chunks are readable at {self.path}")
            self._worker.terminate()
            self._worker.join(timeout=1)
        elif self._worker.exitcode:
            logger.error(f"[Rollout] writer exited with code {self._worker.exitcode}: {self.path}")


class _ChunkStore:
    def __init__(self, path, owner, metadata, inference_fields):
        self.path = path
        self.owner = owner
        self.metadata = {**metadata, "format_version": 1, "run_id": path.name}
        self.inference_fields = inference_fields
        self.chunks = 0
        self.written = 0

    def manifest(self, status, dropped, deadline_drops=0, error=None):
        data = {**self.metadata, "status": status, "chunks": self.chunks,
                "written_ticks": self.written, "dropped_ticks": dropped, "deadline_dropped_ticks": deadline_drops}
        if error is not None:
            data["error"] = error
        partial = self.path / "manifest.json.part"
        partial.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        self._finalize(partial, self.path / "manifest.json")

    def write(self, frames):
        if self.inference_fields:
            idle = ~frames["inference_ran"]
            for key in self.inference_fields:
                column = frames[key]
                column[idle] = np.nan if np.issubdtype(column.dtype, np.floating) else 0
        columns = {field: frames[field] for field in frames.dtype.names}
        path = self.path / f"chunk_{self.chunks:06d}.npz"
        partial = path.with_suffix(".npz.part")
        with partial.open("wb") as stream:
            np.savez_compressed(stream, **columns)
        self._finalize(partial, path)
        self.chunks += 1
        self.written += len(frames)

    def _finalize(self, partial, path):
        partial.chmod(0o640)
        _assign_owner(partial, self.owner)
        partial.replace(path)


def _assign_owner(path: Path, owner):
    if os.geteuid() == 0:
        os.chown(path, *owner)


def _consume(store, buffer, dtype, queue_rows, chunk_rows, free, pending, closing, failed, dropped, deadline_drops):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    ring = np.ndarray(queue_rows, dtype=dtype, buffer=buffer)
    batch = np.empty(chunk_rows, dtype=dtype)
    read_at = 0
    rows = 0
    try:
        os.nice(10)
        store.manifest("recording", 0)
        while True:
            if not pending.acquire(timeout=0.1):
                if not closing.is_set():
                    continue
                # The last slot can be committed between the timeout and close.
                if not pending.acquire(block=False):
                    break
            batch[rows] = ring[read_at]
            read_at = (read_at + 1) % queue_rows
            free.release()
            rows += 1
            if rows == chunk_rows:
                store.write(batch)
                rows = 0
        if rows:
            store.write(batch[:rows])
        store.manifest("complete", dropped.value, deadline_drops.value)
        logger.info(f"[Rollout] saved {store.written} ticks, dropped {dropped.value}: {store.path}")
    except Exception as error:
        failed.value = True
        logger.error(f"[Rollout] writer stopped: {error}")
        try:
            store.manifest("failed", dropped.value, deadline_drops.value, error=str(error))
        except OSError:
            pass
