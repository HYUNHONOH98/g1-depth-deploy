"""Publish finalized managed sessions and remove only verified local copies."""

import argparse
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import signal
from threading import Event
from zipfile import BadZipFile, ZipFile

import requests

from replay.download import attachment_bytes
from replay.export import build_artifacts
from replay.notion import MIB, Notion, publish_page, rollout_destination
from replay.trace import CAMERA_FILENAME, Trace

LOGGER = logging.getLogger(__name__)
RUN_NAME = re.compile(r"[0-9]{8}T[0-9]{6}Z-[a-f0-9]{8}")
TOMBSTONE = ".uploaded-"
ARTIFACTS = ("rollout.zip", "replay.mp4")
FILES = frozenset(("manifest.json", *ARTIFACTS, ".export.lock", ".replay-renderer"))
PARTIALS = frozenset(("manifest.json.part", "rollout.zip.part", "replay.mp4.part"))
CHUNK = re.compile(r"chunk_[0-9]{6,}\.npz")


def _known_file(name):
    return name in FILES | PARTIALS or CHUNK.fullmatch(name) or CAMERA_FILENAME.fullmatch(name)


def _check_managed_files(path):
    for item in path.iterdir():
        if item.is_symlink() or not item.is_file() or not _known_file(item.name):
            raise ValueError(f"Unexpected file in managed rollout {path.name}: {item.name}")


def _digest(blocks):
    value = hashlib.sha256()
    size = 0
    for block in blocks:
        value.update(block)
        size += len(block)
    return size, value.digest()


def _file_digest(file):
    return _digest(iter(lambda: file.read(MIB), b""))


def verify_archive(path, trace):
    source = [trace.path / "manifest.json", *trace.chunks, *trace.camera_frames]
    with ZipFile(path) as archive:
        expected = {file.name for file in source}
        if set(archive.namelist()) != expected or len(archive.infolist()) != len(expected):
            raise ValueError("Rollout ZIP contents differ from recorded files")
        for file in source:
            with file.open("rb") as local, archive.open(file.name) as bundled:
                if _file_digest(local) != _file_digest(bundled):
                    raise ValueError(f"Rollout ZIP does not reproduce {file.name}")


def transfer(path, api, source_id):
    _check_managed_files(path)
    with (path / ".export.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        trace = Trace(path)
        if trace.manifest["run_id"] != path.name or trace.manifest["chunks"] != len(trace.chunks):
            raise ValueError("Rollout manifest does not match its directory or chunks")
        if trace.manifest["status"] != "complete" or trace.manifest["written_ticks"] != len(trace):
            raise ValueError("Rollout has not finalized all of its control records")
        archive, video = build_artifacts(trace)
        verify_archive(archive, trace)
        with video.open("rb") as stream:
            if stream.read(8)[4:] != b"ftyp":
                raise ValueError("Replay was not rendered as an MP4")
        page = publish_page(trace, api=api, source_id=source_id)
        attachments = api.rollout_attachments(page["id"])
        for artifact in (archive, video):
            with artifact.open("rb") as stream:
                local = _file_digest(stream)
            remote = _digest(attachment_bytes(api, attachments[artifact.name], artifact.name))
            if remote != local:
                raise ValueError(f"Notion attachment differs from the local {artifact.name}")
        _check_managed_files(path)
        # Atomically stage only this verified session for deletion. Any interruption
        # during unlink is retried from this directory name on the next start.
        verified = path.with_name(TOMBSTONE + path.name)
        if verified.exists() or verified.is_symlink():
            raise FileExistsError(verified)
        path.rename(verified)
        shutil.rmtree(verified)
    LOGGER.info("Uploaded and removed local rollout %s · %s", path.name, page["url"])


def sweep(root, api):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".sync.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            LOGGER.info("A sync is already running")
            return True
        pending = []
        complete = True
        for path in sorted(root.iterdir()):
            if path.is_symlink() or not path.is_dir():
                continue
            if path.name.startswith(TOMBSTONE) and RUN_NAME.fullmatch(path.name.removeprefix(TOMBSTONE)):
                try:
                    _check_managed_files(path)
                    shutil.rmtree(path)
                except (ValueError, OSError) as error:
                    LOGGER.warning("Kept upload recovery folder %s (%s)", path.name, error)
                    complete = False
                continue
            if not RUN_NAME.fullmatch(path.name):
                continue
            manifest = path / "manifest.json"
            if not manifest.is_file() or manifest.is_symlink():
                continue
            try:
                data = json.loads(manifest.read_text())
            except (ValueError, OSError):
                LOGGER.warning("Could not read rollout manifest %s", path.name)
                complete = False
                continue
            if not isinstance(data, dict) or not isinstance(data.get("written_ticks"), int):
                LOGGER.warning("Invalid rollout manifest %s", path.name)
                complete = False
                continue
            if data.get("status") == "complete" and data["written_ticks"] > 0:
                pending.append(path)
        if not pending:
            return complete
        source_id = rollout_destination(api)
        for path in pending:
            try:
                transfer(path, api, source_id)
            except (RuntimeError, ValueError, OSError, BadZipFile, KeyError, TypeError, requests.RequestException) as error:
                complete = False
                if isinstance(error, requests.RequestException):
                    LOGGER.warning("Kept rollout %s for retry (%s)", path.name, type(error).__name__)
                else:
                    LOGGER.warning("Kept rollout %s for retry (%s)", path.name, error)
        return complete


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--interval", type=int, default=30)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args()
    if args.interval < 1:
        parser.error("--interval must be positive")
    logging.basicConfig(level=logging.INFO, format="[Notion queue] %(message)s")
    stop = Event()
    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, lambda *_: stop.set())
    try:
        api = Notion.from_environment()
    except ValueError as error:
        parser.exit(2, f"{error}\n")
    os.nice(10)
    while not stop.is_set():
        try:
            complete = sweep(args.root.resolve(), api)
        except (RuntimeError, ValueError, OSError, requests.RequestException) as error:
            if args.once:
                raise SystemExit(f"Rollout queue kept on disk: {type(error).__name__}") from None
            # File/object download errors may carry short-lived signed URLs. Leave
            # those out of unattended service messages.
            LOGGER.warning("Notion verification unavailable (%s). Will retry.", type(error).__name__)
        if args.once:
            raise SystemExit(0 if complete else 1)
        stop.wait(args.interval)


if __name__ == "__main__":
    main()
