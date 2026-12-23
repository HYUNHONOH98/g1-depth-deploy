"""Restore a published trace into a new local rollout folder."""

import re
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit
from zipfile import ZipFile

import requests

from replay.notion import MIB, Notion, notion_page_id
from replay.trace import CAMERA_FILENAME, Trace


def download_rollout(page: str, root: Path) -> Path:
    page_id = notion_page_id(page)
    api = Notion.from_environment()
    attachments = api.rollout_attachments(page_id)
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".notion-", dir=root) as directory:
        staging = Path(directory) / "rollout"
        staging.mkdir()
        for name, block in attachments.items():
            _download_file(api, block, staging / name)
        _extract_rollout(staging)

        trace = Trace(staging)
        manifest = trace.manifest
        if manifest["status"] != "complete" or manifest["written_ticks"] != len(trace) or manifest["chunks"] != len(trace.chunks):
            raise ValueError("The Notion archive is missing finalized rollout data")
        run_id = manifest.get("run_id")
        if not isinstance(run_id, str) or run_id in ("", ".", "..") or Path(run_id).name != run_id:
            raise ValueError("The Notion archive has an invalid run ID")
        with (staging / "replay.mp4").open("rb") as video:
            if video.read(8)[4:] != b"ftyp":
                raise ValueError("The Notion video is not a valid MP4 attachment")

        destination = root / run_id
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(f"Rollout {run_id} already exists in the download directory")
        return staging.rename(destination)


def _download_file(api: Notion, block: dict, path: Path) -> None:
    with path.open("xb") as output:
        for chunk in attachment_bytes(api, block, path.name):
            output.write(chunk)


def attachment_bytes(api: Notion, block: dict, filename: str):
    kind = block["type"]
    for attempt in range(2):
        url = block[kind]["file"]["url"]
        if urlsplit(url).scheme != "https":
            raise ValueError(f"Expected an HTTPS download for {filename}")
        try:
            # Use an independent request. The Notion bearer token stays with the API client.
            with requests.get(url, stream=True, timeout=(10, 120), allow_redirects=False) as response:
                if response.status_code == 200:
                    yield from response.iter_content(chunk_size=MIB)
                    return
                if response.status_code not in (401, 403, 410) or attempt:
                    raise RuntimeError(f"Notion attachment {filename} returned HTTP {response.status_code}")
        except requests.RequestException as error:
            raise RuntimeError(f"Could not download {filename} ({type(error).__name__})") from None
        block = api.request("GET", f"blocks/{block['id']}")



def _extract_rollout(staging: Path) -> None:
    with ZipFile(staging / "rollout.zip") as archive:
        members = archive.infolist()
        names = {item.filename for item in members}
        if len(names) != len(members) or "manifest.json" not in names or any(
            name != "manifest.json" and re.fullmatch(r"chunk_[0-9]{6,}\.npz", name) is None
            and CAMERA_FILENAME.fullmatch(name) is None for name in names
        ):
            raise ValueError("Expected a rollout ZIP with manifest.json, tick chunks, and optional RGB-D frames")
        for item in members:
            with archive.open(item) as source, (staging / item.filename).open("xb") as output:
                shutil.copyfileobj(source, output, length=MIB)
