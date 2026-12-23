"""Read and write rollout attachments with the Notion API."""

import os
import shlex
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import unquote, urlsplit
from uuid import UUID
from zoneinfo import ZoneInfo

import numpy as np
import requests

from replay.export import build_artifacts
from replay.telemetry import DEPTH_DELAY, FREQUENCY, Measurements, joint_limit_hits, joint_limits
from replay.trace import Trace

MIB = 1024 * 1024
NOTION_ROOT = "https://api.notion.com/v1"
ROLLOUT_DATABASE = "G1 Rollouts"
ENVIRONMENTS = {"real": "Real deploy", "sim": "Sim2Sim (MuJoCo)"}
ARTIFACTS = {
    "file": ("rollout.zip", "원본 50 Hz 롤아웃 (ZIP)"),
    "video": ("replay.mp4", "롤아웃 리플레이 (MP4)"),
}


def notion_page_id(value: str) -> str:
    try:
        return str(UUID(value.strip()))
    except ValueError:
        path = unquote(urlsplit(value.strip()).path).rstrip("/")
        pattern = r"(?:^|/|-)([a-f0-9]{32}|[a-f0-9]{8}(?:-[a-f0-9]{4}){3}-[a-f0-9]{12})$"
        match = re.search(pattern, path, re.IGNORECASE)
        if match is None:
            raise ValueError("Use a Notion page link or page ID") from None
        return str(UUID(match[1]))


class Notion:
    def __init__(self, token: str):
        self._http = requests.Session()
        self._http.headers.update({"Authorization": f"Bearer {token}", "Notion-Version": "2025-09-03"})

    @classmethod
    def from_environment(cls):
        token = os.environ.get("NOTION_TOKEN")
        if not token:
            raise ValueError("Set NOTION_TOKEN for an integration connected to the rollout pages")
        return cls(token)

    def request(self, method: str, endpoint: str, **values) -> dict:
        for attempt in range(4):
            response = self._http.request(method, f"{NOTION_ROOT}/{endpoint}", timeout=(10, 120),
                                          allow_redirects=False, **values)
            if response.status_code != 429 or attempt == 3:
                break
            time.sleep(float(response.headers.get("Retry-After", "1")))
        if not 200 <= response.status_code < 300:
            try:
                detail = response.json().get("message", response.reason)
            except ValueError:
                detail = response.reason
            raise RuntimeError(f"Notion API {response.status_code} on {method} {endpoint}: {detail}")
        return response.json()

    def children(self, block_id: str):
        params = {"page_size": 100}
        while True:
            page = self.request("GET", f"blocks/{block_id}/children", params=params)
            yield from page["results"]
            if not page["has_more"]:
                return
            params["start_cursor"] = page["next_cursor"]

    def rollout_data_source(self, page_id: str) -> str:
        databases = [
            block["id"] for block in self.children(page_id)
            if block["type"] == "child_database" and block["child_database"]["title"] == ROLLOUT_DATABASE
        ]
        if len(databases) != 1:
            raise ValueError(f"Expected one {ROLLOUT_DATABASE} database inside the Experiment logs page")
        database = self.request("GET", f"databases/{databases[0]}")
        sources = database["data_sources"]
        if len(sources) != 1:
            raise ValueError(f"Expected one data source in the {ROLLOUT_DATABASE} database")
        return sources[0]["id"]

    def find_rollout(self, source_id: str, run_id: str) -> dict | None:
        result = self.request("POST", f"data_sources/{source_id}/query", json={
            "filter": {"property": "Run ID", "rich_text": {"equals": run_id}},
            "page_size": 2,
        })
        rows = result["results"]
        if len(rows) > 1 or result["has_more"]:
            raise ValueError(f"Found more than one database row for rollout {run_id}")
        return rows[0] if rows else None

    def rollout_attachments(self, page_id: str) -> dict:
        attachments = {}
        for block in self.children(page_id):
            kind = block["type"]
            if kind not in ARTIFACTS or block[kind].get("type") != "file":
                continue
            filename, caption = ARTIFACTS[kind]
            data = block[kind]
            name = data.get("name") or unquote(urlsplit(data["file"]["url"]).path.rsplit("/", 1)[-1])
            label = "".join(part["plain_text"] for part in data.get("caption", []))
            if name == filename or label == caption:
                if filename in attachments:
                    raise ValueError(f"Found more than one {filename} on Notion page {page_id}")
                attachments[filename] = block
        missing = [filename for filename, _ in ARTIFACTS.values() if filename not in attachments]
        if missing:
            raise ValueError(f"Missing {', '.join(missing)}. Use the link to one rollout's Notion child page.")
        return attachments

    def upload(self, path: Path, media_type: str) -> str:
        size = path.stat().st_size
        info = {"filename": path.name, "content_type": media_type}
        multipart = size > 20 * MIB
        if multipart:
            part_size = 10 * MIB
            info.update(mode="multi_part", number_of_parts=(size + part_size - 1) // part_size)
        item = self.request("POST", "file_uploads", json=info)
        upload_id = item["id"]
        endpoint = f"file_uploads/{upload_id}"
        with path.open("rb") as stream:
            if multipart:
                for number in range(1, info["number_of_parts"] + 1):
                    chunk = stream.read(part_size)
                    self.request("POST", f"{endpoint}/send", data={"part_number": str(number)},
                                 files={"file": (path.name, chunk, media_type)})
                item = self.request("POST", f"{endpoint}/complete")
            else:
                item = self.request("POST", f"{endpoint}/send", files={"file": (path.name, stream.read(), media_type)})
        if item["status"] != "uploaded":
            raise RuntimeError(f"Notion did not complete the upload of {path.name}: {item['status']}")
        return upload_id


def publish(trace: Trace, *, api: Notion | None = None, source_id: str | None = None) -> str:
    return publish_page(trace, api=api, source_id=source_id)["url"]


def rollout_destination(api: Notion):
    page_id = os.environ.get("G1_NOTION_PAGE_ID")
    if not page_id:
        raise ValueError("Set G1_NOTION_PAGE_ID to the Experiment logs page ID")
    parent = notion_page_id(page_id)
    page = api.request("GET", f"pages/{parent}")
    if page.get("archived") or page.get("in_trash"):
        raise ValueError("Experiment logs is archived")
    return api.rollout_data_source(parent)


def publish_page(trace: Trace, *, api: Notion | None = None, source_id: str | None = None) -> dict:
    if api is None:
        api = Notion.from_environment()
    manifest = trace.manifest
    if source_id is None:
        source_id = rollout_destination(api)
    run_id = manifest["run_id"]
    environment = ENVIRONMENTS.get(manifest["source"])
    if environment is None:
        raise ValueError(f"Unknown rollout environment: {manifest['source']}")
    existing = api.find_rollout(source_id, run_id)
    if existing is not None:
        if existing.get("archived") or existing.get("in_trash"):
            raise ValueError(f"Notion rollout {run_id} is archived")
        api.rollout_attachments(existing["id"])
        return existing

    diagnostics = Measurements(trace)
    summary, tables = _report(trace, diagnostics)
    archive, video = build_artifacts(trace, diagnostics)
    archive_id = api.upload(archive, "application/zip")
    video_id = api.upload(video, "video/mp4")
    children = [
        *summary,
        _attachment("video", video_id),
        _attachment("file", archive_id),
        *_replay_instructions(run_id),
        *tables,
    ]
    page = api.request("POST", "pages", json={
        "parent": {"type": "data_source_id", "data_source_id": source_id},
        "properties": {
            "Rollout": {"title": _text(_title(manifest))},
            "Environment": {"select": {"name": environment}},
            "Recorded at": {"date": {"start": _started_at(manifest).isoformat(timespec="seconds")}},
            "Run ID": {"rich_text": _text(run_id)},
        },
        "children": children,
    })
    api.rollout_attachments(page["id"])
    return page


def _replay_instructions(run_id: str) -> list:
    directory = shlex.quote(f"./rollouts/notion/{run_id}")
    commands = (
        "read -r -p '이 Notion 롤아웃의 페이지 링크: ' ROLLOUT_PAGE\n"
        "bash scripts/replay.sh --download \"$ROLLOUT_PAGE\" ./rollouts/notion\n"
        f"bash scripts/replay.sh {directory}"
    )
    return [
        _text_block("heading_3", "Viser에서 재생"),
        _text_block("paragraph", "저장소 루트에서 실행합니다. 처음 내려받을 때는 .notion.env에 "
                    "이 기록을 읽을 수 있는 NOTION_TOKEN을 설정합니다."),
        {"type": "code", "code": {"language": "bash", "rich_text": _text(commands)}},
        _text_block("paragraph", "브라우저에서 http://127.0.0.1:8080을 열고 Play를 누릅니다. "
                    "아래 Joint limits에서 관절 위치·속도와 한계선을 확인할 수 있습니다."),
    ]


def _report(trace: Trace, diagnostics: Measurements) -> tuple[list, list]:
    def sampled(values, indices):
        finite = values[indices]
        return finite[np.isfinite(finite)]

    delays = {
        name: sampled(values, diagnostics.depth_frames if name in DEPTH_DELAY[:3] else slice(None))
        for name, values in (diagnostics.control_delay | diagnostics.depth_delay | diagnostics.inference_delay).items()
    }
    rates = {
        name: sampled(values, diagnostics.depth_frames if name == FREQUENCY[-1] else slice(None))
        for name, values in diagnostics.frequency.items()
    }
    delay_stats = {name: _quantiles(values, (50, 95, 100)) for name, values in delays.items()}
    rate_stats = {name: _quantiles(values, (50, 0, 100)) for name, values in rates.items()}

    limit_source, limits = joint_limits(trace)
    pos_hits, vel_hits = joint_limit_hits(diagnostics.q, diagnostics.dq, limits)
    joint_rows = []
    for index, (joint, (lo, hi, speed)) in enumerate(zip(trace.joints, limits, strict=True)):
        q = sampled(diagnostics.q[:, index], slice(None))
        dq = sampled(diagnostics.dq[:, index], slice(None))
        measured_q = f"{q.min():.3f} ~ {q.max():.3f}" if q.size else "—"
        measured_speed = f"{np.abs(dq).max():.3f}" if dq.size else "—"
        position_limit = np.isfinite([lo, hi]).all()
        velocity_limit = np.isfinite(speed)
        joint_rows.append((
            joint,
            measured_q, f"{lo:.3f} ~ {hi:.3f}" if position_limit else "—",
            measured_speed, f"{speed:.3f}" if velocity_limit else "—",
            str(pos_hits[:, index].sum()) if q.size and position_limit else "—",
            str(vel_hits[:, index].sum()) if dq.size and velocity_limit else "—",
        ))

    hz = _reading(rate_stats[FREQUENCY[0]][0], " Hz")
    send = _reading(delay_stats["Tick → SDK"][1], " ms")
    written, dropped = trace.manifest["written_ticks"], trace.manifest["dropped_ticks"]
    summary = [
        _text_block("bulleted_list_item", f"제어 주파수 중앙값 {hz} · 틱→SDK 지연 P95 {send} · {written:,}틱 기록, {dropped:,}틱 누락."),
        _text_block("bulleted_list_item",
                    f"URDF 한계 초과 관절은 위치 {pos_hits.any(axis=0).sum()}개, 속도 {vel_hits.any(axis=0).sum()}개."),
    ]
    details = [
        _text_block("heading_3", "단계별 지연 (ms)"),
        _table(("구간", "P50", "P95", "최대", "표본 수"),
               ((name, *map(_reading, stats), str(delays[name].size)) for name, stats in delay_stats.items())),
        _text_block("heading_3", "실행 주파수 (Hz)"),
        _table(("항목", "P50", "최소", "최대", "표본 수"),
               ((name, *map(_reading, stats), str(rates[name].size)) for name, stats in rate_stats.items())),
        _text_block("paragraph", "Depth 수신·전처리·SHM 쓰기와 갱신 주파수는 카메라 프레임당 한 표본을 집계합니다."),
        _text_block("heading_3", "관절 위치·속도와 한계"),
        _table(("관절", "측정 q (rad)", "q 한계 (rad)", "최대 |dq| (rad/s)", "|dq| 한계 (rad/s)", "q 초과 틱", "dq 초과 틱"),
               joint_rows),
        _text_block("paragraph", f"한계 기준은 {limit_source}입니다. 측정 또는 비교에 필요한 값이 없는 항목은 —로 표시합니다."),
    ]
    return summary, details


def _quantiles(values, percentiles):
    return np.percentile(values, percentiles) if values.size else (np.nan,) * len(percentiles)


def _reading(value, unit=""):
    return f"{value:.2f}{unit}" if np.isfinite(value) else "—"


def _text_block(kind, content):
    return {"type": kind, kind: {"rich_text": _text(content)}}


def _table(headers, rows):
    children = [
        {"type": "table_row", "table_row": {"cells": [_text(value) for value in row]}}
        for row in (headers, *rows)
    ]
    return {"type": "table", "table": {"table_width": len(headers), "has_column_header": True, "children": children}}


def _started_at(manifest: dict) -> datetime:
    started = datetime.fromtimestamp(manifest["started_unix_ns"] // 1_000_000_000, tz=timezone.utc)
    return started.astimezone(ZoneInfo("Asia/Seoul"))


def _title(manifest: dict) -> str:
    journal_date = _started_at(manifest) - timedelta(hours=9)
    source = "MuJoCo" if manifest["source"] == "sim" else "Real"
    return f"{journal_date:%y%m%d} {source} · {manifest['run_id']}"


def _text(text: str) -> list:
    return [{"type": "text", "text": {"content": text}}]


def _attachment(block_type: str, upload_id: str) -> dict:
    return {"type": block_type, block_type: {
        "type": "file_upload", "file_upload": {"id": upload_id}, "caption": _text(ARTIFACTS[block_type][1]),
    }}
