"""Verify retention and cleanup without writing to a live Notion workspace."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import requests

from replay import notion_spool

RUN_ID = "20261223T120000Z-1234abcd"


class SpoolTest(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.path = self.root / RUN_ID
        self.path.mkdir()
        self.manifest = {"status": "complete", "written_ticks": 1, "chunks": 1, "run_id": RUN_ID}
        self.manifest_path = self.path / "manifest.json"
        self.manifest_path.write_text(json.dumps(self.manifest))
        self.chunk = self.path / "chunk_000000.npz"
        self.chunk.write_bytes(b"recorded control tick")
        self.archive = self.path / "rollout.zip"
        self.video = self.path / "replay.mp4"
        self.video.write_bytes(b"\x00\x00\x00\x14ftypisom" + b"fake encoded movie")
        self.write_zip()
        self.api = Mock()
        self.api.rollout_attachments.return_value = {"rollout.zip": {"id": "zip"}, "replay.mp4": {"id": "mp4"}}
        self.page = {"id": "page", "url": "https://www.notion.so/page"}
        for key, value in {
            "Trace": Mock(side_effect=lambda path: self.trace(path)),
            "build_artifacts": Mock(return_value=(self.archive, self.video)),
            "publish_page": Mock(return_value=self.page),
            "attachment_bytes": Mock(side_effect=self.remote_bytes),
            "rollout_destination": Mock(return_value="existing-db"),
        }.items():
            patcher = patch.object(notion_spool, key, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def write_zip(self, contents=None):
        with ZipFile(self.archive, "w") as archive:
            archive.write(self.manifest_path, self.manifest_path.name)
            if contents is None:
                archive.write(self.chunk, self.chunk.name)
            else:
                archive.writestr(self.chunk.name, contents)

    def trace(self, path):
        return type("Fixture", (SimpleNamespace,), {"__len__": lambda _: 1})(
            path=path, manifest=json.loads(self.manifest_path.read_text()), chunks=[self.chunk], camera_frames=[])

    def remote_bytes(self, api, block, name):
        yield (self.path / name).read_bytes()

    def test_prunes_only_verified_rollout(self):
        old = self.root / "legacy_logs"
        old.mkdir()
        (old / "info.txt").write_text("Keep unrelated logs")
        notion_spool.sweep(self.root, self.api)
        self.assertFalse(self.path.exists())
        self.assertTrue((old / "info.txt").is_file())
        self.assertFalse(list(self.root.glob(".uploaded-*")))
        self.api.rollout_attachments.assert_called_once_with(self.page["id"])

    def test_offline_or_interrupted_read_keeps_rollout_then_can_resume(self):
        notion_spool.rollout_destination.side_effect = requests.ConnectionError("offline")
        with self.assertRaises(requests.ConnectionError):
            notion_spool.sweep(self.root, self.api)
        self.assertTrue(self.chunk.is_file())
        notion_spool.build_artifacts.assert_not_called()
        notion_spool.rollout_destination.side_effect = None
        notion_spool.attachment_bytes.side_effect = requests.Timeout("connection broke reading Notion")
        notion_spool.sweep(self.root, self.api)
        self.assertTrue(self.chunk.is_file())
        notion_spool.attachment_bytes.side_effect = self.remote_bytes
        notion_spool.sweep(self.root, self.api)
        self.assertFalse(self.path.exists())

    def test_remote_mismatch_keeps_rollout(self):
        notion_spool.attachment_bytes.side_effect = lambda *_: iter([b"truncated or different attachment"])
        notion_spool.sweep(self.root, self.api)
        self.assertTrue(self.chunk.is_file())

    def test_zip_cannot_omit_local_chunk_contents(self):
        self.write_zip(b"a stale archive")
        notion_spool.sweep(self.root, self.api)
        notion_spool.publish_page.assert_not_called()
        self.assertTrue(self.chunk.is_file())

    def test_in_progress_and_unexpected_files_remain(self):
        self.manifest_path.write_text(json.dumps(self.manifest | {"status": "recording"}))
        notion_spool.sweep(self.root, self.api)
        notion_spool.publish_page.assert_not_called()
        self.manifest_path.write_text(json.dumps(self.manifest))
        unexpected = self.path / "keep.txt"
        unexpected.touch()
        notion_spool.sweep(self.root, self.api)
        self.assertTrue(unexpected.exists())
        notion_spool.publish_page.assert_not_called()

    def test_interrupted_local_delete_is_recovered_offline(self):
        self.path.rename(self.root / (notion_spool.TOMBSTONE + RUN_ID))
        notion_spool.sweep(self.root, self.api)
        self.assertFalse(list(self.root.glob(".uploaded-*")))
        notion_spool.rollout_destination.assert_not_called()


if __name__ == "__main__":
    unittest.main()
