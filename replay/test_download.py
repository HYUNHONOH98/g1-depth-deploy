import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

from replay.download import _download_file, _extract_rollout
from replay.notion import notion_page_id


class TestNotionDownload(unittest.TestCase):
    def test_accepts_page_link_and_page_id(self):
        page_id = "053c42c4-f57b-42b5-8f3e-ce76aecbca7a"
        link = f"https://app.notion.com/p/Experiment-{page_id.replace('-', '')}?pvs=204"
        self.assertEqual(notion_page_id(link), page_id)
        self.assertEqual(notion_page_id(page_id), page_id)

    def test_expired_attachment_refreshes_block_and_downloads_without_api_headers(self):
        expired_url = "https://example.test/expired"
        refreshed_url = "https://example.test/rollout.zip"
        old = {"id": "block", "type": "file", "file": {"file": {"url": expired_url}}}
        refreshed = {"type": "file", "file": {"file": {"url": refreshed_url}}}
        api = MagicMock()
        api.request.return_value = refreshed
        expired = MagicMock()
        expired.__enter__.return_value.status_code = 403
        received = MagicMock()
        received.__enter__.return_value.status_code = 200
        received.__enter__.return_value.iter_content.return_value = [b"rollout"]
        with tempfile.TemporaryDirectory() as directory, patch(
            "replay.download.requests.get", side_effect=[expired, received]
        ) as get:
            path = Path(directory) / "rollout.zip"
            _download_file(api, old, path)
            self.assertEqual(path.read_bytes(), b"rollout")
            api.request.assert_called_once_with("GET", "blocks/block")
            self.assertEqual([request.args[0] for request in get.call_args_list], [expired_url, refreshed_url])
            self.assertTrue(all("headers" not in request.kwargs for request in get.call_args_list))

    def test_rejects_an_archive_with_unexpected_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            staging = Path(directory)
            with ZipFile(staging / "rollout.zip", "w") as archive:
                archive.writestr("manifest.json", "{}")
                archive.writestr("../outside.npz", "invalid")
            with self.assertRaises(ValueError):
                _extract_rollout(staging)
            self.assertFalse((staging / "manifest.json").exists())
