import json
import os
import signal
import tempfile
import unittest
from pathlib import Path

import numpy as np

from deploy.recording import RolloutWriter


class TestRecording(unittest.TestCase):
    def test_idle_ticks_keep_alignment_and_close_flushes_partial_chunk(self):
        with tempfile.TemporaryDirectory() as directory:
            dtype = np.dtype([("tick_index", "i8"), ("inference_ran", "?"), ("student_in_obs", "f4", (1, 2))])
            writer = RolloutWriter(Path(directory), {"source": "sim"}, dtype, run_id="test", chunk_rows=2,
                                   inference_fields=("student_in_obs",))
            for index in range(3):
                row = writer.reserve()
                row["tick_index"], row["inference_ran"] = index, index == 1
                row["student_in_obs"] = [[10.0, 20.0]]
                writer.commit()
            writer.close()

            with np.load(writer.path / "chunk_000000.npz", allow_pickle=False) as chunk:
                np.testing.assert_array_equal(chunk["tick_index"], [0, 1])
                np.testing.assert_array_equal(chunk["inference_ran"], [False, True])
                self.assertTrue(np.isnan(chunk["student_in_obs"][0]).all())
                np.testing.assert_array_equal(chunk["student_in_obs"][1], [[10.0, 20.0]])
            with np.load(writer.path / "chunk_000001.npz", allow_pickle=False) as chunk:
                np.testing.assert_array_equal(chunk["tick_index"], [2])
            manifest = json.loads((writer.path / "manifest.json").read_text())
            self.assertEqual((manifest["run_id"], manifest["status"], manifest["written_ticks"]), ("test", "complete", 3))

    def test_full_buffer_drops_a_tick_while_the_disk_process_is_paused(self):
        with tempfile.TemporaryDirectory() as directory:
            dtype = np.dtype([("tick_index", "i8")])
            writer = RolloutWriter(Path(directory), {"source": "sim"}, dtype, queue_rows=1)
            pid = writer._worker.pid
            os.kill(pid, signal.SIGSTOP)
            try:
                os.waitpid(pid, os.WUNTRACED)
                row = writer.reserve()
                row["tick_index"] = -1
                writer.discard(deadline=True)
                row = writer.reserve()
                row["tick_index"] = 0
                writer.commit()
                self.assertIsNone(writer.reserve())
            finally:
                os.kill(pid, signal.SIGCONT)
                writer.close()
            manifest = json.loads((writer.path / "manifest.json").read_text())
            self.assertEqual((manifest["written_ticks"], manifest["dropped_ticks"], manifest["deadline_dropped_ticks"]),
                             (1, 2, 1))
