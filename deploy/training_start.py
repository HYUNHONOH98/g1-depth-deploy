"""Release a paused local MuJoCo simulation after the first policy command."""

import os
from pathlib import Path
from uuid import UUID

from holosoma_inference.policies.depth_distillation import DepthDistillationPolicy

from deploy.trace_policy import RecordedDepthPolicy


class _TrainingStart:
    def run(self):
        self._ready_path = Path("/dev/shm") / f"g1-training-start-{UUID(os.environ['G1_SIM_START_ID'])}"
        super().run()

    def _on_command_sent(self, cmd_q, robot_state_data):
        super()._on_command_sent(cmd_q, robot_state_data)
        if self._ready_path is not None and self.use_policy_action and not self.get_ready_state:
            self._ready_path.touch()
            self._ready_path = None


class TrainingStartPolicy(_TrainingStart, DepthDistillationPolicy):
    pass


class RecordedTrainingStartPolicy(_TrainingStart, RecordedDepthPolicy):
    pass
