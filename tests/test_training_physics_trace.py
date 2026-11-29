import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np
from scripts.tools.training_physics_trace import TrainingPhysicsTrace


class TrainingPhysicsTraceTests(unittest.TestCase):
    def make_env(self, invalid):
        positions = np.zeros((2, 3), dtype=np.float32)
        view = SimpleNamespace(get_dof_positions=lambda: positions,
                               get_dof_velocities=lambda: np.zeros_like(positions))
        def step():
            if invalid:
                positions[1, 2] = np.nan
        return SimpleNamespace(sim=SimpleNamespace(step=step), ref_hands=[('robot', [], 0)],
            scene={'robot': SimpleNamespace(root_physx_view=view, data=SimpleNamespace())},
            action_manager=SimpleNamespace(action=np.zeros((2, 3))), frame_idx=np.zeros(2))

    def test_saves_fresh_before_after_and_restores(self):
        env = self.make_env(True)
        original = env.sim.step
        with tempfile.TemporaryDirectory() as directory:
            trace = TrainingPhysicsTrace(env, directory)
            trace.install()
            with self.assertRaisesRegex(RuntimeError, 'physics substep 1'):
                env.sim.step()
            trace.close()
            self.assertIs(env.sim.step, original)
            report = json.loads((Path(directory)/'physics_substeps.json').read_text())
            self.assertEqual(report['fields']['000/before/robot/physx/get_dof_positions']['nonfinite'], 0)
            self.assertEqual(report['fields']['000/after/robot/physx/get_dof_positions']['nonfinite'], 1)
            with np.load(Path(directory)/'physics_substeps.npz') as saved:
                self.assertTrue(np.isnan(saved['000/after/robot/physx/get_dof_positions'][1, 2]))

    def test_trace_limit_does_not_add_steps(self):
        env = self.make_env(False)
        with tempfile.TemporaryDirectory() as directory:
            trace = TrainingPhysicsTrace(env, directory, max_substeps=2)
            trace.install()
            for _ in range(4):
                env.sim.step()
            trace.close()
            self.assertEqual(trace.count, 2)
            self.assertEqual(len(trace.records), 4)


if __name__ == '__main__':
    unittest.main()
