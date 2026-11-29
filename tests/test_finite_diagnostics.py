import unittest
from types import SimpleNamespace
import torch
from scripts.tools.finite_diagnostics import require_finite, check_reward_state


class FiniteDiagnosticsTests(unittest.TestCase):
    def test_reports_location_without_replacing_invalid_data(self):
        value = torch.tensor([[0., 1.], [float('nan'), float('inf')]])
        with self.assertRaisesRegex(RuntimeError, r'before_step/actions.*\[1, 0\]'):
            require_finite('before_step/actions', value)
        self.assertTrue(torch.isnan(value[1, 0]))
        self.assertTrue(torch.isinf(value[1, 1]))

    def test_identifies_robot_state_phase(self):
        data = SimpleNamespace(joint_pos=torch.zeros(2, 3), joint_vel=torch.zeros(2, 3))
        env = SimpleNamespace(ref_hands=[('robot', [], 0)],
                              scene={'robot': SimpleNamespace(data=data)})
        for name in ('prev_arm_qvel', 'prev_finger_qvel', 'prev_object_lin_vel',
                     'prev_object_ang_vel', 'ref_qpos'):
            setattr(env, name, torch.zeros(2, 3))
        check_reward_state(env, 'before_step')
        data.joint_vel[1, 2] = float('nan')
        with self.assertRaisesRegex(RuntimeError, 'after_step/robot/joint_vel'):
            check_reward_state(env, 'after_step')


if __name__ == '__main__':
    unittest.main()
