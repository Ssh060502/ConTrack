"""Opt-in first-substep PhysX snapshots; no extra simulation steps or writes."""
import json
from pathlib import Path
import numpy as np


class TrainingPhysicsTrace:
    def __init__(self, env, directory, max_substeps=4):
        self.env = env
        self.directory = Path(directory)
        self.original = env.sim.step
        self.limit = max_substeps
        self.count = 0
        self.records = {}
        self.unavailable = {}

    def capture(self, phase):
        arrays = {}
        for name in dict.fromkeys(name for name, _, _ in self.env.ref_hands):
            robot = self.env.scene[name]
            for getter in ('get_dof_positions', 'get_dof_velocities',
                           'get_dof_position_targets', 'get_dof_velocity_targets',
                           'get_dof_actuation_forces'):
                try:
                    value = getattr(robot.root_physx_view, getter)()
                except (AttributeError, RuntimeError, NotImplementedError) as exc:
                    self.unavailable[f'{name}/{getter}'] = str(exc)
                    continue
                arrays[f'{name}/physx/{getter}'] = self.array(value)
            for field in ('joint_pos_target', 'joint_vel_target', 'joint_effort_target',
                          'computed_torque', 'applied_torque'):
                try:
                    arrays[f'{name}/buffered/{field}'] = self.array(getattr(robot.data, field))
                except (AttributeError, RuntimeError, NotImplementedError) as exc:
                    self.unavailable[f'{name}/{field}'] = str(exc)
        arrays['manager_action'] = self.array(self.env.action_manager.action)
        arrays['reference_frame'] = self.array(self.env.frame_idx)
        self.records[f'{self.count:03d}/{phase}'] = arrays
        return arrays

    @staticmethod
    def array(value):
        if hasattr(value, 'detach'):
            value = value.detach().cpu().numpy()
        return np.asarray(value).copy()

    def write(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        flat = {f'{phase}/{key}': value for phase, arrays in self.records.items()
                for key, value in arrays.items()}
        summary = {}
        for key, value in flat.items():
            finite = np.isfinite(value)
            summary[key] = dict(shape=list(value.shape), nonfinite=int((~finite).sum()),
                max_abs_finite=float(np.abs(value[finite]).max()) if finite.any() else None,
                first_invalid_indices=np.argwhere(~finite)[:5].tolist())
        np.savez_compressed(self.directory/'physics_substeps.npz', **flat)
        report = dict(substeps=self.count, fields=summary, unavailable=self.unavailable,
                      note='Direct PhysX DOFs are fresh; target buffers are commands. CPU copies synchronize reads; this diagnostic can change timing.')
        (self.directory/'physics_substeps.json').write_text(json.dumps(report, indent=2))
        print(f'[physics-trace] Saved: {self.directory / "physics_substeps.json"}', flush=True)

    def install(self):
        def step(*args, **kwargs):
            if self.count >= self.limit:
                return self.original(*args, **kwargs)
            self.capture('before')
            result = self.original(*args, **kwargs)
            after = self.capture('after')
            bad = [(key, int((~np.isfinite(value)).sum())) for key, value in after.items()
                   if not np.isfinite(value).all()]
            self.count += 1
            if bad or self.count >= self.limit:
                self.write()
            if bad:
                raise RuntimeError(f'[physics-trace] Non-finite after physics substep {self.count}: {bad}')
            return result
        self.env.sim.step = step

    def close(self):
        self.env.sim.step = self.original
        if self.records:
            self.write()
