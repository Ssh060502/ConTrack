import unittest
from types import SimpleNamespace
from scripts.tools.rollout_profile import PhaseTimer,profile_rollout


class ProfileTests(unittest.TestCase):
    def test_profile_runs_only_requested_steps_without_optimizer(self):
        import torch
        class Env:
            num_envs=2
            def __init__(self):
                self.unwrapped=self;self.calls=0
                self.sim=SimpleNamespace(step=lambda:None,render=lambda:None)
                self.scene=SimpleNamespace(update=lambda:None)
                self.action_manager=SimpleNamespace(process_action=lambda:None,apply_action=lambda:None)
                self.observation_manager=SimpleNamespace(compute=lambda:None)
                self.reward_manager=SimpleNamespace(compute=lambda:None)
                self.termination_manager=SimpleNamespace(compute=lambda:None)
            def get_observations(self):return torch.zeros(2,3)
            def step(self,actions):
                self.calls+=1;self.sim.step()
                return self.get_observations(),torch.zeros(2),torch.zeros(2,dtype=torch.bool),{}
            def drain_diagnostics(self):return {}
            def _reset_idx(self,ids):pass
        class Actor:
            def train(self):pass
            def update_normalization(self,obs):pass
            def act(self,obs):return torch.zeros(2,2)
            def reset(self,done):pass
        env=Env()
        report=profile_rollout(env,Actor(),env,env,None,steps=3,warmup=2,device='cpu')
        self.assertEqual(env.calls,5)
        self.assertEqual(report['phases']['physics.step']['calls'],3)
        self.assertNotIn('step',vars(env))

    def test_nested_time_not_double_counted(self):
        times=iter([0.,1.,3.,5.])
        timer=PhaseTimer(clock=lambda:next(times))
        with timer.measure('outer'):
            with timer.measure('inner'):pass
        report=timer.report()
        self.assertEqual(report['outer']['inclusive_s'],5.)
        self.assertEqual(report['outer']['exclusive_s'],3.)
        self.assertEqual(report['inner']['exclusive_s'],2.)

    def test_hooks_restore_on_exception_and_preserve_return(self):
        class Owner:
            def method(self,x):
                if x<0:raise ValueError('original error')
                return x+1
        owner=Owner();timer=PhaseTimer()
        timer.hook(owner,'method','method')
        try:
            self.assertEqual(owner.method(2),3)
            with self.assertRaisesRegex(ValueError,'original error'):owner.method(-1)
        finally:timer.restore()
        self.assertNotIn('method',vars(owner))
        self.assertEqual(owner.method(2),3)
        self.assertEqual(timer.report()['method']['calls'],2)
        self.assertEqual(timer.stack,[])


if __name__=='__main__':unittest.main()
