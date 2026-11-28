"""Opt-in nested wall timings for a short rollout; never enabled in normal training."""
from contextlib import contextmanager
import time


class PhaseTimer:
    def __init__(self, synchronize=lambda: None, clock=time.perf_counter):
        self.synchronize=synchronize
        self.clock=clock
        self.rows={}
        self.stack=[]
        self.patches=[]
        self.unavailable={}

    @contextmanager
    def measure(self,name):
        self.synchronize()
        start=self.clock()
        frame={'children':0.}
        self.stack.append(frame)
        try:
            yield
        finally:
            self.synchronize()
            elapsed=self.clock()-start
            self.stack.pop()
            row=self.rows.setdefault(name,dict(calls=0,inclusive_s=0.,exclusive_s=0.))
            row['calls']+=1;row['inclusive_s']+=elapsed
            row['exclusive_s']+=max(0.,elapsed-frame['children'])
            if self.stack:self.stack[-1]['children']+=elapsed

    def hook(self,owner,attribute,name):
        try:
            original=getattr(owner,attribute)
            if not callable(original):raise AttributeError('not callable')
            had_instance=attribute in vars(owner)
            old_instance=vars(owner).get(attribute)
            def wrapped(*args,**kwargs):
                with self.measure(name):return original(*args,**kwargs)
            setattr(owner,attribute,wrapped)
            self.patches.append((owner,attribute,had_instance,old_instance))
        except (AttributeError,TypeError) as exc:
            self.unavailable[name]=str(exc)

    def restore(self):
        for owner,attribute,had_instance,old in reversed(self.patches):
            if had_instance:setattr(owner,attribute,old)
            else:delattr(owner,attribute)
        self.patches.clear()

    def report(self):
        return {name:dict(row,mean_ms=1000*row['inclusive_s']/row['calls'])
                for name,row in sorted(self.rows.items(),key=lambda item:-item[1]['exclusive_s'])}


def hook_reward_terms(timer,manager):
    """Wrap already-resolved callables, without rebuilding the reward manager."""
    names=getattr(manager,'active_terms',None)
    configs=getattr(manager,'_term_cfgs',None)
    if names is None or configs is None or len(names)!=len(configs):
        timer.unavailable['rewards.term']='Reward manager name/config mapping unavailable'
        return
    for name,config in zip(names,configs):
        timer.hook(config,'func',f'rewards.term/{name}')


def hook_contact_updates(timer,base):
    for side,keys in getattr(base,'hand_contact_sensor_keys',{}).items():
        for index,key in enumerate(keys):
            sensor=base.scene[key]
            prefix=f'contacts/{side}/{index}'
            timer.hook(sensor,'_update_buffers_impl',prefix+'/update')
            try:view=sensor.contact_physx_view
            except (AttributeError,RuntimeError) as exc:
                timer.unavailable[prefix+'/physx']=str(exc)
                continue
            for getter in ('get_net_contact_forces','get_contact_force_matrix','get_contact_data'):
                timer.hook(view,getter,prefix+'/'+getter)


def profile_rollout(env,actor,raw,reward_env,history_wrapper,steps,warmup,device):
    import torch
    actor.train()  # Match stochastic training actions; base remains frozen/eval.
    obs=env.get_observations()
    def advance():
        nonlocal obs
        actor.update_normalization(obs)
        action=actor.act(obs)
        obs,_,done,_=env.step(action)
        actor.reset(done)
    with torch.inference_mode():
        for _ in range(warmup):advance()
    env.drain_diagnostics()
    synchronize=(lambda:torch.cuda.synchronize(device)) if str(device).startswith('cuda') else (lambda:None)
    timer=PhaseTimer(synchronize)
    base=raw.unwrapped
    hooks=[(env,'step','diagnostics.step'),(reward_env,'step','reward_wrapper.step'),
           (base,'step','base_env.step'),(base.sim,'step','physics.step'),
           (base.sim,'render','sim.render'),(base.scene,'update','scene.update'),
           (base.action_manager,'process_action','actions.process'),
           (base.action_manager,'apply_action','actions.apply'),
           (base.observation_manager,'compute','observations.compute'),
           (base.reward_manager,'compute','rewards.compute'),
           (base.termination_manager,'compute','terminations.compute'),
           (base,'_reset_idx','reset')]
    if history_wrapper is not None:hooks.append((history_wrapper,'step','history.step'))
    try:
        for owner,attribute,name in hooks:timer.hook(owner,attribute,name)
        hook_reward_terms(timer,base.reward_manager)
        hook_contact_updates(timer,base)
        synchronize();start=time.perf_counter()
        with torch.inference_mode():
            for index in range(steps):
                with timer.measure('policy'):
                    actor.update_normalization(obs)
                    action=actor.act(obs)
                obs,_,done,_=env.step(action)
                actor.reset(done)
                print(f'[profile] step={index+1}/{steps}',flush=True)
            with timer.measure('diagnostics.drain'):
                env.drain_diagnostics()
        synchronize();wall=time.perf_counter()-start
        return dict(steps=steps,warmup_steps=warmup,wall_s=wall,
                    instrumented_env_steps_per_s=steps*env.num_envs/wall,
                    phases=timer.report(),unavailable=timer.unavailable,
                    notes=['Diagnostic only: no PPO update and no useful trained checkpoint.',
                           'CUDA synchronized at phase boundaries; this changes overlap and adds overhead.',
                           'Inclusive times are nested; do not sum them. Exclusive = inclusive minus measured children.',
                           'Contact sensors update lazily: the first reward/observation reading them includes sensor update cost.',
                           'If reset has zero calls or is absent, this sample did not measure automatic reset cost.',
                           'A long physics.step includes waiting for GPU; it does not by itself prove GPU contention.',
                           'Use identical settings and comparable external load for throughput comparisons.'])
    finally:timer.restore()
