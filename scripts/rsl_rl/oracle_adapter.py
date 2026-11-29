"""Train/evaluate a frozen-base oracle adapter; run inside env_isaaclab."""
from __future__ import annotations
import argparse
import copy
from datetime import datetime
import json
import math
import os
from pathlib import Path
import sys
import traceback
import uuid
import yaml
import importlib

repo = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(repo))
sys.path.insert(0, str(repo / "source" / "ConTrack"))
from isaaclab.app import AppLauncher
from scripts.tools.adaptation_profiles import robot_profile, action_indices

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--tool", choices=("mug", "waterbottle", "hammer", "fryingpan", "flashlight", "cylinder"), default="mug")
parser.add_argument("--robot", choices=("rby1a", "crx"), default="rby1a")
parser.add_argument('--context-source',choices=('oracle','state','random-history','history'),default='oracle')
parser.add_argument('--history-checkpoint',help='Frozen history_best.pt; required with --context-source history')
parser.add_argument('--encoder-seed',type=int,default=123,help='Isolated initialization seed for random-history')
parser.add_argument('--context-dim',type=int,default=64,help='State-only zero padding; match the history latent dimension')
parser.add_argument('--profile-steps',type=int,default=0,help='Diagnostic only: sample this many steps, print phase timings, no PPO training')
parser.add_argument('--profile-warmup',type=int,default=4)
parser.add_argument("--mode", choices=("train", "evaluate"), default="train")
parser.add_argument("--session", default=None)
parser.add_argument("--base_checkpoint", default=None)
parser.add_argument("--data", default=None, help="Defaults to reference_path from session params/env.yaml")
parser.add_argument("--conditions", default=None)
parser.add_argument("--oracle-mass-scale", type=float, help="Evaluation ablation: override ONLY network mass input, relative to nominal; simulator mass unchanged")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--max_iterations", type=int, default=1000)
parser.add_argument("--save_interval", type=int, default=100)
parser.add_argument("--rollout_steps", type=int, default=32)
parser.add_argument("--correction_scale", type=float, default=None)
parser.add_argument("--objective", choices=("task-only", "inherit"), default=None,
                    help="task-only fixes actor task weight to 1; inherit retains original CMDP settings")
parser.add_argument("--policy", choices=("adapter", "base", "zero"), default="adapter")
parser.add_argument("--adapter_checkpoint", default=None, help="Resume training or evaluate this adapter checkpoint")
parser.add_argument("--episodes", type=int, default=10)
parser.add_argument("--video", action="store_true")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--logger", choices=("wandb", "tensorboard"), default="wandb")
parser.add_argument("--project", default="ConTrack-adapter")
parser.add_argument("--output_root", default="logs/oracle_adapter")
parser.add_argument("--output-dir", help="Exact new output directory; must not already exist")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.profile_steps < 0 or args.profile_warmup < 0:
    parser.error('Profile steps/warmup must be nonnegative')
if args.profile_steps and (args.mode!='train' or args.policy!='adapter' or args.video):
    parser.error('Profiling requires train/adapter without video; no PPO updates will be made')

profiles = {
    "mug": ("sharpa_mug_sweep/grab-s4_mug_pass_1-rby1a_sharpa-2026_10_14-03_57_03-sharpa_mug_sweep_trial", "model_1500.pt"),
    "waterbottle": ("sharpa_waterbottle_baseline/grab-s1_waterbottle_offhand_1-rby1a_sharpa-24_504-2026_11_16-12_27_58", "model_1999.pt"),
}
if args.robot == 'crx':
    profiles = {
        'hammer': ('sharpa_crx_hammer_baseline/grab-s1_hammer_use_1-crx_sharpa-slow3-cal1122-2026_11_24-14_17_44_cal1122_env8000','model_1999.pt'),
        'mug': ('sharpa_crx_mug_baseline/grab-s4_mug_pass_1-crx_sharpa-slow3-cal1122-2026_11_24-16_25_46_cal1122_env8000','model_1999.pt'),
    }
if args.tool not in profiles and not args.session:
    parser.error('This robot/tool needs an explicit --session')
default_session, default_model = profiles.get(args.tool, ('', 'model_1999.pt'))
session = Path(args.session).expanduser().resolve() if args.session else repo / "logs/rsl_rl" / default_session
base_checkpoint = Path(args.base_checkpoint).expanduser().resolve() if args.base_checkpoint else session / default_model
if args.data:
    data = Path(args.data).expanduser().resolve()
else:
    try:
        # Isaac's YAML contains Python tags; read scalar paths without object construction.
        cfg_data = yaml.load((session/"params/env.yaml").read_text(), Loader=yaml.BaseLoader)
        data = Path(cfg_data["reference_path"]).expanduser().resolve()
    except (OSError, KeyError, TypeError, yaml.YAMLError) as exc:
        parser.error(f"Cannot read reference_path from session: {exc}; specify --data")
args.conditions = args.conditions or ("1:2,6:2,1:1" if args.robot=='crx' else
                                     "1:2,3:2" if args.tool=="waterbottle" else "1:2,3:2,6:2,1:0.7,1:0.2")
if args.correction_scale is None:
    args.correction_scale = .1 if args.tool=="waterbottle" or args.robot=='crx' else .5
args.objective = args.objective or ("task-only" if args.tool=="waterbottle" or args.robot=='crx' else "inherit")
for path in (session/"params/agent.yaml", base_checkpoint, data):
    if not path.is_file():
        parser.error(f"Required file missing: {path}")
if min(args.num_envs, args.max_iterations, args.save_interval, args.rollout_steps, args.episodes) <= 0:
    parser.error("Environment/iteration/episode counts must be positive")
if args.mode == "train" and (args.policy != "adapter" or args.video):
    parser.error("Train uses --policy adapter without --video")
if args.mode == "evaluate" and args.num_envs != 1:
    parser.error("Evaluation requires --num_envs 1 and exactly one condition")
if args.mode == "evaluate" and args.policy == "adapter" and not args.adapter_checkpoint:
    parser.error("Use --adapter_checkpoint, or --policy base/zero for initial checks")
if args.policy in ("base", "zero") and args.adapter_checkpoint:
    parser.error("base/zero checks must not load an adapter checkpoint")
if args.oracle_mass_scale is not None and (args.mode != 'evaluate' or args.policy != 'adapter'):
    parser.error('--oracle-mass-scale is only for adapter evaluation')
if args.oracle_mass_scale is not None and (not math.isfinite(args.oracle_mass_scale) or args.oracle_mass_scale<=0):
    parser.error('--oracle-mass-scale must be finite and positive')
if args.context_source in ('history','random-history') and not args.history_checkpoint:
    parser.error('History modes require --history-checkpoint (architecture, schema and train-only normalization)')
if args.context_source in ('oracle','state') and args.history_checkpoint:
    parser.error('--history-checkpoint requires a history context source')
if args.context_source != 'oracle' and args.oracle_mass_scale is not None:
    parser.error('Only oracle control consumes oracle parameter inputs')
if args.encoder_seed < 0 or args.context_dim <= 0:
    parser.error('Encoder seed must be nonnegative and context dimension positive')
profile = robot_profile(args.robot)
os.environ[profile['data_env']] = str(data)
# Establish the original nominal mass before per-environment scaling. Do not let
# shell variables silently change both the nominal mass and the scale labels.
os.environ.pop("CONTRACK_SHARPA_OBJECT_MASS_SCALE", None)
os.environ.pop("CONTRACK_SHARPA_OBJECT_FRICTION", None)
args.enable_cameras = bool(args.video)
launcher = AppLauncher(args)

import gymnasium as gym
import torch
from isaaclab_tasks.utils import parse_env_cfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
import isaaclab_tasks
import ConTrack.tasks
mdp = importlib.import_module(profile['mdp'])
from rsl_rl_contrack.env.cons_mimic_reward_wrapper import ConsMimicRewardWrapper
from rsl_rl_contrack.env.oracle_physics import parse_conditions, configure_physics, OracleContextWrapper, override_mass_context
from rsl_rl_contrack.env.oracle_diagnostics import OracleDiagnosticsWrapper
from rsl_rl_contrack.modules.oracle_adapter import OracleAdapterActorCritic, frozen_digest
from rsl_rl_contrack.runners import on_policy_runner as runner_module
from rsl_rl_contrack.utils import resolve_obs_groups
from scripts.tools.trajectory_collection import diagnostic_pose_term, collect


def never_pose_break(env):
    return torch.zeros(env.num_envs, device=env.device, dtype=torch.bool)


class AdapterRunner(runner_module.OnPolicyRunner):
    def log(self, locs, *args, **kwargs):
        super().log(locs, *args, **kwargs)
        values = self.env.drain_diagnostics()
        for key, value in values.items():
            self.writer.add_scalar(key, value, locs["it"])
        with (Path(self.log_dir)/"diagnostics.jsonl").open("a") as f:
            f.write(json.dumps({"iteration": locs["it"], **values,
                                "cmdp_task_weight": locs["loss_dict"]["cmdp/task_weight"]})+"\n")

    def save(self, path, infos=None):
        if self.history_wrapper is not None:
            self.history_wrapper.verify_frozen()
        if frozen_digest(self.alg.policy.base) != self.adapter_info["frozen_base_digest"]:
            raise RuntimeError("Frozen base changed before checkpoint save")
        return super().save(path, infos=infos or {"oracle_adapter":self.adapter_info})


def main():
    conditions = parse_conditions(args.conditions)
    if args.mode == "evaluate" and len(conditions) != 1:
        raise ValueError("Evaluate one condition at a time")
    task = profile['task']
    device = args.device or "cuda:0"
    cfg = parse_env_cfg(task, device=device, num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.events.reset_to_demo.func = mdp.reset_reference_episode_first_frame
    cfg.threshold_curriculum_enabled = False
    cfg.terminations.pose_break.func = (diagnostic_pose_term(mdp.obj_pose_exceeded, "log-only")
                                      if args.mode == "evaluate" else never_pose_break)
    # Original self-collisions retained; no warm-up or discarded first episode.
    raw = gym.make(task, cfg=cfg, render_mode="rgb_array" if args.video else None)
    try:
        original_cfg = yaml.safe_load((session/"params/agent.yaml").read_text())
        wrapped = RslRlVecEnvWrapper(raw, clip_actions=original_cfg.get("clip_actions"))
        context, physics = configure_physics(raw.unwrapped, conditions)
        if args.oracle_mass_scale is not None:
            context = override_mass_context(context, physics, args.oracle_mass_scale)
        reward_env = ConsMimicRewardWrapper(wrapped, raw.unwrapped)
        history_wrapper = None
        context_key = 'oracle'
        if args.context_source in ('history','random-history'):
            from rsl_rl_contrack.env.history_context import HistoryContextWrapper
            history_wrapper = HistoryContextWrapper(reward_env,args.history_checkpoint,args.robot,args.tool,data,
                random_seed=args.encoder_seed if args.context_source=='random-history' else None)
            env = history_wrapper
            context_key = 'history'
        elif args.context_source == 'state':
            from rsl_rl_contrack.env.history_context import StateOnlyContextWrapper
            env = StateOnlyContextWrapper(reward_env,args.context_dim)
            context_key = 'history'
        else:
            env = OracleContextWrapper(reward_env, context)
        if args.mode == "train":
            names = [raw.unwrapped.scene[name].joint_names[int(j)]
                     for name, ids, _ in raw.unwrapped.ref_hands for j in ids]
            arms, fingers = action_indices(names)
            if len(names) != env.num_actions or not arms or not fingers:
                raise ValueError("Cannot determine arm/finger action mapping")
            env = OracleDiagnosticsWrapper(env, conditions, physics["condition_id"], arms, fingers)
        env.reset()
        obs = env.get_observations()
        base_groups = resolve_obs_groups(obs, copy.deepcopy(original_cfg.get("obs_groups") or {}), ["critic"])
        policy_cfg = copy.deepcopy(original_cfg["policy"])
        if policy_cfg.pop("class_name") != "ActorCritic":
            raise ValueError("Prototype supports feed-forward ActorCritic checkpoints only")
        config = copy.deepcopy(original_cfg)
        config.update(device=device, seed=args.seed, logger=args.logger, wandb_project=args.project,
                      num_steps_per_env=args.rollout_steps, save_interval=args.save_interval,
                      max_iterations=args.max_iterations)
        config["obs_groups"] = {key: list(base_groups[key])+[context_key] for key in ("policy", "critic")}
        config["policy"] = dict(class_name="OracleAdapterActorCritic", base_checkpoint=str(base_checkpoint),
                                base_policy_cfg=policy_cfg, base_obs_groups=base_groups,
                                correction_scale=args.correction_scale, actor_obs_normalization=True,
                                critic_obs_normalization=True, actor_hidden_dims=[128,128],
                                critic_hidden_dims=[128,128], activation="elu", init_noise_std=.05)
        config["algorithm"].update(num_mini_batches=4, num_learning_epochs=5, learning_rate=3e-4,
                                   entropy_coef=.001)
        if args.objective == "task-only":
            config["algorithm"].update(task_only=True, cmdp_warmup_iters=0)
        if config["algorithm"].get("rnd_cfg") or config["algorithm"].get("symmetry_cfg"):
            raise ValueError("RND/symmetry are not supported in this adapter prototype")
        saved = None
        if args.adapter_checkpoint:
            saved = torch.load(args.adapter_checkpoint, map_location="cpu", weights_only=False)
            run = saved.get("infos", {}).get("oracle_adapter") if isinstance(saved.get("infos"), dict) else None
            if run is None:
                raise ValueError("Not an oracle-adapter checkpoint")
            if run['metadata'].get('context_source','oracle') != args.context_source:
                raise ValueError('Adapter context source differs (oracle vs history); retrain the residual MLP')
            if history_wrapper is not None and run['metadata'].get('history_encoder_digest') != history_wrapper.encoder_digest:
                raise ValueError('History encoder differs from the adapter training encoder')
            if args.context_source == 'state' and run['metadata'].get('context_dim',64) != args.context_dim:
                raise ValueError('State-only context dimension differs from training')
            if run['metadata'].get('task',task) != task:
                raise ValueError('Adapter checkpoint belongs to a different robot/task')
            if Path(run["metadata"]["reference_path"]).name != data.name:
                raise ValueError("Adapter reference_path differs from this tool/data; do not load a mug adapter for waterbottle")
            for key in ("policy", "obs_groups", "algorithm"):
                config[key] = copy.deepcopy(run["runner_config"][key])
            # The frozen base is embedded in adapter checkpoints, but the original
            # file is still checked during construction for architecture validation.
            config["policy"]["base_checkpoint"] = str(base_checkpoint)
        directory = (Path(args.output_dir).expanduser().resolve() if args.output_dir else
                     Path(args.output_root).expanduser().resolve() / (
                         f"{('crx_' if args.robot=='crx' else '')}{args.tool}_{args.mode}_{args.policy}_{(args.context_source+'_' if args.context_source!='oracle' else '')}{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"))
        directory.mkdir(parents=True)
        cfg.log_dir = str(directory)
        config["wandb_run_name"] = directory.name
        config["experiment_name"] = f"oracle_adapter_{args.tool}"
        pristine = copy.deepcopy(config)
        (directory/"runner_config.json").write_text(json.dumps(pristine, indent=2))
        metadata = {"tool":args.tool, "robot":args.robot, "base_checkpoint":str(base_checkpoint), "reference_path":str(data),
                    'context_source':args.context_source,'history_checkpoint':args.history_checkpoint,
                    'history_encoder_digest':history_wrapper.encoder_digest if history_wrapper is not None else None,
                    'encoder_initialization':'random' if args.context_source=='random-history' else 'pretrained' if history_wrapper is not None else None,
                    'encoder_seed':args.encoder_seed if args.context_source=='random-history' else None,
                    'context_dim':int(env.get_observations()[context_key].shape[-1]),
                    'history_cold_start':'zero latent until first completed transition' if history_wrapper is not None else None,
                    "seed":args.seed, "mode":args.mode, "evaluation_policy":args.policy,
                    "conditions":conditions, "reset":"reference frame 0, no curriculum, pose log-only",
                    "reward":"original task/style/penalty terms, unchanged", "robot_self_collisions":True,
                    "physics_assignment":"fixed per parallel environment",
                    "checkpoint":str(args.adapter_checkpoint or base_checkpoint), "task":task,
                    "oracle_mass_scale_override":args.oracle_mass_scale,
                    "oracle_input_mass_kg":context[:,0].exp().cpu().tolist() if args.context_source=='oracle' else None,
                    "pose_break_mode":"log-only",
                    "actor_objective":"task-only" if config["algorithm"].get("task_only",False) else "inherited CMDP",
                    "correction_scale":config["policy"]["correction_scale"]}
        (directory/"run_metadata.json").write_text(json.dumps(metadata, indent=2))
        (directory/"physics.json").write_text(json.dumps(physics, indent=2))
        if history_wrapper is not None:
            effective = dict(history_wrapper.saved)
            effective['model_state_dict'] = {k:v.detach().cpu().clone() for k,v in history_wrapper.model.state_dict().items()}
            effective['control_initialization'] = dict(source=args.context_source,seed=metadata['encoder_seed'],
                                                       digest=history_wrapper.encoder_digest)
            torch.save(effective,directory/'history_encoder_used.pt')
        runner_module.OracleAdapterActorCritic = OracleAdapterActorCritic
        runner = AdapterRunner(env, config, log_dir=str(directory) if args.mode=="train" else None, device=device)
        runner.history_wrapper = history_wrapper
        actor = runner.alg.policy
        if args.mode == "train":
            env.policy = actor
        source_digest = frozen_digest(actor.base)
        # Only trainable parameters are in optimizer groups, including on resume.
        runner.alg.optimizer = torch.optim.Adam(
            [p for p in actor.parameters() if p.requires_grad], lr=runner.alg.learning_rate)
        if args.adapter_checkpoint:
            runner.load(args.adapter_checkpoint, load_optimizer=args.mode=="train", map_location=device)
            if frozen_digest(actor.base) != source_digest:
                raise ValueError("Adapter checkpoint frozen base differs from the supplied original checkpoint")
        else:
            actor.eval()
            with torch.inference_mode():
                # Compare means before final inference clipping. A pretrained
                # base mean can exceed [-1,1]; the environment clips both paths.
                torch.testing.assert_close(actor.mean_action(obs), actor.base.act_inference(obs), rtol=0, atol=0)
            print("[adapter] Zero-initialized adapter mean exactly matches frozen base inference.", flush=True)
        before = frozen_digest(actor.base)
        runner.adapter_info = {"runner_config":pristine, "metadata":metadata, "frozen_base_digest":before}
        print(f"[adapter] Trainable parameters: {sum(p.numel() for p in actor.parameters() if p.requires_grad)}", flush=True)
        print(f"[adapter] Outputs: {directory}", flush=True)
        physics_trace = None
        if os.environ.get('CONTRACK_TRACE_PHYSICS') == '1':
            from scripts.tools.training_physics_trace import TrainingPhysicsTrace
            physics_trace = TrainingPhysicsTrace(raw.unwrapped, directory/'physics_trace')
            physics_trace.install()
        if args.profile_steps:
            from scripts.tools.rollout_profile import profile_rollout
            result=profile_rollout(env,actor,raw,reward_env,history_wrapper,
                                   args.profile_steps,args.profile_warmup,device)
            result.update(num_envs=args.num_envs,context_source=args.context_source,
                          torch_threads=torch.get_num_threads(),device=str(device))
            (directory/'rollout_profile.json').write_text(json.dumps(result,indent=2))
            metadata['diagnostic_rollout_profile']=True
            (directory/'run_metadata.json').write_text(json.dumps(metadata,indent=2))
            for name,row in result['phases'].items():
                print(f"[profile] {name}: calls={row['calls']} inclusive={row['inclusive_s']:.3f}s "
                      f"exclusive={row['exclusive_s']:.3f}s mean={row['mean_ms']:.2f}ms",flush=True)
            if runner.writer is not None:
                runner.writer.flush();runner.writer.close()
            if args.logger=='wandb':
                import wandb
                wandb.finish()
            print(f'Finished. Outputs: {directory}',flush=True)
            return
        if args.mode == "train":
            runner.learn(args.max_iterations, init_at_random_ep_len=False)
            if history_wrapper is not None:
                history_wrapper.verify_frozen()
            if frozen_digest(actor.base) != before:
                raise RuntimeError("Frozen base weights/normalizer changed")
            # Save configuration alongside every normal runner checkpoint as well
            # as in a self-describing final checkpoint.
            runner.save(str(directory/"adapter_final.pt"), infos={"oracle_adapter":{
                "runner_config":pristine, "metadata":metadata, "frozen_base_digest":before}})
            print("[adapter] Frozen base hash verified unchanged.", flush=True)
            if runner.writer is not None:
                runner.writer.flush()
                runner.writer.close()
            if args.logger == "wandb":
                import wandb
                wandb.finish()
        else:
            actor.eval()
            chosen = actor.base if args.policy=="base" else actor
            metadata.update(checkpoint=str(args.adapter_checkpoint or base_checkpoint), task=task,
                            pose_break_mode="log-only")
            collect(env, chosen.act_inference, chosen, launcher.app, directory/"episodes.h5",
                    args.episodes, 100000, physics, metadata,
                    video_folder=directory/"videos" if args.video else None)
            if frozen_digest(actor.base) != before:
                raise RuntimeError("Frozen base changed during evaluation")
        print(f"Finished. Outputs: {directory}", flush=True)
    except BaseException:
        # Print before Isaac cleanup: SimulationApp.close() may terminate the
        # process before Python displays an otherwise unhandled exception.
        traceback.print_exc()
        sys.stderr.flush()
        if "directory" in locals():
            (directory / "failure.txt").write_text(traceback.format_exc())
        raise
    finally:
        if 'physics_trace' in locals() and physics_trace is not None:
            physics_trace.close()
        raw.close()


try:
    main()
except BaseException:
    traceback.print_exc()
    sys.stderr.flush()
    try:
        launcher.app.close()
    finally:
        os._exit(1)
finally:
    launcher.app.close()
