"""Prepare a joints-only Encoder split, excluding duplicate control trajectories.

Reads completed episode collections only. No simulation or network training.
Near-duplicate tolerances are numerical equality checks, not independence claims.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.tools.history_dataset import (
    load_episodes, select_state_features, split_episodes, fit_normalization, make_manifest,
)


def unique_control_trajectories(episodes, info):
    """Keep first representative; different contact-force noise is not new data."""
    selected, selected_info = select_state_features(episodes, info, 'joints')
    tolerance = np.array([1e-4 if '/qvel/' in n else 1e-5
                          for n in selected_info['feature_names']], dtype=np.float32)
    kept, removed, by_condition = [], [], {}
    for i, episode in enumerate(selected):
        duplicate = None
        for j in by_condition.get(episode.condition, []):
            other = selected[j]
            if episode.state.shape != other.state.shape or episode.action.shape != other.action.shape:
                continue
            if (np.all(np.abs(episode.state-other.state) <= tolerance)
                    and np.all(np.abs(episode.action-other.action) <= 1e-5)):
                duplicate = j
                break
        if duplicate is None:
            kept.append(i)
            by_condition.setdefault(episode.condition, []).append(i)
        else:
            removed.append(dict(id=episodes[i].identifier,
                                representative=episodes[duplicate].identifier,
                                reason='same joint/action trajectory within numerical tolerances'))
    return [episodes[i] for i in kept], removed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', nargs='+', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--tool', default='waterbottle')
    parser.add_argument('--robot', choices=('rby1a', 'crx'), default='rby1a')
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    episodes, info = load_episodes(args.inputs, args.tool, args.robot)
    retained, removed = unique_control_trajectories(episodes, info)
    output = Path(args.output_dir).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    audit = dict(input_unique_raw_episodes=len(episodes),
                 retained_control_trajectories=len(retained),
                 conditions_before=dict(Counter(e.condition for e in episodes)),
                 conditions_after=dict(Counter(e.condition for e in retained)),
                 skipped_by_loader=info['skipped'], near_duplicates_removed=removed,
                 numerical_tolerances=dict(qpos_rad=1e-5, qvel_rad_s=1e-4, action=1e-5),
                 warning='Episode-level split of continuous collections; not independent batch validation. '
                         'Numerical deduplication does not establish statistical independence.')
    (output/'audit.json').write_text(json.dumps(audit, indent=2))
    # With 50 retained episodes/condition this is exactly 30/10/10. Never pad
    # duplicates back into a split to reach a requested count.
    splits = split_episodes(retained, args.seed, 'episode')
    selected, selected_info = select_state_features(retained, info, 'joints')
    manifest = make_manifest(selected, splits, selected_info, 32, 2, 'episode')
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2))
    np.savez(output/'normalization.npz', **fit_normalization(selected, splits['train']))
    report = {key:dict(Counter(selected[i].condition for i in ids)) for key,ids in splits.items()}
    (output/'split_counts.json').write_text(json.dumps(report, indent=2))
    print('Retained:', len(retained), 'Numerical near-duplicates removed:', len(removed))
    print(json.dumps(report, indent=2))
    print('Preparation complete; no Encoder or adapter training performed.')
    print('Manifest:', output/'manifest.json')


if __name__ == '__main__':
    main()
