"""Run LeRobot v0.4.0 evaluation with thesis action modes and episode traces."""

import argparse
import inspect
import itertools
import json
from pathlib import Path
import sys
from unittest.mock import patch

from temporal_smoothing import TemporalActionBuffer


def run(mode: str, gamma: float, trace_dir: Path, task_ids: list[int] | None) -> None:
    """Wrap official rollouts while preserving their policy, processors and metrics."""
    from lerobot.envs import libero
    from lerobot.policies.pi0.modeling_pi0 import PI0Policy
    from lerobot.scripts import lerobot_eval
    from lerobot.utils.constants import ACTION

    original_rollout = lerobot_eval.rollout
    original_create = libero.create_libero_envs
    signature = inspect.signature(original_rollout)
    rollout_ids = itertools.count()
    task_groups = {}
    trace_dir.mkdir(parents=True, exist_ok=False)

    def create_envs(*args, **kwargs):
        """Record the suite and task associated with each vector environment."""
        if task_ids is not None:
            kwargs['gym_kwargs'] = {**(kwargs.get('gym_kwargs') or {}), 'task_ids': task_ids}
        groups = original_create(*args, **kwargs)
        for suite, tasks in groups.items():
            for task_id, env in tasks.items():
                task_groups[id(env)] = (suite, task_id)
        return groups

    def rollout(*args, **kwargs):
        """Use one episode-local buffer and save exactly the actions sent to LIBERO."""
        arguments = signature.bind(*args, **kwargs).arguments
        policy = arguments['policy']
        env = arguments['env']
        if not isinstance(policy, PI0Policy) or env.num_envs != 1:
            raise ValueError('Thesis evaluation requires Pi0 and --eval.batch_size=1')
        stride = policy.config.n_action_steps
        step = 0
        buffer = TemporalActionBuffer(gamma, smooth_gripper=mode == 'full')

        def select_action(observation):
            """Predict at the original chunk cadence while retaining its unused tail."""
            nonlocal step
            if step % stride == 0:
                chunk = policy.predict_action_chunk(observation)
                if chunk.shape[1] < stride:
                    raise ValueError('The prediction horizon is shorter than n_action_steps')
                buffer.add_chunk(step, chunk)
            action = buffer.pop_action(step)
            step += 1
            return action

        if mode == 'baseline':
            result = original_rollout(*args, **kwargs)
        else:
            with patch.object(policy, 'select_action', select_action):
                result = original_rollout(*args, **kwargs)

        suite, task_id = task_groups[id(env)]
        episode = next(rollout_ids)
        seeds = arguments.get('seeds')
        trace = {
            'suite': suite, 'task_id': task_id, 'seed': seeds[0] if seeds else None,
            'mode': mode, 'gamma': gamma if mode != 'baseline' else None,
            'n_action_steps': stride, 'success': bool(result['success'][0].any().item()),
            'actions': result[ACTION][0].tolist(),
        }
        (trace_dir / f'{suite}_{task_id}_{episode:04d}.json').write_text(
            json.dumps(trace, allow_nan=False), encoding='utf-8'
        )
        return result

    with patch.object(libero, 'create_libero_envs', create_envs), patch.object(lerobot_eval, 'rollout', rollout):
        lerobot_eval.main()


def main() -> None:
    """Parse thesis flags and forward the remaining settings to LeRobot."""
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--mode', required=True, choices=('baseline', 'full', 'pose'))
    parser.add_argument('--gamma', type=float, default=0.6)
    parser.add_argument('--trace-dir', type=Path, required=True)
    parser.add_argument('--task-ids', type=int, nargs='+')
    args, official_args = parser.parse_known_args()
    if not 0 < args.gamma < 1:
        parser.error('--gamma must be strictly between zero and one')
    sys.argv[1:] = official_args
    run(args.mode, args.gamma, args.trace_dir, args.task_ids)


if __name__ == '__main__':
    main()
