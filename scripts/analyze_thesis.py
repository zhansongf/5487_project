"""Summarize paired LIBERO runs and plot executed commands from a matched episode."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def read_run(root: Path) -> dict:
    """Load episode traces indexed by suite, task and seed for fair comparisons."""
    traces = {}
    for path in sorted((root / 'actions').glob('*.json')):
        trace = json.loads(path.read_text(encoding='utf-8'))
        key = trace['suite'], trace['task_id'], trace['seed']
        if key in traces or key[-1] is None:
            raise ValueError(f'Duplicate or unseeded episode in {path}: {key}')
        traces[key] = trace
    if not traces:
        raise ValueError(f'No episode traces in {root / "actions"}')
    return traces


def differences(trace: dict) -> tuple[np.ndarray, np.ndarray]:
    """Compute adjacent pose norms and the subset at action-block boundaries."""
    pose = np.asarray(trace['actions'])[:, :6]
    delta = np.linalg.norm(np.diff(pose, axis=0), axis=1)
    boundary = np.arange(1, len(pose)) % trace['n_action_steps'] == 0
    return delta, delta[boundary]


def summarize(runs: dict, output: Path) -> None:
    """Write success rate and episode-averaged D and B for each suite and overall."""
    fields = ('run', 'suite', 'episodes', 'success_percent', 'mean_D', 'mean_B', 'episodes_with_B')
    with output.open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for label, traces in runs.items():
            suites = sorted({suite for suite, _, _ in traces})
            for suite in [*suites, 'overall']:
                episodes = [trace for key, trace in traces.items() if suite == 'overall' or key[0] == suite]
                pairs = [differences(trace) for trace in episodes]
                means_d = [float(delta.mean()) for delta, _ in pairs if delta.size]
                means_b = [float(boundary.mean()) for _, boundary in pairs if boundary.size]
                writer.writerow(dict(zip(fields, (
                    label, suite, len(episodes), 100 * np.mean([ep['success'] for ep in episodes]),
                    np.mean(means_d) if means_d else '', np.mean(means_b) if means_b else '', len(means_b),
                ))))


def plot_episode(episodes: dict, out: Path) -> None:
    """Plot the thesis's four command views using each episode's own duration."""
    views = {
        'pose_components': plt.subplots(3, 2, figsize=(11, 8), sharex=True),
        'pose_difference': plt.subplots(figsize=(10, 4)),
        'gripper': plt.subplots(figsize=(10, 4)),
    }
    trajectory = plt.figure(figsize=(7, 6))
    xyz = trajectory.add_subplot(projection='3d')
    for label, trace in episodes.items():
        actions = np.asarray(trace['actions'])
        steps = np.arange(len(actions))
        for index, axis in enumerate(views['pose_components'][1].flat):
            axis.plot(steps, actions[:, index], label=label)
            axis.set_ylabel(f'Pose {index}')
        views['pose_difference'][1].plot(steps[1:], differences(trace)[0], label=label)
        views['gripper'][1].step(steps, actions[:, 6], where='post', label=label)
        xyz.plot(*np.cumsum(actions[:, :3], axis=0).T, label=label)

    end = max(len(trace['actions']) for trace in episodes.values())
    stride = next(iter(episodes.values()))['n_action_steps']
    views['pose_difference'][1].set_ylabel('Adjacent pose difference (L2)')
    views['gripper'][1].set_ylabel('Gripper command')
    for name, (figure, axes) in views.items():
        for axis in np.asarray(axes).flat:
            for boundary in range(stride, end, stride):
                axis.axvline(boundary, color='gray', linestyle='--', linewidth=0.5, alpha=0.4)
            axis.set_xlabel('Execution step (zero-based)')
            axis.legend()
        figure.tight_layout()
        figure.savefig(out / f'{name}.png', dpi=200)
        plt.close(figure)
    xyz.set(xlabel='Cumulative X command', ylabel='Cumulative Y command', zlabel='Cumulative Z command',
            title='Cumulative translation commands')
    xyz.legend()
    trajectory.tight_layout()
    trajectory.savefig(out / 'cumulative_translation.png', dpi=200)
    plt.close(trajectory)


def main() -> None:
    """Read named run directories and optionally plot one explicitly chosen episode."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', nargs=2, required=True, metavar=('LABEL', 'RUN_DIR'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--episode', nargs=3, metavar=('SUITE', 'TASK_ID', 'SEED'))
    args = parser.parse_args()
    runs = {label: read_run(Path(root)) for label, root in args.run}
    if len(runs) != len(args.run):
        parser.error('Run labels must be unique')
    reference = next(iter(runs.values()))
    for label, traces in runs.items():
        if traces.keys() != reference.keys() or any(
            trace['n_action_steps'] != reference[key]['n_action_steps'] for key, trace in traces.items()
        ):
            parser.error(f'{label} does not match the reference task, seed and action stride settings')
    episodes = None
    if args.episode:
        suite, task, seed = args.episode
        key = suite, int(task), int(seed)
        if key not in reference:
            parser.error(f'Episode {key} is absent from the runs')
        episodes = {label: traces[key] for label, traces in runs.items()}
    args.output.mkdir(parents=True, exist_ok=True)
    summarize(runs, args.output / 'summary.csv')
    if episodes:
        plot_episode(episodes, args.output)


if __name__ == '__main__':
    main()
