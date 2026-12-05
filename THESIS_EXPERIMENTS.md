# Thesis experiment commands

The implementation follows the thesis equations 3.4–3.6 and 4.1–4.4. Every ten
steps, Pi0 predicts an action chunk. The evaluator retains the full prediction so
later chunks overlap it. For each execution step, the buffer combines the
predictions for that same step with normalized weights proportional to
`gamma ** age`, where the newest prediction has age zero. The buffer is created
anew for every episode. The model's existing action postprocessor still converts
the selected action into a command for LIBERO.

- `baseline` uses Pi0's original action selection.
- `full` smooths all seven channels for the gripper ablation.
- `pose` smooths the first six channels and retains the newest gripper value.
  It adds no gripper threshold and uses LIBERO's existing control semantics.

Use the environment and pinned model in the [setup instructions](README.md).
The existing AutoDL baseline environment was recorded with PyTorch 2.7.1 and CUDA
12.6. The thesis environment table lists PyTorch 2.8.0 and CUDA 12.8. These
commands use the existing AutoDL environment by default. Set `PYTHON_BIN` to
select another prepared environment and use the same interpreter for all runs.
Compilation is disabled consistently across all three modes. Each command
expects a fresh run directory, and the four suites each contain ten tasks.

```bash
RUNS=/root/autodl-tmp/outputs/thesis
bash scripts/evaluate_thesis.sh baseline 0.6 "$RUNS/baseline"
bash scripts/evaluate_thesis.sh full     0.6 "$RUNS/full_06"
bash scripts/evaluate_thesis.sh pose     0.6 "$RUNS/pose_06"
bash scripts/evaluate_thesis.sh pose     0.3 "$RUNS/pose_03"
```

The second argument controls decay in smoothing modes and has no effect on the
baseline. The wrapper starts at seed 1000 and runs ten episodes per task. Each
run writes LeRobot's `eval/eval_info.json` and episode command traces in `actions/`.
The implementation and full-run timings are unverified. The earlier smoke tests
under `results/` predate this implementation.

Use the same environment to generate the comparison table and trajectory figures.
Choose the suite, numeric task ID and seed from the episode you want to show.
The example selects LIBERO-10 task 0, seed 1000. The exact episode identifier for
the thesis figures was not specified in the document text.

```bash
/root/autodl-tmp/envs/lerobot/bin/python scripts/analyze_thesis.py \
  --run baseline "$RUNS/baseline" --run full_06 "$RUNS/full_06" \
  --run pose_06 "$RUNS/pose_06" --run pose_03 "$RUNS/pose_03" \
  --episode libero_10 0 1000 --output "$RUNS/analysis"
```

`summary.csv` gives task success rates and episode-averaged adjacent pose
difference (D) and chunk-boundary difference (B) per suite and overall. Episodes
that end before the first boundary are omitted from B. With `--episode` the
analysis also writes four figures for pose components, adjacent pose difference,
cumulative translation commands, and gripper response. The cumulative command
plot represents the trend of the first three action channels. Actual end-effector
position would require separate simulator state recording.
