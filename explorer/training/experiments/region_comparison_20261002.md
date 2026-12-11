# Regional candidate comparison: diagnostic protocol, 2026-10-02

This is a single-scene engineering diagnostic, not a converged RL comparison.
It follows the MARVEL review without importing MARVEL code or changing safety.

- Scene: existing 30 x 30 x 5 m forest/house fixture, central surveyed launch.
- Task: east responsibility region, fixed for the entire 90 simulation seconds.
- Selectors: regional information/time rule, seed-7 untrained regional network,
  frozen existing regional PPO checkpoint (32 training decisions, 2 updates).
- Network inference: greedy for both networks; no training or checkpoint mutation.
- All runs: identical candidate generator, 64+CONTINUE+WAIT, 1 Hz decisions,
  5 Hz real depth fusion, observed-space A*, certified spline, vehicle limits.
  Candidate sets are identical only for identical observations; later trajectories
  generate different maps. Check initial observation hashes and archive tensors.
- Rule: CONTINUE a valid active goal. Otherwise rank available poses by
  (predicted regional ray hits + .2*all hits + 4*positive task progress in metres
  + 2*normalized log clearance support) / (1 + max(path/cruise, yaw/yaw_rate)).
  Multiply by .2 for recently visited poses (<30 seconds). Stable candidate ID
  breaks ties; WAIT only if there are no available pose actions. This score
  affects selection only, not the measured reward or candidate/action masks.
- No timed task transfer, no completion/assistance claim, no hidden scene input.
- Equal simulator budget; separate fresh Isaac processes. Initial depth/map and
  policy-input hashes must be compared before claiming matched initial conditions.
- Primary diagnostics: actual max excursion, longest continuous outside-launch
  time, first task entry, new task voxels, completed viewpoints and path length.
- Bottleneck diagnostics: present/valid outward and task-progress candidates,
  connected safe cells and extent, selected pose/source, rejection/override counts.
  Missing candidates and unselected candidates are different failure modes.
- Safety: obstacle outer gap >=1m, existing speed/acceleration/yaw and tracking
  limits, zero collisions/out-of-bounds; log all early terminal events.
- Outward diagnostic gate: >=5m excursion and >=10s continuous outside launch.
  This gate is not region completion. Exit 0 means integrity/safety checks pass;
  task progress is separately reported, including failure to meet the gate.
- Efficiency: observation p95 and wall/simulation time; no realtime claim.
- Raw evidence: report.json, initial/final_map.npz, comparison_observations.npz,
  comparison_progress.jsonl, comparison_summary.json, source snapshot/hashes.
- Interpretation: one seed and one task direction, no statistical superiority
  claim. If rules fail too, inspect connectivity/candidate opportunities before
  attributing failure to geometry; a weak rule can also fail. If rules advance
  while networks do not, investigate training/observations on those same states.
- Follow-up, conditional on the result: task direction randomization and longer
  PPO training, direction-memory ablation, then held-out scene/seed evaluation.
  No new module is credited with improvement without a matched comparison.

## Table contract

One row per selector. Units: seconds, metres, integer newly observed voxels.
Report actual values (no mock data), model training budget, integrity and outward
gate separately. Do not sum voxel counts across independent resets as coverage.
Any plot must derive from those raw logs and carry this single-scene limitation.

## Reproduction

Run from the repository training directory with NavRL_lxc and the Isaac environment loaded.
Use a fresh output directory for every selector:

```bash
source /home/lww4090/isaac_sim-2023.1.0-hotfix.1/setup_conda_env.sh
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -u training/scripts/diagnose_isaac_native_planner.py --case candidate_compare --comparison-policy rule --task-config configs/exploration_v3_region_comparison.yaml --headless --output runs/exploration_v3/NEW_RULE_RUN
```

For the two network arms set --comparison-policy untrained or ppo. The PPO arm
also needs --checkpoint runs/exploration_v3/region_ppo_smoke_20261002/candidate_policy.pt.
The analyzer expects a common parent with rule/, untrained/, ppo/, matching .log
and .exit_code files, and source_snapshot/. Run:

```bash
env -u PYTHONPATH -u LD_LIBRARY_PATH MPLCONFIGDIR=/tmp/racer_region_mpl /home/lww4090/anaconda3/bin/python training/scripts/analyze_region_comparison.py runs/exploration_v3/region_comparison_20261002
python training/scripts/compare_region_selectors.py runs/exploration_v3/region_comparison_20261002
python training/scripts/audit_region_horizontal_views.py runs/exploration_v3/region_comparison_20261002/rule/report.json
```

The last two tools are offline diagnostics. Same-input alternative choices are
not executed flights. Visibility over denser safe poses is predicted first-ray
visibility, not proof that the real depth camera will observe every target cell.

Plotting uses the existing base Python matplotlib; training, inference replay and native execution use NavRL_lxc. No dependency installation was needed.
