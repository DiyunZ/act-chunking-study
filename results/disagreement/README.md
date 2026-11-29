# Can ACT's predictions reveal a moved cube?

## Findings

The cube move usually raised disagreement above its stationary twin at the same point in the reach. Absolute disagreement also peaked during ordinary reaching, early enough to trigger a switch before the cube moved. **The study closed after this pilot, with no adaptive controller evaluated.**

| Held-out result, 16 paired seeds per checkpoint | Retrained | Official |
| --- | ---: | ---: |
| Moved 400 ms peak exceeded its matched stationary peak | 14/16 | 15/16 |
| Median stationary / moved 400 ms peak | 0.149 / 0.267 | 0.178 / 0.268 |
| Median peak over the full stationary episode | 0.295 | 0.305 |
| Absolute threshold from eight stationary calibration episodes | 0.458 | 0.569 |
| Timely first alarm in moved episodes | 0/16 | 0/16 |
| Stationary episodes with any alarm | 1/16 | 0/16 |
| Best possible timely detections in hindsight, allowing two false alarms | 2/16 | 1/16 |

All 48 checkpoint–seed pairs had identical recorded scores through the last observation before the move was visible. Of the 14 successful stationary transfers per checkpoint, 14 retrained and 11 official episodes reached their largest disagreement before first contact. Typical reaching motion alone can produce a large score.

![Disagreement aligned to the move and per-episode peaks](disagreement.png)

**Exploratory check.** After viewing both event-aligned plots, we tested the one-step increase in disagreement. Each checkpoint's threshold again came from its eight complete stationary calibration episodes. It detected 4/16 moves on the retrained model and 6/16 on the official model, all on the first visible frame, with 1/16 stationary false alarms on each. These estimates reuse the evaluation episodes that suggested the feature. This pilot covers a 6 cm pre-grasp teleport with zero observation delay.

The [machine-readable summary](summary.json) includes first alarm times and seed-level comparisons. To inspect a raw trace, open a seed block under [the retrained model](ours100k/) or [the official model](official/) and read `episodes[].disagreement`.

## Pilot protocol

Two ACT checkpoints run with their original temporal ensemble (c = +0.01), zero observation delay and a 50 Hz control loop. Each seed has one stationary-cube rollout and one 6 cm displacement in the original pre-grasp window. The sensor uses only predictions. Seed, cube position and move time are used for evaluation.

At each control step the sensor compares the newest chunk's target due now with the ensemble of earlier predictions due at that **same** step, before the new prediction enters the ensemble. The score is their root-mean-square difference on the six right-arm joints (ALOHA action indices 7 through 12) in the checkpoint's normalized action coordinates. The right arm approaches the cube before the transfer. Index zero in the JSON trace is null because there is no earlier prediction. Each remaining index is a control step, up to the last real action.

The wrapper moves the cube after action selection at step `t_move`. The first observation showing the moved cube is available for action `t_move + 1`. Each stationary twin is aligned to that same index. We also check alarms over its entire recorded episode, including normal grasping and handover.

The pilot uses fresh seeds 2000–2023 for both checkpoints. For each checkpoint independently, fix the threshold at the maximum score over all eight stationary calibration episodes (2000–2007). Evaluate the remaining 16 paired seeds (2008–2023) once. An alarm requires a score strictly above the threshold. A clean detection means the **first** alarm falls within the first 20 visible steps (400 ms) after the move. Any alarm anywhere in a stationary episode is a false alarm. The engineering criterion for proceeding to closed-loop evaluation is at least 12/16 clean detections and at most 2/16 stationary false alarms **on each checkpoint**. These are pilot decision counts, not population guarantees.

The analysis also compares moved and stationary peak scores in their matched 400 ms windows, counts false alarms in successful stationary transfers, and records when those episodes peak relative to first contact. This distinguishes a signal tied to the event from one that stays quiet during an entire normal episode. The plotted bands are the middle half of held-out episodes. A secondary, retrospective check counts the most clean detections any single fixed threshold could achieve on these 16 pairs while allowing at most two stationary false alarms. It is an optimistic bound on this sample. The decision uses the original calibration threshold.

## Reproduce locally

Use the pinned LeRobot environment and local checkpoints described in the [project README](../../README.md). This pilot uses Apple MPS, PyTorch 2.11.0, and LeRobot commit `e595b7902714ba51f91e47523f66f89c5181b649`. The local weights have SHA-256 prefixes `bf90073b7af1819b` (retrained at 100k steps) and `6fe4fbeb8d5f9c5b` (official). Raw seed blocks, the two run metadata files, the figure and the per-seed summary live together in this directory.

```bash
source lerobot/.venv/bin/activate
for model in ours100k official; do
  case "$model" in
    ours100k) ckpt=checkpoints/ours/checkpoints/100000/pretrained_model ;;
    official) ckpt=checkpoints/official_act_transfer_cube ;;
  esac
  python scripts/chunk_eval.py --checkpoint "$ckpt" --checkpoint-label "$model" \
    --grid core --only te_d00_m0 te_d00_m6 --log-disagreement \
    --seeds 2000:2024 --block 4 --n-envs 4 --workers 1 --device mps \
    --out "out/disagreement/$model"
done
uv run --no-project --with numpy --with matplotlib python scripts/analyze_disagreement.py out/disagreement
```

To regenerate the analysis from the included traces, pass `results/disagreement` instead of `out/disagreement` to the last command.
