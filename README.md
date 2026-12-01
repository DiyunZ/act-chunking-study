# ACT action chunking under delay and disturbance

*Independent study by Diyun Zheng, University of Illinois Urbana-Champaign, fall 2026.*

I compared five ways to execute a two-second movement plan while one simulated robot arm handed a cube to the other. I moved the cube before the grasp in one set of tests and added camera delay in a separate set. Both sets compared the released ACT model and one I retrained with the official recipe.

When the cube moved 6 cm before the grasp and the camera had no delay, giving newer predictions more weight raised handoff success from 21% to 68% on the retrained model and from 26.5% to 57.5% on the released model. With a stationary cube and no delay, the same change lowered the observed success rates by 8 percentage points on the retrained model and 11 percentage points on the released model. Neither decrease survived correction for multiple comparisons.

Using [Hugging Face LeRobot](https://github.com/huggingface/lerobot) in ALOHA simulation, the study first reproduced the released model's published success rate, then ran 21,600 paired episodes across observation latency from 0 to 400 ms and pre-grasp cube displacement from 2 to 6 cm (16,000 in the main grid, 4,800 testing ensembling weights, and 800 with logged joint trajectories). A separate 96-episode diagnostic tested whether disagreement between predictions detects a moved cube.

![The same simulated handoff after a 6 cm cube move, run three ways: full chunk, replanning every 0.5 s, and default temporal ensembling](results/video/seed1018_6cm.gif)

*The same episode after a 6 cm cube move, run three ways. From left: full chunk, replanning every 0.5 s, default temporal ensembling.*

## What happened when the cube moved

- **Replanning every 0.5 s.** At zero delay after a 6 cm move, replanning every 0.5 s succeeded in 61.5% of trials on the retrained checkpoint and 68% on the released checkpoint, compared with 18.5% to 26.5% for full chunks and default ensembling.
- **Recency-weighted temporal ensembling (c = −0.05).** After a 6 cm pre-grasp move at zero delay, weighting newer predictions more heavily raised transfer success from 21% to 68% on the retrained checkpoint and from 26.5% to 57.5% on the released checkpoint. With a stationary cube and no delay, success fell by 8 and 11 percentage points relative to the default weights; neither nominal difference survived multiple-comparison correction.
- **Stronger recency weights.** The useful range is narrow. With a stationary cube and no delay, success fell to 23% to 25.5% at c = −0.1 and to 1% to 3% at c = −0.2. At c = −0.2, the arm nearly stopped, moving at 14% to 15% of default ensembling's joint speed.

## What happened when the camera view arrived late

- **Replanning every 0.5 s took the largest latency drop.** At 400 ms delay with a stationary cube, success fell by 17 to 20 percentage points (to 54% on the retrained checkpoint and 58% on the released checkpoint).
- **Recency-weighted ensembling at 400 ms.** At c = −0.05 with a stationary cube and 400 ms delay, success was 80% on the retrained checkpoint and 71.5% on the released checkpoint. Adding 400 ms of delay at c = −0.2 brought joint speed and progress toward the cube roughly back to default ensembling levels.
- **Replanning every 0.2 s.** With a stationary cube and no delay, the arm repeatedly reversed direction, and success collapsed to 6% on the retrained checkpoint and 6.5% on the released checkpoint (40% of full-chunk speed and 10% to 15% path efficiency). At 200 ms delay, success rose to 26.5% on the retrained checkpoint and 20.5% on the released checkpoint. The delayed runs also skipped the first ten actions of each plan, so this comparison cannot isolate the effect of an older camera view.

## Selected results

| Mode | Nominal | 400 ms latency | 6 cm displacement |
|---|---|---|---|
| Full chunk (2 s open loop) | 75 / 81% | 71.5 / 69% | 18.5 / 20% |
| Replan every 25 steps (0.5 s) | 73.5 / 75% | 54 / 58% | **61.5 / 68%** |
| Temporal ensembling (ACT default weights) | 74.5 / 71% | 77 / 68% | 21 / 26.5% |
| Replan every 10 steps (0.2 s) | 6 / 6.5% | 12 / 15% | 3.5 / 6.5% |
| Temporal ensembling, recency-weighted (c = −0.05) | 66.5 / 60% | **80 / 71.5%** | **68 / 57.5%** |

*Each cell: the retrained checkpoint / the released checkpoint, 200 paired seeds.*

![Latency robustness vs reactivity for every execution mode, both checkpoints](results/tradeoff/tradeoff.png)

All 35 paired tests behind these claims were corrected together for multiple comparisons
([results/stats/multiple_comparisons.md](results/stats/multiple_comparisons.md)). The writeup
says where a claim does not survive the correction.

The study report, [WRITEUP.md](WRITEUP.md), covers the method, statistics, failure analysis,
and limitations. [DEVLOG.md](DEVLOG.md) records every decision, command, and piece of evidence in
order.

![Success vs cube displacement](results/core/both/displacement.png)
![Success vs observation latency](results/core/both/delay.png)

A [paired prediction-disagreement pilot](results/disagreement/README.md) tests whether ACT can detect a moved cube from its own predictions. Disagreement typically rose when the move became visible, but ordinary reaches also produced large peaks. On each checkpoint, the calibrated threshold detected none of the 16 test moves within 400 ms. Those moves were not used for calibration.

## Baseline

- **Retraining.** ACT was retrained with the official recipe (100k steps, 3.3 h on one L4).
  It reaches 74.5% nominal success.
- **Official checkpoint reproduced.** The released checkpoint scores 83.4% on the same 500 seeds
  as its published 83.0% (472/500 identical outcomes).
- Training curve and checkpoint evaluation: [results/day02/figures/checkpoints.png](results/day02/figures/checkpoints.png).

## Repository layout

| Path | Contents |
|---|---|
| `scripts/chunk_eval.py` | The experiment harness. It runs LeRobot's evaluator with a `ChunkExecutor` (full chunk / replan k / temporal ensembling under time-aligned observation latency) and a `CubeDisplacement` gym wrapper. |
| `scripts/test_chunk_executor.py` | Simulator-free unit test of chunk time alignment (20 cases). |
| `scripts/compare_harness.py` | Validation of the harness against `lerobot-eval` on identical seeds. |
| `scripts/summarize.py` | Tables (Wilson CIs, paired McNemar tests, failure stages) and figures. |
| `scripts/tradeoff.py` | The headline trade-off figure and the ensembling-coefficient table. |
| `scripts/multiple_comparisons.py` | Holm and Bonferroni correction of every paired test behind the claims. |
| `scripts/analyze_trajectories.py`, `scripts/chunk_profile.py` | Mechanism analyses (arm kinematics, chunk velocity profile). |
| `scripts/make_video.py` | Side-by-side demo video. |
| `scripts/jobs/` | Hugging Face Jobs scripts used for training, validation and every experiment grid. |
| `results/` | Summaries, figures and the demo video. The per-episode results live in the dataset repo on the Hub. |
| `hub/` | The model and dataset cards of the Hugging Face repos. |

## Reproduce

Setup. LeRobot is pinned to the commit used for every run:

```bash
brew install uv ffmpeg   # macOS; on Linux, install ffmpeg with your package manager
git clone https://github.com/DiyunZ/act-chunking-study.git && cd act-chunking-study
git clone https://github.com/huggingface/lerobot.git lerobot
cd lerobot && git checkout e595b7902714ba51f91e47523f66f89c5181b649
uv python install 3.12 && uv sync --locked --python 3.12 --extra training --extra aloha
source .venv/bin/activate && cd ..
```

Check the harness, then run a two-episode evaluation (a few minutes on a laptop):

```bash
python scripts/test_chunk_executor.py   # time-alignment unit test, no simulator

# Our 100k-step checkpoint from the Hub...
hf download FTG64/act_aloha_transfer_cube --revision 100000 \
  --include "checkpoints/100000/pretrained_model/*" --local-dir checkpoints/ours
# ...or the official checkpoint, converted to LeRobot's current processor format
python lerobot/src/lerobot/processor/migrate_policy_normalization.py \
  --pretrained-path lerobot/act_aloha_sim_transfer_cube_human --output-dir checkpoints/official

# Replan every 25 steps with a 6 cm cube move (use --device cuda or cpu off macOS)
python scripts/chunk_eval.py --checkpoint checkpoints/ours/checkpoints/100000/pretrained_model \
  --grid core --only replan25_d00_m6 --seeds 1000:1002 --block 2 --n-envs 2 --workers 1 \
  --device mps --out out/example
```

Rebuild the tables and figures from the published per-episode results:

```bash
hf download FTG64/act-chunking-study --repo-type dataset --include "results/core_*" \
  --include "results/te_weights_*" --include "results/ckpt_*" --local-dir outputs/hub
uv run --no-project --with numpy --with matplotlib python scripts/summarize.py \
  --runs outputs/hub/results/core_ours100k outputs/hub/results/core_official --out results/core/both
uv run --no-project --with numpy --with matplotlib python scripts/tradeoff.py \
  --results outputs/hub/results --out results/tradeoff
uv run --no-project --with numpy --with matplotlib python scripts/multiple_comparisons.py \
  --results outputs/hub/results --out results/stats
```

Run a full grid on Hugging Face Jobs. Upload the scripts to your own dataset repo first; results
sync back to it:

```bash
hf upload <you>/act-chunking-study scripts code/scripts --repo-type dataset
hf jobs run --detach --flavor t4-medium --timeout 5h --secrets HF_TOKEN --name act-core-official \
  -e REPO=<you>/act-chunking-study -e CKPT=official -e LABEL=official -e RUN=core_official \
  -e GRID=core -e SEEDS=1000:1200 huggingface/lerobot-gpu:latest bash -c "$(cat scripts/jobs/run_grid.sh)"
```

One core grid (40 conditions × 200 seeds) takes about 4 h on `t4-medium`, roughly $2.40. A job
resubmitted with the same `RUN` skips finished tasks. Every grid used deterministic GPU kernels, the
displacement window 50–75, and 7 workers × 5 environments. `scripts/jobs/run_grid.sh` lists all
settings.

Training. This is the exact command of the 100k-step run on `l4x1`:

```bash
lerobot-train --dataset.repo_id=lerobot/aloha_sim_transfer_cube_human --dataset.video_backend=pyav \
  --policy.type=act --policy.repo_id=<you>/act_aloha_transfer_cube --batch_size=8 --steps=100000 \
  --save_freq=25000 --log_freq=200 --num_workers=4 --save_checkpoint_to_hub=true \
  --wandb.enable=false --seed=1000 --output_dir=outputs/train/act_aloha_transfer_cube \
  --job_name=act_aloha_transfer_cube --job.target=l4x1 --job.timeout=8h --job.detach=true
```

## License and citation

The code is MIT-licensed ([LICENSE](LICENSE)). The model weights on the Hub keep LeRobot's
Apache-2.0 license. To cite this study, use [CITATION.cff](CITATION.cff).

## Acknowledgments

This study builds on LeRobot, the ALOHA simulation environments (gym-aloha), and ACT
(Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*, 2023). The
latency question is motivated by Real-Time Chunking (Black et al., 2025).
