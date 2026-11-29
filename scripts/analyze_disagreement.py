"""Evaluate the fixed, paired ACT disagreement pilot in results/disagreement."""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

CALIBRATION = range(2000, 2008)
HELD_OUT = range(2008, 2024)
CHECKPOINTS = ("ours100k", "official")
WINDOW = 20  # 400 ms from the first observation showing the moved cube
RELATIVE_STEPS = np.arange(-20, 40)


def load_condition(root, checkpoint, cm):
    condition = f"te_d00_m{cm}"
    episodes = {}
    for path in sorted((root / checkpoint / condition).glob("seeds_*.json")):
        block = json.loads(path.read_text())
        if (block["checkpoint"] != checkpoint or block["condition"] != condition
                or block["disagreement_window"] != [50, 75]):
            raise ValueError(f"unexpected experiment settings in {path}")
        for ep in block["episodes"]:
            seed = ep["seed"]
            trace = np.asarray(ep["disagreement"], dtype=float)
            if (seed in episodes or ep["condition"] != condition or ep["te_coeff"] != 0.01
                    or trace.size != ep["first_step_at_reward"].get("4", 400)
                    or ep["disagreement"][0] is not None
                    or not np.all(np.isfinite(trace[1:])) or np.any(trace[1:] < 0)):
                raise ValueError(f"invalid or duplicate trace for seed {seed} in {path}")
            episodes[seed] = (ep, trace)
    if episodes.keys() != set(CALIBRATION) | set(HELD_OUT):
        raise ValueError(f"{checkpoint}/{condition} requires one trace per seed 2000–2023")
    return episodes


def first_alarm(trace, threshold):
    indices = np.flatnonzero(trace > threshold)
    return int(indices[0]) if indices.size else None


def upward_jump(trace):
    # The first two control steps have no finite preceding disagreement reading.
    return np.diff(trace, prepend=np.nan)


def analyze_jumps(normal, moved):
    """Post-hoc alternative, using the same full-episode calibration rule and held-out seeds."""
    threshold = float(max(np.nanmax(upward_jump(normal[s][1])) for s in CALIBRATION))
    trials = []
    for seed in HELD_OUT:
        displaced, trace = moved[seed]
        visible = displaced["t_move"] + 1
        moved_alarm = first_alarm(upward_jump(trace), threshold)
        trials.append({"seed": seed, "visible_step": visible, "moved_first_alarm": moved_alarm,
                       "stationary_first_alarm": first_alarm(upward_jump(normal[seed][1]), threshold)})
    latencies = [r["moved_first_alarm"] - r["visible_step"] for r in trials
                 if r["moved_first_alarm"] is not None]
    return {"threshold": threshold, "clean_detections": sum(0 <= lag < WINDOW for lag in latencies),
            "detections_on_first_visible_frame": sum(lag == 0 for lag in latencies),
            "early_moved_alarms": sum(lag < 0 for lag in latencies),
            "stationary_episodes_with_alarm": sum(r["stationary_first_alarm"] is not None for r in trials),
            "episodes": trials}


def analyze(root, checkpoint):
    normal = load_condition(root, checkpoint, 0)
    moved = load_condition(root, checkpoint, 6)
    threshold = float(max(normal[s][1][1:].max() for s in CALIBRATION))
    curves = {"stationary": [], "moved": []}
    records = []
    for seed in [*CALIBRATION, *HELD_OUT]:
        control, a = normal[seed]
        displaced, b = moved[seed]
        if (control["cube_start_xy"] != displaced["cube_start_xy"] or control["t_move"] is not None
                or not 50 <= displaced["t_move"] <= 75 or displaced["reward_before_move"] != 0
                or not displaced["arms_unchanged_by_move"] or abs(displaced["moved_m"] - 0.06) > 0.0002):
            raise ValueError(f"invalid paired intervention on seed {seed}")
        visible = displaced["t_move"] + 1
        if min(a.size, b.size) <= visible + RELATIVE_STEPS.max():
            raise ValueError(f"incomplete event window on seed {seed}")
        if seed in CALIBRATION:
            continue
        for key, trace in (("stationary", a), ("moved", b)):
            curves[key].append(trace[visible + RELATIVE_STEPS])
        peak_a = float(a[visible:visible + WINDOW].max())
        peak_b = float(b[visible:visible + WINDOW].max())
        peak_step = 1 + int(np.argmax(a[1:]))
        first_touch = control["first_step_at_reward"].get("1")
        records.append({
            "seed": seed, "visible_step": visible,
            "stationary_event_peak": peak_a, "moved_event_peak": peak_b,
            "moved_pre_event_peak": float(b[1:visible].max()),
            "stationary_episode_peak": float(a[peak_step]), "stationary_peak_step": peak_step,
            "stationary_first_touch": first_touch, "stationary_success": control["success"],
            "stationary_first_alarm": first_alarm(a, threshold),
            "moved_first_alarm": first_alarm(b, threshold),
            "stationary_event_alarm": peak_a > threshold, "moved_event_alarm": peak_b > threshold,
            "max_pre_event_abs_difference": float(np.abs(a[1:visible] - b[1:visible]).max()),
        })
    clean = sum(r["moved_first_alarm"] is not None
                and 0 <= r["moved_first_alarm"] - r["visible_step"] < WINDOW for r in records)
    false = sum(r["stationary_first_alarm"] is not None for r in records)
    # Descriptive ceiling for this sensor on these episodes. A clean hit requires
    # pre-event peak <= threshold < event peak; counts only change at these boundaries.
    boundaries = ("stationary_episode_peak", "moved_pre_event_peak", "moved_event_peak")
    cutoffs = {r[k] for r in records for k in boundaries}
    ceiling = 0
    for cut in cutoffs:
        if sum(r["stationary_episode_peak"] > cut for r in records) <= 2:
            hits = sum(r["moved_pre_event_peak"] <= cut < r["moved_event_peak"] for r in records)
            ceiling = max(ceiling, hits)
    successful = [r for r in records if r["stationary_success"]]
    summary = {
        "n_calibration": len(CALIBRATION), "n_held_out": len(records), "threshold": threshold,
        "retrospective_max_clean_detections_at_most_two_false_alarms": ceiling,
        "clean_detections": clean, "stationary_episodes_with_alarm": false,
        "successful_stationary_episodes": len(successful),
        "successful_stationary_episodes_with_alarm": sum(r["stationary_first_alarm"] is not None for r in successful),
        "successful_stationary_peak_at_or_after_contact": sum(
            r["stationary_peak_step"] >= r["stationary_first_touch"] for r in successful),
        "stationary_event_windows_with_alarm": sum(r["stationary_event_alarm"] for r in records),
        "moved_event_windows_with_alarm": sum(r["moved_event_alarm"] for r in records),
        "moved_episodes_with_early_alarm": sum(r["moved_first_alarm"] is not None
                                               and r["moved_first_alarm"] < r["visible_step"] for r in records),
        "moved_peak_above_matched_stationary_window": sum(r["moved_event_peak"] > r["stationary_event_peak"]
                                                          for r in records),
        "moved_peak_above_matched_stationary_episode": sum(r["moved_event_peak"] > r["stationary_episode_peak"]
                                                           for r in records),
        "median_peaks": {k: float(np.median([r[k] for r in records]))
                         for k in ("stationary_event_peak", "moved_event_peak", "stationary_episode_peak")},
        "passed": clean >= 12 and false <= 2, "episodes": records,
    }
    summary["exploratory_frame_to_frame_jump"] = analyze_jumps(normal, moved)
    return summary, curves


def plot_row(axes, checkpoint, summary, curves):
    normal_color, move_color = "#326c98", "#bd512b"
    time = RELATIVE_STEPS * 20
    event, peaks = axes
    for key, color in (("stationary", normal_color), ("moved", move_color)):
        low, mid, high = np.quantile(curves[key], [0.25, 0.5, 0.75], axis=0)
        event.fill_between(time, low, high, alpha=0.17, color=color, linewidth=0)
        event.plot(time, mid, color=color, linewidth=2, label=key.capitalize())
    event.axvspan(0, WINDOW * 20, color="#808080", alpha=0.07, linewidth=0)
    event.axvline(0, color="#333333", linestyle=":", linewidth=1)
    model_name = "Retrained" if checkpoint == "ours100k" else "Official"
    event.set(title=f"{model_name} checkpoint · event-aligned disagreement", ylabel="Normalized joint RMS")
    event.legend(frameon=False, loc="upper left", fontsize=8)
    for r in summary["episodes"]:
        peaks.plot([0, 1, 2], [r["stationary_event_peak"], r["moved_event_peak"], r["stationary_episode_peak"]],
                   color="#999999", linewidth=0.7, alpha=0.45)
    for x, (key, color) in enumerate((("stationary_event_peak", normal_color), ("moved_event_peak", move_color),
                                      ("stationary_episode_peak", normal_color))):
        values = [r[key] for r in summary["episodes"]]
        peaks.scatter([x] * len(values), values, color=color, s=17, alpha=0.75, zorder=3)
    peaks.axhline(summary["threshold"], color="#333333", linestyle="--", linewidth=1, label="Calibration threshold")
    peaks.set(title="Peak disagreement per held-out seed", xlim=(-0.25, 2.25),
              xticks=[0, 1, 2], xticklabels=["Stationary\n400 ms", "Moved\n400 ms", "Stationary\nfull episode"])
    peaks.legend(frameon=True, framealpha=0.95, edgecolor="none", loc="lower left", fontsize=8)
    for ax in axes:
        ax.set_ylim(bottom=0)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", color="#dddddd", linewidth=0.6)
        ax.set_axisbelow(True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="root containing both checkpoints' logged seed blocks")
    args = parser.parse_args()
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), constrained_layout=True)
    summaries = {}
    for row, checkpoint in enumerate(CHECKPOINTS):
        summary, curves = analyze(args.root, checkpoint)
        plot_row(axes[row], checkpoint, summary, curves)
        summaries[checkpoint] = summary
    axes[-1, 0].set_xlabel("Time from first visible displaced frame (ms)")
    fig.savefig(args.root / "disagreement.png", dpi=170)
    plt.close(fig)
    (args.root / "summary.json").write_text(json.dumps(summaries, indent=2, allow_nan=False) + "\n")
    for checkpoint, summary in summaries.items():
        print(checkpoint, json.dumps({k: v for k, v in summary.items() if k not in ("episodes", "exploratory_frame_to_frame_jump")}))


if __name__ == "__main__":
    main()
