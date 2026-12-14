"""Session features, durable exports, and a post-session report."""
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from experiment import KEYS

TRIAL_COLUMNS = """participant_id session_id trial_number stimulus_colour expected_key
actual_key stimulus_timestamp_s stimulus_elapsed_s response_timestamp_s reaction_time_ms
correct missed premature premature_count waiting_interval_s fatigue_label fatigue_score
fatigue_self_label outcome""".split()
EVENT_COLUMNS = "event timestamp_s elapsed_s trial_number key status".split()
COLOURS = {"Green": "#46e4a1", "Red": "#ff647b", "Yellow": "#ffd65c"}


def analyse(run):
    trials = pd.DataFrame(run.trials, columns=TRIAL_COLUMNS)
    events = pd.DataFrame(run.events, columns=EVENT_COLUMNS)
    correct = trials[trials.outcome == "correct"]
    rt = correct.reaction_time_ms.to_numpy(dtype=float)
    ordered = np.sort(rt)
    tail = int(np.ceil(len(rt) * .1))
    features = asdict(run.config)
    features.update(
        assessment_duration_s=run.duration, elapsed_s=run.elapsed,
        completion_status=run.status, start_utc_ns=run.started_utc_ns,
        start_monotonic_s=run.start, marker_errors=run.marker_errors,
        fatigue_class={"Low": 0, "Moderate": 1, "High": 2}.get(run.config.fatigue_label),
        total_stimuli=len(trials), correct_count=len(rt),
        premature_count=int((events.event == "premature_response").sum()),
    )
    for outcome in ("incorrect", "missed", "interrupted"):
        features[outcome + "_count"] = int((trials.outcome == outcome).sum())
    for name, count in (("accuracy", len(rt)), ("error_rate", features["incorrect_count"]),
                        ("missed_rate", features["missed_count"])):
        features[name + "_pct"] = 100 * count / len(trials) if len(trials) else None
    features.update(
        mean_rt_ms=np.mean(rt) if tail else None,
        median_rt_ms=np.median(rt) if tail else None,
        min_rt_ms=ordered[0] if tail else None,
        max_rt_ms=ordered[-1] if tail else None,
        std_rt_ms=np.std(rt) if tail else None,
        variance_rt_ms2=np.var(rt) if tail else None,
        mean_speed_per_s=np.mean(1000 / rt[rt > 0]) if np.any(rt > 0) else None,
        fastest_10pct_mean_ms=np.mean(ordered[:tail]) if tail else None,
        slowest_10pct_mean_ms=np.mean(ordered[-tail:]) if tail else None,
        slow_count=int((rt > run.config.slow_ms).sum()) if run.config.slow_ms else None,
    )
    wrong = trials.loc[trials.outcome == "incorrect", "reaction_time_ms"]
    features["incorrect_mean_rt_ms"] = wrong.mean() if len(wrong) else None
    for colour in KEYS:
        values = correct.loc[correct.stimulus_colour == colour, "reaction_time_ms"]
        features[f"{colour.lower()}_mean_rt_ms"] = values.mean() if len(values) else None
    times = correct.stimulus_elapsed_s.to_numpy(dtype=float)
    features["trend_ms_per_s"] = np.polyfit(times, rt, 1)[0] if len(rt) > 1 and np.ptp(times) else None
    return trials, events, features


def save_csv(report, root=Path("results")):
    trials, events, features = report
    folder = root / f"{features['start_utc_ns']}_{uuid4().hex[:10]}"
    folder.mkdir(parents=True)
    trials.to_csv(folder / "trials.csv", index=False)
    pd.DataFrame([features]).to_csv(folder / "features.csv", index=False)
    events.to_csv(folder / "events.csv", index=False)
    return folder


def charts(report):
    trials, _, features = report
    correct = trials[trials.outcome == "correct"]
    wrong = trials[trials.outcome == "incorrect"]
    figure = Figure(figsize=(10, 4.125), dpi=100, facecolor="#101827", layout="constrained")
    canvas = FigureCanvasAgg(figure)
    figure.subplots(2, 3)
    for axis in figure.axes:
        axis.set_facecolor("#101827")
        axis.tick_params(colors="#b1bfd5", labelsize=8)
        for spine in axis.spines.values():
            spine.set_color("#3b4a61")
    titles = ("Reaction time by trial", "Correct RT distribution", "Mean RT by colour",
              "Response outcomes", "Correct RT trend")
    for axis, title in zip(figure.axes, titles):
        axis.set_title(title, color="#ffffff", fontsize=10)
    a, b, c, d, e, unused = figure.axes
    unused.set_axis_off()
    a.scatter(correct.trial_number, correct.reaction_time_ms, s=8, c="#46e4a1")
    a.scatter(wrong.trial_number, wrong.reaction_time_ms, s=8, c="#ff647b")
    a.set_xlabel("Trial · green correct / red incorrect", color="#b1bfd5", fontsize=8)
    b.hist(correct.reaction_time_ms.to_numpy(dtype=float), color="#8eaaff", bins="auto")
    b.set_xlabel("Reaction time (ms)", color="#b1bfd5", fontsize=8)
    means = [features[f"{colour.lower()}_mean_rt_ms"] for colour in KEYS]
    c.bar(list(KEYS), [np.nan if value is None else value for value in means],
          color=list(COLOURS.values()))
    d.bar(["Correct", "Incorrect", "Missed"],
          [features[f"{outcome}_count"] for outcome in ("correct", "incorrect", "missed")],
          color=["#46e4a1", "#ff647b", "#8eaaff"])
    x, y = correct.stimulus_elapsed_s, correct.reaction_time_ms
    e.scatter(x, y, s=8, c="#8eaaff")
    slope = features["trend_ms_per_s"]
    if slope is not None:
        e.plot(x, y.mean() + slope * (x - x.mean()), color="#ffd65c")
    e.set_xlabel("Elapsed time (s)", color="#b1bfd5", fontsize=8)
    for axis in (a, c, e):
        axis.set_ylabel("RT (ms)", color="#b1bfd5", fontsize=8)
    canvas.draw()
    return canvas
