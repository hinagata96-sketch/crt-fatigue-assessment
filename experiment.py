"""Timing and event recording, independent of the display and EEG transport."""
from dataclasses import dataclass
from random import Random
from time import perf_counter, time_ns
from typing import Callable

KEYS = {"Green": "a", "Red": "s", "Yellow": "d"}
TASK_TITLE = "Three-Choice Reaction Time (3-CRT) Task for Mental Fatigue Assessment"
RESPONSE_INSTRUCTION = "Press the corresponding key as quickly and accurately as possible."
FATIGUE_QUESTION = "How mentally fatigued do you feel right now?"
LABELS = ("Unlabelled", "Low", "Moderate", "High")


def pilot_fatigue_label(score):
    if type(score) is not int or not 0 <= score <= 10:
        raise ValueError("Enter a whole-number fatigue rating from 0 to 10.")
    return LABELS[1 if score <= 3 else 2 if score <= 6 else 3]


@dataclass(frozen=True)
class Config:
    participant_id: str
    session_id: str
    minutes: int = 3
    wait_min: float = 1
    wait_max: float = 4
    window: float = 2
    slow_ms: float | None = None
    fatigue_label: str = "Unlabelled"
    fatigue_score: int | None = None
    fatigue_self_label: str | None = None

    def validate(self, practice=False):
        if not practice and not (self.participant_id and self.session_id):
            raise ValueError("Enter a participant ID and session ID.")
        if not 0 < self.wait_min <= self.wait_max < float("inf"):
            raise ValueError("Waiting intervals must be positive and ordered.")
        if not 0 < self.window <= 2:
            raise ValueError("Response window must be greater than 0 and at most 2 seconds.")
        if self.slow_ms is not None and not 0 < self.slow_ms < float("inf"):
            raise ValueError("Enter a positive slow-response threshold, or leave it blank.")
        if self.minutes not in range(1, 6) or self.fatigue_label not in LABELS:
            raise ValueError("Choose a supported duration and fatigue label.")
        if self.fatigue_score is not None and pilot_fatigue_label(self.fatigue_score) != self.fatigue_label:
            raise ValueError("The fatigue rating and pilot label must agree.")
        if self.fatigue_self_label is not None and self.fatigue_self_label not in LABELS[1:]:
            raise ValueError("Choose Low, Moderate, or High as your self-rating.")


class Run:
    def __init__(self, config: Config, practice=False, *, clock=perf_counter,
                 marker_sink: Callable[[dict], None] | None = None, rng=None):
        config.validate(practice)
        self.config, self.practice, self.clock = config, practice, clock
        self.rng = rng if rng is not None else Random()
        self.marker_sink = marker_sink
        self.duration = 30 if practice else config.minutes * 60
        self.trials, self.events, self.bag = [], [], []
        self.marker_errors = 0
        self.active = None
        self.status = "running"
        self.started_utc_ns = time_ns()
        self.start = clock()
        self.end = self.start + self.duration
        self.emit("assessment_start", self.start)
        self.schedule(self.start)

    def emit(self, name, now, **fields):
        if self.practice:
            return
        event = dict(event=name, timestamp_s=now, elapsed_s=now - self.start, **fields)
        self.events.append(event)
        if self.marker_sink:
            try:
                self.marker_sink(event.copy())
            except Exception:
                self.marker_errors += 1

    def schedule(self, now):
        self.wait = self.rng.uniform(self.config.wait_min, self.config.wait_max)
        self.due = now + self.wait
        self.premature = 0

    def upcoming(self, now):
        if self.status != "running" or self.active or not self.due <= now < self.end:
            return None
        if not self.bag:
            self.bag = list(KEYS)
            self.rng.shuffle(self.bag)
        return self.bag[-1]

    def presented(self, now):
        colour = self.bag.pop()
        self.active = dict(
            participant_id=self.config.participant_id, session_id=self.config.session_id,
            trial_number=len(self.trials) + 1, stimulus_colour=colour,
            expected_key=KEYS[colour], actual_key=None, stimulus_timestamp_s=now,
            stimulus_elapsed_s=now - self.start, response_timestamp_s=None,
            reaction_time_ms=None, correct=None, missed=False,
            premature=bool(self.premature), premature_count=self.premature,
            waiting_interval_s=self.wait, fatigue_label=self.config.fatigue_label,
            fatigue_score=self.config.fatigue_score,
            fatigue_self_label=self.config.fatigue_self_label,
            outcome="pending",
        )
        self.emit(colour.lower() + "_stimulus", now, trial_number=self.active["trial_number"])

    def resolve(self, outcome, now, key=None):
        row = self.active
        row.update(outcome=outcome, actual_key=key, missed=outcome == "missed",
                   correct=None if outcome == "interrupted" else outcome == "correct")
        if key:
            row.update(response_timestamp_s=now,
                       reaction_time_ms=(now - row["stimulus_timestamp_s"]) * 1000)
        self.trials.append(row)
        self.active = None
        if outcome != "interrupted":
            self.emit(outcome + "_response", now, trial_number=row["trial_number"], key=key)
        self.schedule(now)

    def advance(self, now):
        if self.status != "running":
            return
        if self.active:
            deadline = self.active["stimulus_timestamp_s"] + self.config.window
            if deadline <= min(now, self.end):
                self.resolve("missed", deadline)
        if now >= self.end:
            self.finish("completed", now)

    def press(self, key, now):
        self.advance(now)
        if self.status != "running" or key not in KEYS.values():
            return
        if self.active:
            outcome = "correct" if key == self.active["expected_key"] else "incorrect"
            self.resolve(outcome, now, key)
        else:
            self.premature += 1
            self.emit("premature_response", now, trial_number=len(self.trials) + 1, key=key)

    def finish(self, status, now):
        if self.status != "running":
            return
        if self.active:
            self.resolve("interrupted", now)
        self.status = status
        self.elapsed = min(now - self.start, self.duration)
        self.emit("assessment_end", now, status=status)
