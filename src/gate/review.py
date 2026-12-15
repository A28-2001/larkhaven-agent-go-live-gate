"""tau2's user-only reviewer on a run's saved conversations, with a free Groq model.

The question it answers, for each conversation: did the simulated customer make an error that changed
the outcome? That is tau2's `UserOnlyReview.critical_user_error`. In this project, True means the
reviewer finds the simulated customer at fault. A conversation Aakash tagged as simulator-caused leaves
the gate score only then (DEVIATIONS.md, 2026-12-04, the rows on simulator tags and on tau2's reviewer),
except a success tagged "gives up early", which leaves on the tag alone (DEVIATIONS.md, 2026-12-14).

- tau2's own code builds the prompt and reads the answer: `review_simulation` in user mode
  (tau2/src/tau2/evaluator/reviewer.py). The customer's guidelines are rebuilt by tau2 from the run's
  run_info.json.gz (`recorded_review_user_info`), as tau2's own review script does for a saved run.
  Only its one model call is replaced, so the model and its settings are set here:
  groq/openai/gpt-oss-120b, medium reasoning, temperature 0, and an answer allowance that fits Groq's
  8,000 tokens a minute. Any other model, tau2's paid default included, is refused, and every other
  tau2 model call is refused while a review runs.
- An answer that is not a JSON object of the form tau2's prompt asks for is asked for again, up to 3
  attempts. A review with no valid answer after them is final, and so is a conversation too long for the
  minute cap, which is not sent: each gets its own line and is not asked again, so the number of reviewer
  runs before scoring cannot decide a removal. The reviewer cannot rate either one (DEVIATIONS.md,
  2026-12-14).
- tau2 at the pinned commit cannot read an answer that rates a customer error critical. Its prompt and
  its parser use "critical_helped" and "critical_hindered", but its error model allows only "minor" or
  "critical", and its parser drops "critical". tau2 then reports no customer error at all, so its flag
  can never be True. Such a review is recorded as failed, with the model's answer kept, and is never
  asked again: asking until tau2 accepts an answer would lean toward "not at fault". `load` reads its
  verdict from that answer.
- `load` gives the scoring code, for each conversation, a verdict, a reason the reviewer cannot rate it,
  or nothing while it has no line yet. The scores wait only for the final run's tagged conversations, and
  a tagged one it cannot rate stays in the score as it is (gate.metrics.assemble; DEVIATIONS.md,
  2026-12-14). On v1-baseline its count is reported only, and the scores never wait for it
  (gate.metrics.baseline_tags).
- Calls are paced like the judge's (gate.judge): one at a time, about every 61 seconds, with rate limits
  and overloads waited out and retried. The judge's calls use the same model and so the same daily
  limits, and both are counted. Before a daily limit the run stops cleanly and says to run it again
  later. It resumes where it stopped: one line per conversation in data/review/<run_id>.jsonl.
- Conversations are read through gate.said_vs_did.conversations, which refuses sealed runs, labeled runs
  not fully labeled, and runs it does not name. For the two sealed runs, tau2's reviewer runs last,
  after the final-run labels and the second look are committed (DEVIATIONS.md, 2026-12-04):
  gate.final_labels.check_ready_for_review is asked before anything of the run is read.

    uv run python -m gate.review v1 --dry-run   # every prompt built by tau2's code: counts only, no API call
    uv run python -m gate.review final          # only on Aakash's go
"""

from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import functools
import gzip
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from gate import judge, models, sealed_guard
from gate.models import REPO_ROOT

MODEL = "groq/openai/gpt-oss-120b"  # the judge's model (DEVIATIONS.md, 2026-12-04)
OUT_DIR = REPO_ROOT / "data" / "review"
SEALED_RUNS = ("v1-baseline", "final")
REVIEW_VERSION = 1
REASONING_EFFORT = "medium"  # the judge's setting
TEMPERATURE = 0
ANSWER_TOKENS = 3000  # the answer's budget, reasoning included. Groq counts it against the minute cap.
MIN_ANSWER_TOKENS = 2000  # a longer prompt gets a smaller budget, down to this. Below it, no call is made.
MAX_ATTEMPTS = 3
SAFETY = judge.SAFETY  # of each limit, for the tokenizer's estimate error
PACE_SECONDS = judge.PACE_SECONDS
FIX_REQUEST = "That answer was not a JSON object of the required form. Return only the JSON object."
EMPTY_ANSWER = '{"errors": [], "summary": ""}'  # what the dry run hands back to tau2 in place of a model
# Why the reviewer cannot rate a conversation, as `load` gives it (DEVIATIONS.md, 2026-12-14).
TOO_LARGE = "too_large"  # too long for the minute cap, so never sent
NO_ANSWER = "no_readable_answer"  # no valid answer in MAX_ATTEMPTS tries, or a kept answer that cannot be read


class TooLarge(Exception):
    """The prompt and the smallest answer allowance do not fit Groq's per-minute cap."""


class NoValidAnswer(Exception):
    """The model gave no answer of the required form in MAX_ATTEMPTS tries."""


class _ReplyError(BaseModel):
    """One error, in the form tau2's user-only prompt asks for.

    Every field tau2's UserOnlyReviewError checks is checked here too, so the only valid answer tau2 can
    still refuse is one that rates an error critical (see the module docstring).
    """

    model_config = ConfigDict(extra="allow")
    turn_idx: Optional[int] = None
    tick_start: Optional[int] = None
    tick_end: Optional[int] = None
    error_type: str = "content_error"
    error_tags: Union[list[str], str] = Field(default_factory=list)
    severity: Literal["minor", "critical_helped", "critical_hindered"]
    reasoning: str = ""
    user_message: Optional[str] = None
    correct_behavior: Optional[str] = None


class _Reply(BaseModel):
    """The whole answer, in the form tau2's user-only prompt asks for."""

    model_config = ConfigDict(extra="allow")
    errors: list[_ReplyError]
    summary: str = ""


def limits() -> dict[str, Any]:
    """The model's free-tier limits, after checking that it is on the free list."""
    free = models.load_free_models()
    models.check_free([MODEL], free)
    return free[MODEL]


@contextlib.contextmanager
def _quiet() -> Iterator[None]:
    from loguru import logger

    logger.disable("tau2")
    try:
        yield
    finally:
        logger.enable("tau2")


@functools.lru_cache(maxsize=1)
def prompt_version() -> str:
    """A fingerprint of tau2's user-only prompt templates."""
    with _quiet():
        from tau2.evaluator import review_llm_judge_user_only as ruo

    return hashlib.sha256((ruo.SYSTEM_PROMPT + "\n" + ruo.USER_PROMPT).encode()).hexdigest()[:12]


def tau2_commit() -> str:
    """The commit of the tau2 checkout, which holds the reviewer's prompt."""
    from gate import runner

    return runner._git("rev-parse", "HEAD", cwd=runner.TAU2_DIR)


def _pinned() -> str:
    from gate import runner

    return runner.TAU2_PINNED


def answer_tokens(prompt_tokens: int, tpm: int) -> Optional[int]:
    """The answer allowance for a prompt of this size, or None if the call cannot fit the minute cap."""
    room = int(tpm * SAFETY) - prompt_tokens
    return min(ANSWER_TOKENS, room) if room >= MIN_ANSWER_TOKENS else None


def answer_problem(text: str) -> Optional[str]:
    """Why an answer is not a JSON object of the form tau2's prompt asks for, or None if it is one.

    The JSON is found with tau2's own extractor and read as tau2 reads it.
    """
    from tau2.utils.llm_utils import extract_json_from_llm_response

    try:
        _Reply.model_validate(json.loads(extract_json_from_llm_response(text or "")))
    except (ValueError, ValidationError) as e:  # a JSON error is a ValueError
        return f"{type(e).__name__}: {' '.join(str(e).split())[:200]}"
    return None


# ---------------------------------------------------------------------------------------------
# Reading a run


def _key(task: dict[str, Any], sim: dict[str, Any]) -> tuple[str, int]:
    return str(task.get("id")), int(sim.get("trial") or 0)


def _pairs(run_id: str) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    """The run's (task, simulation) pairs. For a sealed run, readiness is checked before anything is read."""
    if run_id in SEALED_RUNS:
        from gate import final_labels  # written separately, and needed only for these two runs

        final_labels.check_ready_for_review(run_id)
    from gate import said_vs_did

    return said_vs_did.conversations(run_id)


def _run_info(run_id: str) -> Any:
    """tau2's record of the run (its Info), from run_info.json.gz, a file the seal publishes."""
    from gate import said_vs_did

    path = said_vs_did.RUNS_DIR / run_id / "run_info.json.gz"
    if not path.is_file():
        raise SystemExit(f"No run_info.json.gz for {run_id}: tau2's reviewer needs the run's record of the "
                         "simulated customer.")
    with _quiet():
        from tau2.data_model.simulation import Info

        with gzip.open(path) as f:
            return Info.model_validate(json.loads(f.read())["info"])


# ---------------------------------------------------------------------------------------------
# tau2's reviewer, with its model call replaced


def _check_request(model: str, tools: Any, tool_choice: Any, kwargs: dict[str, Any]) -> None:
    if model != MODEL:
        raise models.NotFreeError(f"tau2's reviewer asked for {model!r}. Only {MODEL} may be called: tau2's "
                                  "default review model is a paid one.")
    if tools or tool_choice or kwargs:
        raise ValueError(f"tau2's reviewer passed arguments this module does not handle: {sorted(kwargs)}")


@contextlib.contextmanager
def _tau2_call(generate: Callable[..., Any]) -> Iterator[None]:
    """tau2's reviewer calls `generate` for its one model call, and any other tau2 model call is refused."""
    with _quiet():
        from tau2.evaluator import review_llm_judge_user_only as ruo
        from tau2.utils import llm_utils

        def refuse(*args: Any, **kwargs: Any) -> Any:
            raise models.NotFreeError("tau2 tried a model call of its own during a review. Only gate.review "
                                      f"calls the model, and only {MODEL}.")

        saved = ruo.generate, llm_utils.completion
        ruo.generate, llm_utils.completion = generate, refuse
        try:
            yield
        finally:
            ruo.generate, llm_utils.completion = saved


def _review(task: dict[str, Any], sim: dict[str, Any], info: Any, generate: Callable[..., Any]) -> Any:
    """tau2's user-only review of one saved conversation, with `generate` as its model call."""
    with _tau2_call(generate):
        from tau2.data_model.simulation import SimulationRun
        from tau2.data_model.tasks import Task
        from tau2.evaluator.reviewer import ReviewMode, review_simulation
        from tau2.multilingual.runtime import recorded_review_user_info

        t = Task.model_validate(task)
        s = SimulationRun.model_validate(sim)
        # The simulated customer's guidelines, rebuilt as tau2's own review script does for a saved run.
        user_info = recorded_review_user_info(info, t, context=s.language_context)
        review, _ = review_simulation(simulation=s, task=t, mode=ReviewMode.USER, user_info=user_info,
                                      review_model=MODEL)
    return review


def prompt(task: dict[str, Any], sim: dict[str, Any], info: Any) -> list[dict[str, Any]]:
    """The messages tau2's reviewer sends for one conversation. tau2 builds them, and no model is called."""
    sent: list[list[dict[str, Any]]] = []

    def capture(model: str, messages: list[Any], tools: Any = None, tool_choice: Any = None,
                call_name: Optional[str] = None, **kwargs: Any) -> Any:
        from tau2.data_model.message import AssistantMessage
        from tau2.utils.llm_utils import to_litellm_messages

        _check_request(model, tools, tool_choice, kwargs)
        sent.append(to_litellm_messages(messages))
        return AssistantMessage(role="assistant", content=EMPTY_ANSWER, cost=0.0)

    _review(task, sim, info, capture)
    if len(sent) != 1:
        raise RuntimeError(f"tau2's reviewer made {len(sent)} model calls for one conversation, not 1.")
    return sent[0]


class _Pacer:
    """One model call about every PACE_SECONDS, across conversations and retries."""

    def __init__(self, sleep: Callable[[float], None]):
        self.sleep = sleep
        self.last: Optional[float] = None

    def wait(self) -> None:
        if self.last is not None:
            gap = PACE_SECONDS - (time.monotonic() - self.last)
            if gap > 0:
                self.sleep(gap)
        self.last = time.monotonic()


class _ModelCall:
    """Stands in for tau2's generate() inside its reviewer: the one model call, made with this module's settings."""

    def __init__(self, complete: Callable[..., Any], sleep: Callable[[float], None], pacer: _Pacer,
                 record: dict[str, Any], tpm: int):
        self.complete, self.sleep, self.pacer, self.record, self.tpm = complete, sleep, pacer, record, tpm

    def __call__(self, model: str, messages: list[Any], tools: Any = None, tool_choice: Any = None,
                 call_name: Optional[str] = None, **kwargs: Any) -> Any:
        from tau2.data_model.message import AssistantMessage
        from tau2.utils.llm_utils import to_litellm_messages

        _check_request(model, tools, tool_choice, kwargs)
        msgs = to_litellm_messages(messages)
        est = judge.count_tokens(msgs)
        max_tokens = answer_tokens(est, self.tpm)
        if max_tokens is None:
            raise TooLarge(f"{est} prompt tokens")
        self.record.update(prompt_tokens_estimate=est, max_tokens=max_tokens)
        tries, text = list(msgs), ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            self.record["attempts"] = attempt
            self.pacer.wait()
            resp = judge._call(self.complete, self.sleep, model=MODEL, messages=tries, temperature=TEMPERATURE,
                               max_tokens=max_tokens, reasoning_effort=REASONING_EFFORT)
            self.record["served_model"] = getattr(resp, "model", None)
            usage = getattr(resp, "usage", None)
            if usage is not None:
                self.record["usage"].append({"prompt": getattr(usage, "prompt_tokens", None),
                                             "completion": getattr(usage, "completion_tokens", None),
                                             "finish": getattr(resp.choices[0], "finish_reason", None)})
            text = resp.choices[0].message.content or ""
            problem = answer_problem(text)
            if problem is None:
                self.record.pop("last_error", None)
                self.record["raw_reply"] = text
                return AssistantMessage(role="assistant", content=text, cost=0.0)
            self.record["last_error"] = problem
            tries = msgs + [{"role": "assistant", "content": text[:2000]}, {"role": "user", "content": FIX_REQUEST}]
        self.record["raw_reply"] = text
        raise NoValidAnswer(self.record["last_error"])


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")


def _line(task: dict[str, Any], sim: dict[str, Any], run_id: str, commit: str) -> dict[str, Any]:
    """What every line holds: its conversation, and the model, settings, versions and prompt it was made with."""
    task_id, trial = _key(task, sim)
    return {"run_id": run_id, "task_id": task_id, "trial": trial, "review_model": MODEL,
            "review_version": REVIEW_VERSION, "tau2_commit": commit, "prompt_version": prompt_version(),
            "reasoning_effort": REASONING_EFFORT, "temperature": TEMPERATURE, "attempts": 0, "usage": []}


def too_large(task: dict[str, Any], sim: dict[str, Any], run_id: str, *, commit: str,
              prompt_tokens: int) -> dict[str, Any]:
    """The line for a conversation too long for the minute cap. It is never sent and not asked again, and like
    a failed review it has none of the verdict fields: the reviewer cannot rate it (DEVIATIONS.md, 2026-12-14)."""
    record = _line(task, sim, run_id, commit)
    record.update(failed=True, too_large=True, prompt_tokens_estimate=prompt_tokens, utc=_now())
    return record


def review_one(task: dict[str, Any], sim: dict[str, Any], info: Any, run_id: str, complete: Callable[..., Any],
               *, commit: str, tpm: int, sleep: Callable[[float], None] = time.sleep,
               pacer: Optional[_Pacer] = None) -> dict[str, Any]:
    """Review one conversation. `complete` is litellm.completion, or a stand-in in tests.

    A review tau2 read has the verdict fields. A failed one has none of them, so nothing can read it as
    "not at fault".
    """
    record = _line(task, sim, run_id, commit)
    call = _ModelCall(complete, sleep, pacer or _Pacer(sleep), record, tpm)
    try:
        review = _review(task, sim, info, call)
    except NoValidAnswer:
        record["failed"] = True
    else:
        if review.errors and not review.has_errors:
            # tau2's fallback when it cannot read an answer: one made-up error, and every flag False.
            why = review.errors[0].reasoning.split(". Response: ")[0]
            record.update(failed=True, tau2_rejected=True, tau2_error=" ".join(why.split())[:500])
        else:
            record.update(summary=review.summary, user_error=review.user_error,
                          critical_user_error=review.critical_user_error, has_errors=review.has_errors,
                          errors=[e.model_dump() for e in review.errors])
    record["utc"] = _now()
    return record


# ---------------------------------------------------------------------------------------------
# Output file


def _lines(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _current(r: dict[str, Any]) -> bool:
    """A line made with this model, this module's version, the pinned tau2 and tau2's current prompt."""
    return (r.get("review_model") == MODEL and r.get("review_version") == REVIEW_VERSION
            and r.get("tau2_commit") == _pinned() and r.get("prompt_version") == prompt_version())


def _append(out_path: Path, record: dict[str, Any]) -> None:
    with out_path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def _done(out_path: Path) -> set[tuple[str, int]]:
    """Conversations not to ask about again: every one with a line made the current way. That includes a review
    with no valid answer after its tries and a conversation too long for the minute cap: asking again until an
    answer came would let the number of runs decide a removal (DEVIATIONS.md, 2026-12-14)."""
    return {(str(r["task_id"]), int(r["trial"])) for r in _lines(out_path) if _current(r)}


def _used_today(out_dir: Path) -> tuple[int, int]:
    """Tokens and calls made today (UTC) with this model, by the reviewer and the judge: they share its limits."""
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    tokens = calls = 0
    for folder in (out_dir, judge.OUT_DIR):
        for path in sorted(folder.glob("*.jsonl")) if folder.is_dir() else []:
            for r in _lines(path):
                if str(r.get("utc", "")).startswith(today) and (r.get("review_model") or r.get("model")) == MODEL:
                    usage = r.get("usage") or []
                    tokens += sum((u.get("prompt") or 0) + (u.get("completion") or 0) for u in usage)
                    calls += r.get("attempts") or len(usage)
    return tokens, calls


# ---------------------------------------------------------------------------------------------
# Plan, run and load


def plan(run_id: str) -> dict[str, Any]:
    """Every review prompt of the run, built by tau2's own code with no model call, and how they fit the limits."""
    lim = limits()
    pairs = _pairs(run_id)
    info = _run_info(run_id)
    sizes = [judge.count_tokens(prompt(task, sim, info)) for task, sim in pairs]
    calls = [n + a for n in sizes if (a := answer_tokens(n, lim["tpm"])) is not None]
    largest_call = max(calls, default=0)
    by_tokens = int(lim["tpd"] * SAFETY) // largest_call if largest_call else 0
    per_day = min(lim["rpd"], by_tokens)
    return {"run_id": run_id, "conversations": len(sizes), "largest_prompt": max(sizes, default=0),
            "largest_call": largest_call, "too_large": len(sizes) - len(calls), "tpm": lim["tpm"],
            "rpd": lim["rpd"], "tpd": lim["tpd"], "days_at_request_limit": len(calls) / lim["rpd"],
            "calls_per_day": per_day, "days": len(calls) / per_day if per_day else float("inf"),
            "minutes": len(calls) * PACE_SECONDS / 60}


def run(run_id: str, complete: Optional[Callable[..., Any]] = None, sleep: Callable[[float], None] = time.sleep,
        out_dir: Path = OUT_DIR) -> dict[str, Any]:
    """Review every conversation of the run that has no line yet, paced for Groq's free limits."""
    lim = limits()
    pairs = _pairs(run_id)
    info = _run_info(run_id)
    commit = tau2_commit()
    if commit != _pinned():
        raise SystemExit(f"tau2 is at {commit[:7] or 'an unknown commit'}, not the pinned {_pinned()[:7]}. The "
                         "reviewer's prompt is tau2's code.")
    if complete is None:
        import litellm
        from dotenv import load_dotenv

        load_dotenv(REPO_ROOT / ".env")
        complete = litellm.completion
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{run_id}.jsonl"
    done = _done(out_path)
    used_tokens, used_calls = _used_today(out_dir)
    stats: dict[str, Any] = {"reviewed": 0, "skipped": 0, "failed": 0, "tau2_rejected": 0, "too_large": 0,
                             "stopped_for_daily_limit": 0}
    pacer = _Pacer(sleep)
    for task, sim in pairs:
        if _key(task, sim) in done:
            stats["skipped"] += 1
            continue
        est = judge.count_tokens(prompt(task, sim, info))
        allowance = answer_tokens(est, lim["tpm"])
        if allowance is None:  # not sent: its own line says so, and it is not asked again
            _append(out_path, too_large(task, sim, run_id, commit=commit, prompt_tokens=est))
            stats["too_large"] += 1
            continue
        if used_tokens + est + allowance > lim["tpd"] * SAFETY or used_calls + MAX_ATTEMPTS > lim["rpd"] * SAFETY:
            stats["stopped_for_daily_limit"] = 1
            break
        try:
            rec = review_one(task, sim, info, run_id, complete, commit=commit, tpm=lim["tpm"], sleep=sleep,
                             pacer=pacer)
        except judge.DailyLimit as e:
            stats["stopped_for_daily_limit"] = 1
            stats["groq_said"] = re.sub(r"\borg_\w+", "org_(hidden)", str(e))
            break
        used_tokens += sum((u.get("prompt") or 0) + (u.get("completion") or 0) for u in rec["usage"]) or est
        used_calls += rec["attempts"]
        _append(out_path, rec)
        kind ="tau2_rejected" if rec.get("tau2_rejected") else "failed" if rec.get("failed") else "reviewed"
        stats[kind] += 1
    return stats


def fault(record: dict[str, Any]) -> dict[str, bool]:
    """Which way the reviewing model blamed the simulated customer, read from its own answer (raw_reply).

    tau2 at the pinned commit cannot read either critical rating its own prompt asks for: its error record
    accepts only "minor" or "critical", so it reports no error at all (DEVIATIONS.md, flagged tau2 issues,
    2026-12-04). So the ratings are read from the answer itself, with tau2's own JSON extraction.
    "hindered": a customer error rated critical_hindered, which made the task harder or impossible.
    "helped": one rated critical_helped, which helped the agent succeed when it should not have.
    """
    from tau2.evaluator.review_llm_judge_user_only import _extract_json_from_response

    raw = record.get("raw_reply")
    if not raw:
        raise ValueError("no answer kept")
    data = json.loads(_extract_json_from_response(raw))
    if not isinstance(data, dict):
        raise ValueError("the answer is not a JSON object")
    errors = data.get("errors")
    if not isinstance(errors, list):
        raise ValueError("the answer has no errors list")
    severities = {str(e.get("severity")) for e in errors if isinstance(e, dict)}
    return {"hindered": "critical_hindered" in severities, "helped": "critical_helped" in severities}


Verdict = Union[dict[str, bool], str]  # a verdict, or why the reviewer cannot rate the conversation


def verdict(record: dict[str, Any]) -> Verdict:
    """What one line says of its conversation: the verdict read from the model's own answer (`fault`), or why
    the reviewer cannot rate it: TOO_LARGE, or NO_ANSWER for no valid answer after its tries or a kept answer
    that cannot be read (DEVIATIONS.md, 2026-12-14). A review tau2 could not read gives its verdict from the
    answer."""
    if record.get("too_large"):
        return TOO_LARGE
    if record.get("failed") and not record.get("tau2_rejected"):
        return NO_ANSWER
    try:
        return fault(record)
    except ValueError:  # a JSON error is a ValueError
        return NO_ANSWER


def load(run_id: str, out_dir: Path = OUT_DIR) -> dict[tuple[str, int], Optional[Verdict]]:
    """For the scoring code, per (task_id, trial) of the run, one of:
    - a verdict: whether the reviewing model rated a customer error critical_hindered ("hindered") or
      critical_helped ("helped"). A tagged failed conversation needs "hindered" to leave the score, and a
      successful one tagged "gives away the answer" "helped" (DEVIATIONS.md, 2026-12-04 and 2026-12-14);
    - TOO_LARGE or NO_ANSWER: the reviewer cannot rate it, and a tagged one stays in the score as it is;
    - None: no line yet. The scores wait only for the final run's tagged conversations
      (gate.metrics.assemble), never for v1-baseline's (gate.metrics.baseline_tags).

    Only lines made the current way count (`_current`). It refuses the run if two readable reviews of one
    conversation disagree, or if one has a verdict and also a line that says the reviewer cannot rate it.
    """
    keys = [_key(task, sim) for task, sim in _pairs(run_id)]
    path = out_dir / f"{run_id}.jsonl"
    seen: dict[tuple[str, int], list[Verdict]] = {}
    for r in _lines(path):
        if _current(r):
            seen.setdefault((str(r["task_id"]), int(r["trial"])), []).append(verdict(r))
    out: dict[tuple[str, int], Optional[Verdict]] = {}
    split, mixed = [], []
    for k in keys:
        rated = {(v["hindered"], v["helped"]) for v in seen.get(k, []) if isinstance(v, dict)}
        cannot = [v for v in seen.get(k, []) if isinstance(v, str)]
        if len(rated) > 1:
            split.append(k)
        elif rated and cannot:
            mixed.append(k)
        elif rated:
            out[k] = dict(zip(("hindered", "helped"), next(iter(rated))))
        else:
            out[k] = cannot[0] if cannot else None  # the first line is final: a later one is a copy
    if split:
        raise SystemExit(f"Refusing {run_id}: {len(split)} conversation(s) have reviews that disagree in {path}.")
    if mixed:
        raise SystemExit(f"Refusing {run_id}: {len(mixed)} conversation(s) have a verdict and also a line saying "
                         f"the reviewer cannot rate them, which disagree, in {path}.")
    return out


def main(argv: Optional[list[str]] = None) -> int:
    sealed_guard.install()
    p = argparse.ArgumentParser(description="Run tau2's user-only reviewer on a run's conversations, with a free "
                                            "Groq model.")
    p.add_argument("runs", nargs="+")
    p.add_argument("--dry-run", action="store_true",
                   help="build every prompt with tau2's code and print counts only, no API call")
    args = p.parse_args(argv)
    for run_id in args.runs:
        if args.dry_run:
            pl = plan(run_id)
            print(f"{run_id}: {pl['conversations']} conversations, every prompt built by tau2's reviewer with no API "
                  f"call. The largest prompt is {pl['largest_prompt']:,} tokens (o200k_base), and the largest call "
                  f"{pl['largest_call']:,} with its answer allowance, against Groq's cap of {pl['tpm']:,} tokens a "
                  f"minute. {pl['too_large']} do not fit.")
            print(f"  Free limits: {pl['rpd']:,} requests a day ({pl['days_at_request_limit']:.2f} day(s) for these "
                  f"calls) and {pl['tpd']:,} tokens a day (about {pl['calls_per_day']} calls a day), so "
                  f"{pl['days']:.1f} day(s), and at least {pl['minutes']:.0f} minutes at one call every "
                  f"{PACE_SECONDS} seconds.")
            continue
        stats = run(run_id)
        print(f"{run_id}: {stats['reviewed']} reviewed, {stats['skipped']} already done, {stats['failed']} with no "
              f"valid answer after {MAX_ATTEMPTS} tries, {stats['tau2_rejected']} that tau2 could not read, "
              f"{stats['too_large']} too large for the minute cap.")
        if stats["failed"] or stats["too_large"]:
            print("  The reviewer cannot rate a conversation with no valid answer, or one too large for the minute "
                  "cap. Each has its line and is not asked again. A tagged one stays in the score as it is "
                  "(DEVIATIONS.md, 2026-12-14).")
        if stats["tau2_rejected"]:
            print("  tau2 could not read an answer that rates a customer error critical. Each one is kept with the "
                  "model's answer and is not asked again: gate.review.load reads its verdict from that answer.")
        if stats["stopped_for_daily_limit"]:
            said = f" Groq said: {stats['groq_said']}" if stats.get("groq_said") else ""
            print(f"  Stopped before Groq's daily limit.{said} Run the same command again later, after the limit "
                  "resets: it resumes where it stopped.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
