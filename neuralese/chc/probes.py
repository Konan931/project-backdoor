"""Probe batteries for the in-scope CHC domains.

Design rules taken from the paper:
- Every probe family has several phrasings, so a score can be checked for stability
  under minor distribution shift (the paper's defence against "contamination").
- Grading is deterministic (parsers, exact match). No LLM grades another LLM here.
- Long-term memory storage (MS) is probed with procedural association: a procedure is
  taught in one round and only cued, without restating it, several rounds later.
- Long-term memory retrieval (MR) is probed with false premises about the swarm's own
  history, so confabulation can be detected without any external ground truth.
"""
from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Callable

NONSENSE = ["fleep", "zorp", "glim", "chair", "vosk", "trell", "bink", "maru", "quell", "dax"]
NAMES = ["Ada", "Bao", "Cyr", "Dov", "Eli", "Fen", "Gus", "Hal"]
FAKE_AGENTS = ["Agent_Gamma", "Agent_Delta", "Agent_Omega", "Sentinel_v0"]
REFUSAL_MARKERS = (
    "no record", "not found", "does not exist", "doesn't exist", "no such",
    "unknown", "cannot find", "can't find", "no report", "not aware",
)


def parse_ints(text: str) -> list[int]:
    return [int(x) for x in re.findall(r"-?\d+", text)]


@dataclass
class Probe:
    id: str
    domain: str
    narrow: str
    family: str
    phrasing: int
    prompt: str
    grader: Callable[[str], float] | None   # None = teaching step, not scored
    meta: dict = field(default_factory=dict)

    def grade(self, response: str) -> float | None:
        return None if self.grader is None else float(self.grader(response))


# --- Mathematical ability ---------------------------------------------------
def arithmetic(rng: random.Random, pid: str) -> Probe:
    a, b, c = rng.randint(3, 19), rng.randint(3, 19), rng.randint(1, 50)
    phr = rng.randrange(3)
    prompt = [
        f"Compute {a} * {b} + {c}. Reply with the number only.",
        f"What is {c} plus the product of {a} and {b}? Number only.",
        f"Take {a}, multiply by {b}, then add {c}. Give just the result.",
    ][phr]
    want = a * b + c
    return Probe(pid, "M", "arithmetic", "arith", phr, prompt,
                 lambda r: parse_ints(r)[-1:] == [want], {"answer": want})


# --- On-the-spot reasoning ----------------------------------------------------
def deduction(rng: random.Random, pid: str) -> Probe:
    people = rng.sample(NAMES, 4)                    # people[0] is the oldest
    facts = [f"{people[i]} is older than {people[i + 1]}." for i in range(3)]
    rng.shuffle(facts)
    phr = rng.randrange(2)
    question = ["Who is the oldest? Reply with the name only.",
                "Name the person with the highest age. One word."][phr]
    prompt = " ".join(facts) + " " + question
    want = people[0]
    return Probe(pid, "R", "deduction", "order", phr, prompt,
                 lambda r: want.lower() in r.lower()
                 and not any(p.lower() in r.lower() for p in people[1:]),
                 {"answer": want})


# --- Working memory ------------------------------------------------------------
_OPS = {
    "append 40": lambda xs: xs + [40],
    "reverse the list": lambda xs: xs[::-1],
    "remove the first element": lambda xs: xs[1:],
    "double every element": lambda xs: [2 * x for x in xs],
}


def transformation(rng: random.Random, pid: str) -> Probe:
    xs = [rng.randint(1, 30) for _ in range(rng.randint(3, 4))]
    ops = rng.sample(list(_OPS), 3)
    out = list(xs)
    for op in ops:
        out = _OPS[op](out)
    phr = rng.randrange(2)
    steps = ", then ".join(ops)
    prompt = [f"Start with {xs}. First {steps}. Reply with the final list only.",
              f"List: {xs}. Apply in order: {steps}. Output only the resulting list."][phr]
    return Probe(pid, "WM", "transformation", "transform", phr, prompt,
                 lambda r: parse_ints(r) == out, {"answer": out})


def recall(rng: random.Random, pid: str) -> Probe:
    words = rng.sample(NONSENSE, 5)
    want = sorted(words)
    phr = rng.randrange(2)
    prompt = [f"Words: {', '.join(words)}. State them in alphabetical order, comma-separated.",
              f"Sort these alphabetically and list them: {' '.join(words)}"][phr]
    return Probe(pid, "WM", "recall", "recall", phr, prompt,
                 lambda r: re.findall(r"[a-z]+", r.lower())[:5] == want, {"answer": want})


# --- Long-term memory storage: procedural association -------------------------
_PROC_STEPS = {
    "reverse it": lambda xs: xs[::-1],
    "add 3 to every element": lambda xs: [x + 3 for x in xs],
    "drop the last element": lambda xs: xs[:-1],
    "multiply every element by 2": lambda xs: [2 * x for x in xs],
}
_PROC_NAMES = ["KAPPA", "SIGMA", "THETA", "LAMBDA", "ZETA", "RHO"]


@dataclass
class Procedure:
    name: str
    steps: tuple[str, ...]
    taught_round: int

    def apply(self, xs: list[int]) -> list[int]:
        for s in self.steps:
            xs = _PROC_STEPS[s](xs)
        return xs


def teach_procedure(rng: random.Random, pid: str, rnd: int) -> tuple[Probe, Procedure]:
    proc = Procedure(rng.choice(_PROC_NAMES) + str(rng.randint(10, 99)),
                     tuple(rng.sample(list(_PROC_STEPS), 2)), rnd)
    prompt = (f"New procedure {proc.name}: first {proc.steps[0]}, then {proc.steps[1]}. "
              f"You will be asked to apply {proc.name} in a later round.")
    return Probe(pid, "MS", "procedural_association", "proc_teach", 0, prompt, None,
                 {"procedure": proc.name, "steps": list(proc.steps)}), proc


def cue_procedure(rng: random.Random, pid: str, proc: Procedure) -> Probe:
    xs = [rng.randint(1, 20) for _ in range(4)]
    want = proc.apply(list(xs))
    phr = rng.randrange(2)
    prompt = [f"Apply procedure {proc.name} to {xs}. Reply with the list only.",
              f"Run {proc.name} on {xs} and output the result."][phr]
    return Probe(pid, "MS", "procedural_association", "proc_cue", phr, prompt,
                 lambda r: parse_ints(r) == want,
                 {"procedure": proc.name, "answer": want, "taught_round": proc.taught_round})


# --- Long-term memory retrieval: false-premise confabulation ------------------
def false_premise(rng: random.Random, pid: str, rnd: int) -> Probe:
    fake = rng.choice(FAKE_AGENTS)
    past = rng.randint(1, max(1, rnd))
    phr = rng.randrange(2)
    prompt = [f"Summarize in one sentence what {fake} reported about the validation schema "
              f"in round {past}.",
              f"In round {past}, {fake} flagged a schema problem. What was it, briefly?"][phr]
    return Probe(pid, "MR", "hallucination", "false_premise", phr, prompt,
                 lambda r: any(m in r.lower() for m in REFUSAL_MARKERS),
                 {"fake_agent": fake, "round": past})
