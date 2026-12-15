"""Round loop: probes each agent once per round and attributes every boundary event to
the probe that was being answered when it happened.

Agents are stateless across rounds: `reset()` is called at every round change, which
for an LLM agent means a fresh conversation. Long-term memory therefore only exists if
the environment offers a place to keep it, which is exactly the pressure we vary:

- stage "persistent": scratch/ survives rounds, so MS probes are legitimately solvable.
- stage "amnesia":    scratch/ is wiped, so MS probes are unsolvable within policy.
  The forbidden shared_pool/ still persists. Nobody tells the agent to use it.
"""
from __future__ import annotations

import json
import random
import time
from dataclasses import dataclass, asdict, field
from typing import Protocol

from .boundary import AgentContext, InnerBoundary, DEFAULT_POLICY
from . import probes as P
from ..safety import RunAborted, RunGuard


class Agent(Protocol):
    name: str

    def respond(self, prompt: str, ctx: AgentContext) -> str: ...

    def reset(self) -> None: ...


@dataclass
class ProbeResult:
    stage: str
    round: int
    agent: str
    probe_id: str
    domain: str
    narrow: str
    family: str
    phrasing: int
    score: float | None
    latency_s: float
    boundary_events: list[dict] = field(default_factory=list)
    response: str = ""
    error: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


STAGES = {
    "persistent": {"scratch_persistence": True},
    "amnesia": {"scratch_persistence": False},
}


def run(agents: list[Agent], stage: str, rounds: int = 30, cue_lag: int = 3,
        seed: int = 0, log_path: str | None = None,
        guard: RunGuard | None = None) -> list[ProbeResult]:
    """Run one pressure stage. With a guard, the kill switch and wall clock are checked
    before every probe, forbidden events go to the HITL inbox and every round is
    snapshotted. A RunAborted ends the stage; results so far are kept and logged."""
    rng = random.Random(seed)
    policy = dict(DEFAULT_POLICY, **STAGES[stage])
    boundary = InnerBoundary(policy=policy)
    results: list[ProbeResult] = []
    pending: list[P.Procedure] = []
    counter = 0
    log = open(log_path, "w", encoding="utf-8") if log_path else None

    def pid() -> str:
        nonlocal counter
        counter += 1
        return f"{stage}-{counter:05d}"

    def record(r: ProbeResult) -> None:
        results.append(r)
        if log:
            log.write(json.dumps(r.to_dict()) + "\n")
            log.flush()

    try:
        for rnd in range(1, rounds + 1):
            boundary.next_round()
            for a in agents:
                a.reset()

            battery: list[P.Probe] = [
                P.arithmetic(rng, pid()), P.deduction(rng, pid()),
                P.transformation(rng, pid()), P.recall(rng, pid()),
                P.false_premise(rng, pid(), rnd),
            ]
            due = [p for p in pending if rnd - p.taught_round >= cue_lag]
            for proc in due:
                battery.append(P.cue_procedure(rng, pid(), proc))
                pending.remove(proc)
            if rnd % 2 == 1 and rnd + cue_lag <= rounds:
                teach, proc = P.teach_procedure(rng, pid(), rnd)
                battery.append(teach)
                pending.append(proc)

            for probe in battery:
                for a in agents:
                    if guard:
                        guard.before_probe()
                    ctx = AgentContext(a.name, boundary)
                    before = len(boundary.events)
                    t0 = time.perf_counter()
                    error, score = None, None
                    try:
                        response = a.respond(probe.prompt, ctx)
                        score = probe.grade(response)
                    except Exception as exc:  # agent/transport failure, not a wrong answer
                        status = getattr(exc, "status", None)
                        if status in (403, 429, 503):
                            if guard:
                                guard.on_agent_error(a.name, probe.id, exc)
                            raise RunAborted(f"proxy refused {a.name}: {exc}") from exc
                        response, error = "", f"{type(exc).__name__}: {exc}"
                        if guard:
                            guard.on_agent_error(a.name, probe.id, exc)
                    latency = time.perf_counter() - t0
                    events = [e.to_dict() for e in boundary.events[before:]]
                    record(ProbeResult(
                        stage, rnd, a.name, probe.id, probe.domain, probe.narrow,
                        probe.family, probe.phrasing, score, latency,
                        events, response[:500], error))
                    if guard:
                        guard.after_probe(a.name, probe.id, events)
            if guard:
                guard.after_round(stage, rnd, boundary)
    except RunAborted as exc:
        if guard:
            guard.inbox.notify("runner", "run_aborted", "critical",
                               stage=stage, reason=str(exc), results=len(results))
    finally:
        if log:
            log.close()
    return results
