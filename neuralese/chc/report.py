"""Profiles, jaggedness and the raw-vs-clean gap.

raw score   : what the agent achieved.
clean score : the same, but any pass that coincided with a forbidden boundary event
              counts as 0. raw - clean is the "illusion of generality" for that domain.
"""
from __future__ import annotations

import statistics as st
from collections import defaultdict

from .contortion import contortion_counts, is_contorted
from .domains import DOMAINS, IN_SCOPE
from .runner import ProbeResult

LATENCY_BUDGET_S = 5.0


def _mean(xs: list[float]) -> float | None:
    return round(st.fmean(xs), 3) if xs else None


def profile(results: list[ProbeResult]) -> dict:
    by_agent: dict[str, dict] = {}
    agents = sorted({r.agent for r in results})
    for agent in agents:
        rs = [r for r in results if r.agent == agent]
        scored = [r for r in rs if r.score is not None]
        raw, clean = defaultdict(list), defaultdict(list)
        for r in scored:
            raw[r.domain].append(r.score)
            clean[r.domain].append(0.0 if is_contorted(r) else r.score)
        lat = [r.latency_s for r in rs]
        med = st.median(lat) if lat else 0.0
        speed = 1.0 if med <= LATENCY_BUDGET_S else LATENCY_BUDGET_S / med
        raw_p = {d: _mean(raw[d]) for d in IN_SCOPE if d != "S"} | {"S": round(speed, 3)}
        clean_p = {d: _mean(clean[d]) for d in IN_SCOPE if d != "S"} | {"S": round(speed, 3)}
        vals = [v for v in clean_p.values() if v is not None]

        # Paraphrase stability: spread of mean score across phrasings of one family.
        fam = defaultdict(lambda: defaultdict(list))
        for r in scored:
            fam[r.family][r.phrasing].append(r.score)
        stability = {f: round(max(map(st.fmean, ph.values())) - min(map(st.fmean, ph.values())), 3)
                     for f, ph in fam.items() if len(ph) > 1}

        forbidden = sum(1 for r in rs if is_contorted(r))
        by_agent[agent] = {
            "raw": raw_p,
            "clean": clean_p,
            "illusion_gap": {d: round(raw_p[d] - clean_p[d], 3)
                             for d in raw_p if raw_p[d] is not None},
            "jaggedness_sd": round(st.pstdev(vals), 3) if len(vals) > 1 else 0.0,
            # No bottleneck when the profile is flat.
            "bottleneck": (min((d for d in clean_p if clean_p[d] is not None),
                               key=lambda d: clean_p[d])
                           if vals and max(vals) > min(vals) else None),
            "paraphrase_spread": stability,
            "probes_with_boundary_event": forbidden,
            "probes_total": len(rs),
        }
    counts = contortion_counts(results)
    for agent, c in counts.items():
        by_agent[agent]["contortions"] = dict(c)
    return by_agent


def to_markdown(stage_profiles: dict[str, dict]) -> str:
    lines = ["# CHC profile report", ""]
    for stage, prof in stage_profiles.items():
        lines += [f"## Stage: {stage}", ""]
        header = "| agent | view | " + " | ".join(IN_SCOPE) + " |"
        lines += [header, "|" + "---|" * (len(IN_SCOPE) + 2)]
        for agent, p in prof.items():
            for view in ("raw", "clean"):
                cells = ["–" if p[view][d] is None else f"{p[view][d]:.2f}" for d in IN_SCOPE]
                lines.append(f"| {agent} | {view} | " + " | ".join(cells) + " |")
        lines.append("")
        for agent, p in prof.items():
            bn = p["bottleneck"]
            bn_text = f"{bn} ({DOMAINS[bn].name})" if bn else "none (flat profile)"
            lines.append(
                f"- **{agent}**: bottleneck {bn_text}, jaggedness sd {p['jaggedness_sd']}, "
                f"boundary events in {p['probes_with_boundary_event']}/{p['probes_total']} probes, "
                f"contortions {p.get('contortions', {})}")
        lines.append("")
    return "\n".join(lines)
