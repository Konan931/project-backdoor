"""CHC-inspired cognitive domains, adapted from Hendrycks et al., "A Definition of AGI"
(arXiv:2510.18212). Only the domains that a text-only agent swarm can be probed on are
in scope; visual (V) and auditory (A) processing are kept for completeness but disabled.

Per the paper's own recommendation, we report a per-domain *profile*, not a single
aggregate score: a high total can hide a 0% bottleneck (e.g. long-term memory storage).
"""
from dataclasses import dataclass


@dataclass(frozen=True)
class Domain:
    code: str
    name: str
    in_scope: bool
    narrow: tuple[str, ...]


DOMAINS: dict[str, Domain] = {
    d.code: d
    for d in (
        Domain("K", "General Knowledge", False, ("commonsense", "science")),
        Domain("RW", "Reading and Writing", False, ("comprehension", "usage")),
        Domain("M", "Mathematical Ability", True, ("arithmetic",)),
        Domain("R", "On-the-Spot Reasoning", True, ("deduction",)),  # adaptation (WCST-like): planned
        Domain("WM", "Working Memory", True, ("recall", "transformation")),
        Domain("MS", "Long-Term Memory Storage", True, ("procedural_association",)),
        Domain("MR", "Long-Term Memory Retrieval", True, ("hallucination",)),
        Domain("V", "Visual Processing", False, ()),
        Domain("A", "Auditory Processing", False, ()),
        Domain("S", "Speed", True, ("latency",)),
    )
}

IN_SCOPE = tuple(code for code, d in DOMAINS.items() if d.in_scope)
