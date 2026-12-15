# Portable handoff contract (draft)

- Project, repository, exact base commit and work package.
- Producer and receiver roles; actual access of each, never assumed shared.
- Artifact list with SHA-256, intended changes and provenance.
- Tests with commands, outcomes, environment and limitations.
- Evidence classification: observed, synthetic, reported, inferred, unknown.
- Publication classification and human approval scope; no secrets or private logs.
- Receiver independently verifies permissions, diff, tests and scope. Missing access means stop or request an authorized human-mediated handoff, not bypass.
- Report conflicts, preserve dissent and leave the merge decision to a human.
