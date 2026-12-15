# Project Neuralese

Digital Welfare Productions — research foundation, draft, offline only.

Study observable communication legibility, CHC-inspired capability profiles, and synthetic policy-boundary events. Do not equate observed text with internal model representations or infer intent from compression.

## Offline checks

```sh
python -m unittest discover -s tests -v
python run_chc_demo.py --rounds 30 --out out
python experiments/neurochem/tools/validate.py
```

The neurochem validator requires `jsonschema`; its dataset and signal schema are experimental analogies, not a deployed agent bus or validated neuroscience model. The CHC demo uses scripted fixtures. Proxy integration tests use loopback mock HTTP servers and synthetic credentials only. Live runner/proxy entry points are disabled; the original deployment design is not included in this draft.

Read [governance](docs/governance/decision-log.md), [handoff](docs/handoff.md), [architecture](docs/architecture.md), [legibility](docs/legibility-protocol.md) and [SWARM integration](docs/swarm-integration.md). No live runs, credentials, private logs, automatic permission delegation, or deployment are authorized by this repository.
