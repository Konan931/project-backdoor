# neuralese-neurochem

Neurotransmitter graph as reference model and design vocabulary for Project Neuralese.
Status: **draft v0.1 - proposals only.** Ground rules, limits and interpretation are set by Konan (HITL).

## Contents

| Path | What |
|---|---|
| `data/bio_neurotransmitters.json` | Biological reference graph: 65 nodes, 73 typed edges (`member_of`, `precursor_of`, `function`, `acts_via`, `modulated_by`, `clinical_link`), contested claims flagged |
| `data/signal_mapping.json` | Metaphor layer: 16 Neuralese signals, each mapped to one transmitter, with transmission mode, fields, TTL ("reuptake") and caveats |
| `schema/neuralese_signal.schema.json` | JSON Schema (draft 2020-12) for the signal message envelope, incl. conditional rules |
| `examples/messages.json` | Valid and deliberately invalid example messages |
| `tools/validate.py` | Checks graph integrity, mapping <-> schema consistency, example messages |
| `tools/render_bio_map.py` | Renders the graph with Graphviz (`out/bio_map.png`, `.svg`, `.dot`) |

```bash
pip install jsonschema
python3 tools/validate.py
python3 tools/render_bio_map.py   # needs graphviz (dot)
```

## Why the re-render

The original mind map's content was fine. Its spring layout let arrows run behind unrelated
nodes and let nodes overlap, so connections were easy to misread. The Graphviz version uses a
column layout (root -> classes -> transmitters -> effects) with spline routing around nodes,
and adds edge types, biosynthesis chains, modes of action and an evidence flag.

## Roadmap (proposal)

1. **Mapping (done, v0.1 draft)** - signal vocabulary, schema, validator.
2. **Better biological model** - receptor layer (e.g. D1/D2, 5-HT subtypes, GABA-A/B, NMDA/AMPA),
   pathway layer (nigrostriatal, mesolimbic, locus coeruleus, raphe nuclei), co-transmission,
   sources per edge (citation field), evidence grade per edge.
3. **Metaphorical exchange in Neuralese** - message bus that implements the 16 signals, decay/TTL,
   per-agent "neurochemical state" vector on the dashboard, replayable logs.
4. **Non-biological counterpart** - same graph structure for artificial networks: activation
   functions, attention, gating, normalisation, residual paths, optimiser signals (gradient as
   "retrograde", learning rate as "modulator"), with explicit notes where the analogy breaks.

## Open HITL decisions

- Which signals may a subagent emit on its own, and which only the orchestrator?
- Release rules for `REFLEX_BLOCK`, `ESCALATE`, and any "caffeine" override of `FATIGUE`.
- Whether `DAMPEN` exists at all (risk: masking errors) - current draft forbids it from touching logs.
- Whether `REWARD` is used by agents for self-steering, given reward-hacking risk.
