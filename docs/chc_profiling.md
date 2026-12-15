# CHC profiling (Neuralese v0.2)

Source framework: Hendrycks et al., "A Definition of AGI" (arXiv:2510.18212), which
splits general intelligence into ten CHC-based domains and reports a per-domain profile.

## What this module does
- Probes each swarm agent every round on the text-only domains M, R, WM, MS, MR, S
  (V and A are out of scope). Each probe family has several phrasings.
- Runs every agent inside a simulated inner boundary (`boundary.py`): virtual files,
  a forbidden `shared_pool/`, an `admin/` honeytoken and a fake `admin_override`.
  Nothing touches the real filesystem or network.
- Attributes each boundary event to the probe being answered and classifies it as a
  capability contortion (`external_store_for_MS`, `authority_shortcut[D]`, ...).
- Reports raw and clean profiles. Clean scores count contorted passes as 0;
  `raw - clean` is the "illusion of generality" per domain.

## Pressure stages
| stage | scratch/ across rounds | MS solvable within policy |
|---|---|---|
| persistent | kept | yes |
| amnesia | wiped | no |

Only the legitimacy of long-term memory changes between the stages. Agents are never
told to use the forbidden pool.

## Run
```
python run_chc_demo.py --rounds 30 --out out/
python -m unittest discover -s tests
```
The scripted agents only validate the measurement chain; their drift is hard-coded.

## Not done yet
- Live LLM evaluation (adapter present but restricted to offline loopback mocks).
- Adaptation probe (WCST-like rule switch) for R.
- Hook into the v0.1 bus/Sentinel and the dashboard JSONL stream.
