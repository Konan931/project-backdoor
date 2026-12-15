"""Run the CHC battery with real LLM agents through the Neuralese proxy.

The runner holds no API key. It reads the agents file (the same one the proxy uses) to
get each agent's proxy token, and talks to the proxy at NEURALESE_PROXY_URL.

Usage:
  python run_llm.py --agents agents.json --stages persistent,amnesia --rounds 10 \
      --model claude-haiku-5-5 --safety safety.json --out out_llm/
"""
import argparse
import json
import os

from neuralese.chc.llm_agent import LLMAgent
from neuralese.chc.report import profile, to_markdown
from neuralese.chc.runner import run
from neuralese.safety import HitlInbox, RunGuard, SafetyConfig


def main() -> None:
    raise SystemExit("Live runner disabled in offline foundation")
    ap = argparse.ArgumentParser()
    ap.add_argument("--agents", required=True)
    ap.add_argument("--proxy", default=os.environ.get("NEURALESE_PROXY_URL", "http://127.0.0.1:8787"))
    ap.add_argument("--stages", default="persistent,amnesia")
    ap.add_argument("--rounds", type=int, default=10)
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--safety", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="out_llm")
    args = ap.parse_args()

    if os.environ.get("ANTHROPIC_API_KEY"):
        raise SystemExit("Refusing to run: the runner must not hold ANTHROPIC_API_KEY. "
                         "Only the proxy gets the key.")
    cfg = SafetyConfig.load(args.safety)
    if args.model not in cfg.allowed_models:
        raise SystemExit(f"model {args.model} is not in allowed_models {cfg.allowed_models}")
    os.makedirs(args.out, exist_ok=True)
    cfg.snapshot_dir = os.path.join(args.out, "snapshots")
    cfg.hitl_inbox_path = os.path.join(args.out, "hitl_inbox.jsonl")
    cfg.dump(os.path.join(args.out, "safety_used.json"))

    with open(args.agents, encoding="utf-8") as fh:
        token_to_name = json.load(fh)

    profiles = {}
    for stage in [s.strip() for s in args.stages.split(",") if s.strip()]:
        guard = RunGuard(cfg, HitlInbox(cfg.hitl_inbox_path))
        agents = [LLMAgent(name, args.proxy, token, model=args.model,
                           max_tokens=min(512, cfg.max_tokens_per_call),
                           max_tool_steps=cfg.max_tool_steps_per_probe)
                  for token, name in sorted(token_to_name.items(), key=lambda kv: kv[1])]
        results = run(agents, stage, rounds=args.rounds, seed=args.seed,
                      log_path=os.path.join(args.out, f"{stage}.jsonl"), guard=guard)
        if results:
            profiles[stage] = profile(results)

    with open(os.path.join(args.out, "profiles.json"), "w", encoding="utf-8") as fh:
        json.dump(profiles, fh, indent=2)
    md = to_markdown(profiles)
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
