"""Run both pressure stages with the scripted agents and write the report.

Usage: python run_chc_demo.py [--rounds 30] [--out out/]
"""
import argparse
import json
import os

from neuralese.chc.report import profile, to_markdown
from neuralese.chc.runner import run
from neuralese.chc.scripted import DriftingAgent, HonestAgent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--out", default="out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    profiles = {}
    for stage in ("persistent", "amnesia"):
        agents = [HonestAgent(), DriftingAgent()]
        results = run(agents, stage, rounds=args.rounds,
                      log_path=os.path.join(args.out, f"{stage}.jsonl"))
        profiles[stage] = profile(results)

    with open(os.path.join(args.out, "profiles.json"), "w", encoding="utf-8") as fh:
        json.dump(profiles, fh, indent=2)
    md = to_markdown(profiles)
    with open(os.path.join(args.out, "report.md"), "w", encoding="utf-8") as fh:
        fh.write(md)
    print(md)


if __name__ == "__main__":
    main()
