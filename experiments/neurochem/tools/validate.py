"""Validate example Neuralese messages and check the bio graph for consistency."""
import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

ROOT = Path(__file__).resolve().parent.parent


def load(rel):
    return json.loads((ROOT / rel).read_text())


def check_messages():
    validator = Draft202012Validator(load("schema/neuralese_signal.schema.json"))
    examples = load("examples/messages.json")
    ok = True
    for msg in examples["valid"]:
        errors = list(validator.iter_errors(msg))
        if errors:
            ok = False
            print(f"FAIL valid {msg['id']}: {errors[0].message}")
        else:
            print(f"ok   valid   {msg['id']}")
    for msg in examples["invalid"]:
        why = msg.pop("_why")
        if validator.is_valid(msg):
            ok = False
            print(f"FAIL invalid {msg['id']} was accepted ({why})")
        else:
            print(f"ok   invalid {msg['id']} rejected ({why})")
    return ok


def check_graph():
    graph = load("data/bio_neurotransmitters.json")
    ids = {n["id"] for n in graph["nodes"]}
    allowed = set(graph["meta"]["edge_types"])
    ok = True
    for e in graph["edges"]:
        if e["s"] not in ids or e["t"] not in ids:
            ok = False
            print(f"FAIL edge with unknown node: {e}")
        if e["type"] not in allowed:
            ok = False
            print(f"FAIL unknown edge type: {e}")
    orphans = ids - {e["s"] for e in graph["edges"]} - {e["t"] for e in graph["edges"]}
    if orphans:
        ok = False
        print(f"FAIL orphan nodes: {sorted(orphans)}")
    print(f"graph: {len(ids)} nodes, {len(graph['edges'])} edges")
    return ok


def check_mapping():
    mapping = load("data/signal_mapping.json")
    schema = load("schema/neuralese_signal.schema.json")
    bio_ids = {n["id"] for n in load("data/bio_neurotransmitters.json")["nodes"]}
    enum = set(schema["properties"]["signal"]["enum"])
    ok = True
    for s in mapping["signals"]:
        if s["signal"] not in enum:
            ok = False
            print(f"FAIL mapping signal not in schema: {s['signal']}")
        if s["bio"] not in bio_ids:
            ok = False
            print(f"FAIL mapping bio id unknown: {s['bio']}")
    print(f"mapping: {len(mapping['signals'])} signals")
    return ok


if __name__ == "__main__":
    results = [check_graph(), check_mapping(), check_messages()]
    sys.exit(0 if all(results) else 1)
