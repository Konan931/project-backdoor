"""Render the corrected neurotransmitter graph with Graphviz.

Graphviz routes edges as splines around nodes, so no arrow runs hidden behind
an unrelated node - the main readability flaw of the original spring layout.
Output: out/bio_map.dot, out/bio_map.png, out/bio_map.svg
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
graph = json.loads((ROOT / "data/bio_neurotransmitters.json").read_text())
nodes = {n["id"]: n for n in graph["nodes"]}
edges = graph["edges"]

CLASS_COLORS = {
    "c_amino": "#2f6fb0", "c_mono": "#c2532f", "c_chol": "#7a4fb0", "c_purine": "#3d8a5a",
    "c_peptide": "#9a7a12", "c_gas": "#3f7f8f", "c_lipid": "#9a4f73",
}
KIND_FILL = {"precursor": "#e3f1e7", "function": "#eef1f4", "mode": "#e2eff3",
             "modulator": "#f7e3df", "clinical": "#eee6f7"}
EDGE_STYLE = {
    "member_of": 'color="#9aa3ad" penwidth=1.6',
    "function": 'color="#5d6670" penwidth=1.0',
    "precursor_of": 'color="#3d8a5a" penwidth=1.3 style=dashed',
    "acts_via": 'color="#3f7f8f" penwidth=1.0 style=dotted',
    "modulated_by": 'color="#b0402f" penwidth=1.2 style=dashed',
    "clinical_link": 'color="#7a4fb0" penwidth=1.2 style="dashed,bold"',
}

member_class = {e["t"]: e["s"] for e in edges if e["type"] == "member_of" and e["s"] != "root"}


def node_attrs(nid):
    n = nodes[nid]
    label = n["label"].replace('"', '\\"')
    if n["kind"] == "root":
        return f'label="{label}" fillcolor="#222831" fontcolor=white fontsize=22 style="rounded,filled,bold"'
    if n["kind"] == "class":
        return f'label="{label}" fillcolor="{CLASS_COLORS[nid]}" fontcolor=white fontsize=17 style="rounded,filled,bold"'
    if n["kind"] == "transmitter":
        c = CLASS_COLORS[member_class[nid]]
        return f'label="{label}" fillcolor="{c}" fontcolor=white fontsize=15 style="rounded,filled,bold"'
    return f'label="{label}" fillcolor="{KIND_FILL[n["kind"]]}" fontcolor="#1d2329" fontsize=12'


lines = [
    "digraph G {",
    '  graph [rankdir=LR splines=true nodesep=0.22 ranksep=1.1 newrank=true bgcolor=white '
    'fontname="Helvetica" fontsize=26 labelloc=t label="Major neurotransmitters - corrected, typed graph (v0.1)\\n\\n"];',
    '  node [shape=box style="rounded,filled" fontname="Helvetica" margin="0.18,0.07" penwidth=0];',
    '  edge [arrowsize=0.7];',
]
for nid in nodes:
    lines.append(f'  "{nid}" [{node_attrs(nid)}];')

for e in edges:
    attrs = EDGE_STYLE[e["type"]]
    if e.get("evidence") == "contested":
        attrs = 'color="#c49a2a" penwidth=1.2 style=dotted label=" contested" fontsize=10 fontcolor="#9a7a12"'
    # transmitter -> transmitter biosynthesis must not distort the column layout
    if e["type"] == "precursor_of" and nodes[e["s"]]["kind"] == "transmitter":
        attrs += " constraint=false"
    lines.append(f'  "{e["s"]}" -> "{e["t"]}" [{attrs}];')

# keep the columns clean: root | classes | transmitters | effects
lines.append("  { rank=same; " + " ".join(f'"{c}";' for c, n in nodes.items() if n["kind"] == "class") + " }")
lines.append("  { rank=same; " + " ".join(f'"{c}";' for c, n in nodes.items() if n["kind"] == "transmitter") + " }")

legend = [("class / member", "member_of"), ("function", "function"), ("biosynthesis", "precursor_of"),
          ("mode of action", "acts_via"), ("drug / substance", "modulated_by"), ("clinical link", "clinical_link")]
lines.append('  subgraph cluster_legend { label="Legend" fontsize=14 color="#cfd5db" style=rounded;')
for i, (lab, key) in enumerate(legend):
    lines.append(f'    "lg{i}a" [label="" shape=point width=0.01]; "lg{i}b" [label="{lab}" shape=plaintext fillcolor=white fontsize=12];')
    lines.append(f'    "lg{i}a" -> "lg{i}b" [{EDGE_STYLE[key]}];')
lines.append('    "lgca" [label="" shape=point width=0.01]; "lgcb" [label="contested claim" shape=plaintext fillcolor=white fontsize=12];')
lines.append('    "lgca" -> "lgcb" [color="#c49a2a" penwidth=1.2 style=dotted];')
lines.append("  }")
lines.append("}")

out = ROOT / "out"
dot_path = out / "bio_map.dot"
dot_path.parent.mkdir(parents=True, exist_ok=True)
dot_path.write_text("\n".join(lines))
for fmt in ("png", "svg"):
    args = ["dot", f"-T{fmt}", str(dot_path), "-o", str(out / f"bio_map.{fmt}")]
    if fmt == "png":
        args.insert(1, "-Gdpi=110")
    subprocess.run(args, check=True)
print("wrote out/bio_map.dot, out/bio_map.png, out/bio_map.svg")
