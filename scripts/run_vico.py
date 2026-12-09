"""Evaluate ViCo (and simple variants) on one benchmark from extracted features.

    python scripts/run_vico.py --bank banks/cub200.pt --split splits/cub200.json --dataset cub200 --out results/cub200.json

Methods: vico (weights chosen on the base classes), equal (equal weights), zero-shot (text view only),
attention, fisher (single views), simplecil (nearest class mean in the final embedding).
"""
import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vico import evaluate_benchmark  # noqa: E402
from vico.baselines import evaluate_simplecil  # noqa: E402
from vico.data import BENCHMARKS, load_json, view_config  # noqa: E402

FIXED = {"vico": None, "equal": (1 / 3, 1 / 3, 1 / 3), "zero-shot": (0, 0, 1), "attention": (1, 0, 0), "fisher": (0, 1, 0)}

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--bank", required=True)
parser.add_argument("--split", required=True)
parser.add_argument("--dataset", required=True, choices=sorted(BENCHMARKS))
parser.add_argument("--methods", default="vico", help="comma-separated, from: " + ", ".join(list(FIXED) + ["simplecil"]))
parser.add_argument("--shots", type=int, default=5)
parser.add_argument("--out", required=True)
args = parser.parse_args()

bank = torch.load(args.bank, map_location="cpu", weights_only=True)
split = load_json(args.split)
spec = BENCHMARKS[args.dataset]
results = {}
for method in args.methods.split(","):
    if method == "simplecil":
        results[method] = evaluate_simplecil(bank, spec["num_base"], spec["increment"], split["supports"], args.shots)
    else:
        results[method] = evaluate_benchmark(bank, spec["num_base"], spec["increment"], split["supports"],
                                             config=view_config(args.dataset), shots=args.shots,
                                             fixed_weights=FIXED[method])
    s = results[method]["summary"]
    print(f"{args.dataset} {method}: last {s['last']:.2f}  average {s['average']:.2f}  base {s['base']:.2f}  new {s['new']:.2f}")
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(dict(dataset=args.dataset, shots=args.shots, results=results), indent=1), encoding="utf-8")
