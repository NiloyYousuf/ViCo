"""Extract frozen CLIP features (final embedding, last-block attention output, class-name embeddings).

    python scripts/extract_features.py --split splits/cub200.json --root /path/to/images --out banks/cub200.pt
"""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vico.data import load_json  # noqa: E402
from vico.features import extract_bank  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--split", required=True, help="output of build_split.py (or a manifest)")
parser.add_argument("--root", default=".")
parser.add_argument("--out", required=True)
parser.add_argument("--model", default="ViT-B/16")
parser.add_argument("--device", default="cuda")
args = parser.parse_args()

bank = extract_bank(load_json(args.split), args.root, args.model, args.device)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
torch.save(bank, args.out)
print("saved", args.out)
