"""Remove exact duplicate images from a benchmark manifest and draw the ten support sets.

    python scripts/build_split.py --manifest manifests/cub200.json --root /path/to/images --out splits/cub200.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from vico.data import build_evaluation_split, load_json  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--manifest", required=True)
parser.add_argument("--root", default=".", help="folder that the image paths of the manifest are relative to")
parser.add_argument("--out", required=True)
args = parser.parse_args()

split = build_evaluation_split(load_json(args.manifest), args.root)
Path(args.out).parent.mkdir(parents=True, exist_ok=True)
Path(args.out).write_text(json.dumps(split), encoding="utf-8")
print(f"{split['dataset']}: {len(split['train'])} training and {len(split['test'])} test images, "
      f"{len(split['removed'])} files removed")
