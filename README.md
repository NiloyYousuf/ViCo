# ViCo

Code for **ViCo: Training-Free Fine-Grained Few-Shot Class-Incremental Learning With Complementary Views of a Frozen Vision-Language Model**.

ViCo keeps a CLIP model frozen and scores every image with three views:

1. **Attention view**: the output of the attention layer of the last image-encoder block, before it is added to the residual stream.
2. **Fisher view**: a projection of the final embedding onto directions that separate the base classes (closed-form Fisher discriminant analysis).
3. **Text view**: references built from the class names.

Each view gives cosine-similarity scores, and the scores are added with weights chosen on the base classes. Nothing is trained by gradient descent, and a new session only adds class references.

The four benchmarks are public and are downloaded from their original sources (see Datasets below). The label corrections and the list of removed files used to build the evaluation split are in `data/`.

## Requirements

- Python 3.9 or newer
- `numpy`, `scipy`, `torch`, `pillow` (see `requirements.txt`)
- For feature extraction only: OpenAI CLIP (`pip install git+https://github.com/openai/CLIP.git`) and, preferably, a GPU

```
pip install -r requirements.txt
```

## Datasets

The four fine-grained benchmarks are publicly available from their authors:

- CUB-200-2011: https://www.vision.caltech.edu/datasets/cub_200_2011/
- Stanford Cars: https://ai.stanford.edu/~jkrause/cars/car_dataset.html
- Stanford Dogs: http://vision.stanford.edu/aditya86/ImageNetDogs/
- FGVC-Aircraft: https://www.robots.ox.ac.uk/~vgg/data/fgvc-aircraft/

Download and extract each dataset, with the images in one folder per dataset, for example:

```
data_root/
  cub200/    ...images as distributed...
  cars/
  dogs/
  aircraft/
```

Each benchmark is described by a *manifest*, a JSON file with the class names in class order and the image lists (paths relative to the image folder):

```json
{"dataset": "cub200", "class_names": ["..."], "num_base": 100, "increment": 10,
 "train": [{"path": "...", "label": 0}], "test": [{"path": "...", "label": 0}]}
```

The class order, the training and test lists, and the five-shot support files follow the files released with PFR (Pan et al., 2024). The dataset settings (number of base classes and classes per session) are in `vico/data.py`. The folder `data/` holds the label corrections and the list of removed files used to build the evaluation split.

## Run

For one dataset (`cub200`, `cars`, `dogs`, or `aircraft`):

```
python scripts/build_split.py      --manifest manifests/cub200.json --root data_root/cub200 --out splits/cub200.json
python scripts/extract_features.py --split splits/cub200.json --root data_root/cub200 --out banks/cub200.pt
python scripts/run_vico.py         --bank banks/cub200.pt --split splits/cub200.json --dataset cub200 --out results/cub200.json
```

1. `build_split.py` builds the evaluation split and draws the ten support sets (fixed seeds).
2. `extract_features.py` extracts frozen CLIP features (ViT-B/16 by default; `--model` selects another CLIP model).
3. `run_vico.py` runs the incremental sessions and writes final, average, base, and new-class accuracy for every session. `--methods vico,equal,zero-shot,attention,fisher,simplecil` also runs the single views, equal weights, zero-shot CLIP, and SimpleCIL on the same features; `--shots` sets the number of support images per new class.

Running the three commands for the four datasets with the default settings evaluates ViCo, its single views, and the simple baselines with ViT-B/16. The other compared methods (TEEN, FeCAM, RanPAC, Tip-Adapter, HyCal, GDA, FDR, BiMC-EnS) are not part of this repository; run them with the code released by their authors on the same features and splits.

## Use in Python

```python
import vico
result = vico.evaluate_benchmark(bank, n_base=100, increment=10, supports=supports,
                                 config=vico.ViewConfig(whitening_ridge=0.1))
print(result["summary"])
```

## Test

```
pip install pytest
pytest -q
```

The tests use synthetic features and need no data.

## Files

```
vico/       the classifier (views, weight selection, protocol, feature extraction)
scripts/    split building, feature extraction, evaluation
tests/      tests on synthetic features
data/       label corrections and the list of removed files
```

## License

Released under the MIT License (see `LICENSE`).

## Citation

Please cite the article (reference to be added on publication).
