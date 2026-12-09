"""Frozen CLIP features: final embedding, attention output of the last block, and encoded class names.

Requires the OpenAI CLIP package (https://github.com/openai/CLIP) and a GPU for reasonable speed.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

TEMPLATES = [
    "a photo of a {}.", "a clear photo of a {}.", "a close-up photo of a {}.", "a cropped photo of a {}.",
    "a bright photo of a {}.", "a natural photo of a {}.", "a photo of the {}.",
]


@torch.no_grad()
def encode_class_names(model, class_names, device):
    """Mean of the normalized embeddings of the seven templates, normalized again (float32)."""
    import clip

    references = []
    for name in class_names:
        tokens = clip.tokenize([t.format(name) for t in TEMPLATES]).to(device)
        vectors = F.normalize(model.encode_text(tokens).float(), dim=-1)
        references.append(F.normalize(vectors.mean(0), dim=0).cpu())
    return torch.stack(references)


class _Images(torch.utils.data.Dataset):
    def __init__(self, rows, root, transform):
        from PIL import Image

        self.rows, self.root, self.transform, self.open = rows, Path(root), transform, Image.open

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        with self.open(self.root / self.rows[i]["path"]) as image:
            return self.transform(image.convert("RGB"))


@torch.no_grad()
def extract_bank(manifest, root=".", model_name="ViT-B/16", device="cuda", batch_size=64, workers=2):
    """Features of every training and test image of a manifest.

    The attention view reads the output of the multi-head attention layer of the last image-encoder block for the
    class token (after the output projection, before the addition to the residual stream); it is captured with a
    forward hook, so the model is not modified. Returns a dict that ``scripts/run_vico.py`` reads.
    """
    import clip

    model, preprocess = clip.load(model_name, device=device, jit=False)
    model.eval()
    model.float()  # text in float32
    text = encode_class_names(model, manifest["class_names"], device)
    clip.model.convert_weights(model)  # image encoder in half precision, as in the article

    captured = {}
    block = model.visual.transformer.resblocks[-1].attn
    handle = block.register_forward_hook(lambda module, inputs, output: captured.__setitem__("a", output[0][0].detach()))
    bank = dict(text=text, class_names=manifest["class_names"], model=model_name)
    for split in ("train", "test"):
        final, attention = [], []
        loader = torch.utils.data.DataLoader(_Images(manifest[split], root, preprocess), batch_size=batch_size,
                                             num_workers=workers, shuffle=False)
        for pixels in loader:
            final.append(model.encode_image(pixels.to(device)).float().cpu())
            attention.append(captured["a"].float().cpu())
        bank[split] = dict(final=torch.cat(final), attention=torch.cat(attention),
                           labels=torch.tensor([r["label"] for r in manifest[split]]))
    handle.remove()
    return bank
