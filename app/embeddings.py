"""CLIP embeddings. Images and text share one space, so either can search."""
from functools import lru_cache

import torch
from transformers import CLIPModel, CLIPProcessor

from app.config import CLIP_MODEL


@lru_cache(maxsize=1)
def _clip():
    return (
        CLIPProcessor.from_pretrained(CLIP_MODEL),
        CLIPModel.from_pretrained(CLIP_MODEL).eval(),
    )


def _to_unit_vector(features):
    # Transformers 5 returns an output object here, version 4 a plain tensor.
    if not isinstance(features, torch.Tensor):
        features = features.pooler_output
    features = features / features.norm(dim=-1, keepdim=True)
    return features.squeeze(0).cpu().numpy().astype("float32")


def get_image_embedding(image):
    processor, model = _clip()
    with torch.inference_mode():
        return _to_unit_vector(
            model.get_image_features(**processor(images=image, return_tensors="pt"))
        )


def get_text_embedding(text):
    processor, model = _clip()
    inputs = processor(text=[text], return_tensors="pt", padding=True, truncation=True)
    with torch.inference_mode():
        return _to_unit_vector(model.get_text_features(**inputs))
