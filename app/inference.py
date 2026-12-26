"""BLIP captioning and visual question answering."""
from functools import lru_cache

import torch
from transformers import (
    BlipForConditionalGeneration,
    BlipForQuestionAnswering,
    BlipProcessor,
)

from app.config import CAPTION_MODEL, VQA_MODEL


# Loaded on first use, so the API starts at once and search works without BLIP.
@lru_cache(maxsize=1)
def _caption_model():
    return (
        BlipProcessor.from_pretrained(CAPTION_MODEL),
        BlipForConditionalGeneration.from_pretrained(CAPTION_MODEL).eval(),
    )


@lru_cache(maxsize=1)
def _vqa_model():
    return (
        BlipProcessor.from_pretrained(VQA_MODEL),
        BlipForQuestionAnswering.from_pretrained(VQA_MODEL).eval(),
    )


def _generate(processor, model, **inputs):
    batch = processor(return_tensors="pt", **inputs)
    with torch.inference_mode():
        output = model.generate(**batch, max_new_tokens=40)
    return processor.decode(output[0], skip_special_tokens=True).strip()


def generate_caption(image):
    return _generate(*_caption_model(), images=image)


def answer_question(image, question):
    return _generate(*_vqa_model(), images=image, text=question)
