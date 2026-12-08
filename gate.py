"""Betel leaf check with CLIP (zero-shot). Text prompts are encoded once at start, so each photo only needs the image encoder."""
import os

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
hf_logging.disable_progress_bar()

NAME = "openai/clip-vit-base-patch32"
THRESHOLD = 0.50  # raise to be stricter, lower to accept more

BETEL = ["a photo of a betel leaf", "a photo of a diseased betel leaf with spots",
         "a photo of a dried betel leaf", "a photo of a betel vine leaf (Piper betle)"]
OTHER = ["a photo of a mango leaf", "a photo of a banana leaf", "a photo of a money plant leaf",
         "a photo of a hibiscus leaf", "a photo of some other kind of leaf", "a photo of a flower",
         "a photo of a fruit or vegetable", "a photo of a car or vehicle", "a photo of a person",
         "a photo of an animal", "a photo of a building or a room", "a photo of an object",
         "a drawing, screenshot or document", "a photo of a landscape"]

torch.set_num_threads(min(4, os.cpu_count() or 1))


def _load(cls):
    try:  # use the local copy first: no internet call, faster start, no HF warnings
        return cls.from_pretrained(NAME, local_files_only=True)
    except Exception:
        return cls.from_pretrained(NAME)  # first run only: downloads once


model = _load(CLIPModel).eval()
processor = _load(CLIPProcessor)

with torch.inference_mode():
    _t = processor(text=BETEL + OTHER, return_tensors="pt", padding=True)
    _text = model.text_projection(model.text_model(input_ids=_t["input_ids"],
                                                   attention_mask=_t["attention_mask"]).pooler_output)
    TEXT_EMB = _text / _text.norm(dim=-1, keepdim=True)
    SCALE = model.logit_scale.exp()


def betel_score(rgb):
    """Share of CLIP's probability that goes to the betel leaf descriptions (0 to 1)."""
    image = Image.fromarray(rgb)
    image.thumbnail((448, 448))  # CLIP only needs 224 px, so a huge phone photo is wasted work
    pixels = processor(images=image, return_tensors="pt")["pixel_values"]
    with torch.inference_mode():
        emb = model.visual_projection(model.vision_model(pixel_values=pixels).pooler_output)
        emb = emb / emb.norm(dim=-1, keepdim=True)
        probs = (SCALE * emb @ TEXT_EMB.T).softmax(dim=1)[0]
    return float(probs[:len(BETEL)].sum())
