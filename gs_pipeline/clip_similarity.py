"""Evaluate a text prompt against a single image with CLIP."""

from pathlib import Path

import torch
from PIL import Image, ImageOps


DEFAULT_CLIP_MODEL = "openai/clip-vit-base-patch32"


@torch.inference_mode()
def clip_similarity_percent(
    prompt: str,
    image_path: str | Path,
    *,
    clip_model: str = DEFAULT_CLIP_MODEL,
    device_name: str = "cpu",
) -> float:
    """Return the cosine similarity of the CLIP embeddings multiplied by 100."""
    if not prompt.strip():
        raise ValueError("prompt must contain non-whitespace text")

    with Image.open(Path(image_path).expanduser()) as source:
        image = ImageOps.exif_transpose(source).convert("RGB")

    from transformers import AutoProcessor, CLIPModel

    device = torch.device(device_name)
    processor = AutoProcessor.from_pretrained(clip_model)
    model = CLIPModel.from_pretrained(clip_model).to(device).eval()
    inputs = processor(
        text=[prompt],
        images=[image],
        return_tensors="pt",
        truncation=True,
        max_length=model.config.text_config.max_position_embeddings,
    ).to(device)
    embeddings = model(**inputs)
    cosine = torch.nn.functional.cosine_similarity(
        embeddings.text_embeds.float(), embeddings.image_embeds.float(), dim=-1
    )
    return 100.0 * cosine.clamp(-1.0, 1.0).item()
