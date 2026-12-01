"""Select Gaussian indices by comparing decoded semantics with CLIP text."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from .semantic_vae import ClipVAE, load_vae


CANONICAL_WORDS = ("object", "thing", "stuff", "item")


@dataclass(frozen=True)
class GaussianSelection:
    """The Gaussian indices and scores selected for one object phrase."""

    object_text: str
    indices: torch.Tensor
    scores: torch.Tensor


def target_vs_canonical_scores(
    gaussian_embeddings: torch.Tensor,
    object_embedding: torch.Tensor,
    canonical_embeddings: torch.Tensor,
) -> torch.Tensor:
    """Compute ``sigmoid(e_j·e_obj - max_i(e_j·e_canon_i))``.

    All inputs are normalized here because the semantic training targets are
    unit-normalized CLIP features. This also prevents vector magnitude from
    dominating the target-versus-canonical comparison.
    """

    if gaussian_embeddings.ndim != 2:
        raise ValueError("gaussian_embeddings must have shape [N, D]")
    if object_embedding.ndim != 1:
        raise ValueError("object_embedding must have shape [D]")
    if canonical_embeddings.ndim != 2 or canonical_embeddings.shape[0] == 0:
        raise ValueError("canonical_embeddings must have shape [C, D] with C > 0")
    dimension = gaussian_embeddings.shape[1]
    if object_embedding.shape[0] != dimension or canonical_embeddings.shape[1] != dimension:
        raise ValueError("all embeddings must have the same feature dimension")

    gaussians = F.normalize(gaussian_embeddings.float(), dim=-1)
    target = F.normalize(object_embedding.float(), dim=-1)
    canonical = F.normalize(canonical_embeddings.float(), dim=-1)
    target_logits = gaussians @ target
    canonical_logits = gaussians @ canonical.T
    return torch.sigmoid(target_logits - canonical_logits.max(dim=1).values)


def encode_clip_texts(
    model: Any,
    processor: Any,
    texts: Sequence[str],
    device: torch.device,
) -> torch.Tensor:
    """Encode literal text strings into unit-normalized CLIP vectors."""

    if not texts or any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("texts must contain non-empty strings")
    inputs = processor(text=list(texts), return_tensors="pt", padding=True)
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.inference_mode():
        features = model.get_text_features(**inputs)
        if not isinstance(features, torch.Tensor):
            features = features.pooler_output
    return F.normalize(features.float(), dim=-1)


def load_semantic_features(path: str | Path, device: torch.device) -> torch.Tensor:
    """Load the trained per-Gaussian latent semantic matrix."""

    checkpoint = torch.load(Path(path).expanduser(), map_location=device, weights_only=True)
    if not isinstance(checkpoint, dict) or "semantic_features" not in checkpoint:
        raise ValueError("semantic checkpoint does not contain 'semantic_features'")
    features = checkpoint["semantic_features"]
    if not isinstance(features, torch.Tensor) or features.ndim != 2:
        raise ValueError("semantic_features must be a tensor with shape [N, latent_dim]")
    return features.to(device)


def select_from_text_embeddings(
    semantic_features: torch.Tensor,
    vae: ClipVAE,
    object_texts: Sequence[str],
    object_embeddings: torch.Tensor,
    canonical_embeddings: torch.Tensor,
    threshold: float,
    batch_size: int = 65_536,
) -> list[GaussianSelection]:
    """Decode Gaussian semantics and select indices for each object query."""

    if not 0.0 < threshold < 1.0:
        raise ValueError("threshold must satisfy 0 < threshold < 1")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    if semantic_features.ndim != 2:
        raise ValueError("semantic_features must have shape [N, latent_dim]")
    if semantic_features.shape[1] != vae.latent_dim:
        raise ValueError(
            f"semantic latent dimension is {semantic_features.shape[1]}, "
            f"but VAE expects {vae.latent_dim}"
        )
    if object_embeddings.ndim != 2 or object_embeddings.shape[0] != len(object_texts):
        raise ValueError("one object embedding is required for each object text")
    if object_embeddings.shape[1] != vae.input_dim:
        raise ValueError("object embedding dimension does not match the VAE output dimension")
    if canonical_embeddings.shape != (len(CANONICAL_WORDS), vae.input_dim):
        raise ValueError(
            f"canonical_embeddings must have shape ({len(CANONICAL_WORDS)}, {vae.input_dim})"
        )

    index_parts: list[list[torch.Tensor]] = [[] for _ in object_texts]
    score_parts: list[list[torch.Tensor]] = [[] for _ in object_texts]
    with torch.inference_mode():
        for start in range(0, semantic_features.shape[0], batch_size):
            latent = semantic_features[start:start + batch_size].to(next(vae.parameters()).device)
            decoded = vae.decode(latent, normalize=True)
            for query_index, object_embedding in enumerate(object_embeddings):
                scores = target_vs_canonical_scores(
                    decoded,
                    object_embedding.to(decoded.device),
                    canonical_embeddings.to(decoded.device),
                )
                local_indices = torch.nonzero(scores > threshold, as_tuple=False).flatten()
                index_parts[query_index].append((local_indices + start).cpu())
                score_parts[query_index].append(scores[local_indices].cpu())

    selections: list[GaussianSelection] = []
    for object_text, indices, scores in zip(object_texts, index_parts, score_parts):
        selections.append(
            GaussianSelection(
                object_text=object_text,
                indices=torch.cat(indices) if indices else torch.empty(0, dtype=torch.long),
                scores=torch.cat(scores) if scores else torch.empty(0, dtype=torch.float32),
            )
        )
    return selections


def select_gaussians_for_objects(
    *,
    semantic_path: str | Path,
    vae_path: str | Path,
    object_texts: Sequence[str],
    threshold: float,
    clip_model: str = "openai/clip-vit-base-patch32",
    device_name: str = "cuda",
    batch_size: int = 65_536,
) -> list[GaussianSelection]:
    """Run the complete text-to-Gaussian selection pipeline."""

    if not object_texts:
        raise ValueError("at least one object text is required")
    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")

    try:
        from transformers import AutoProcessor, CLIPModel
    except ImportError as error:
        raise RuntimeError("semantic selection requires transformers") from error

    vae = load_vae(vae_path, device)
    semantic_features = load_semantic_features(semantic_path, device)
    processor = AutoProcessor.from_pretrained(clip_model)
    clip = CLIPModel.from_pretrained(clip_model).to(device).eval()
    if int(clip.config.projection_dim) != vae.input_dim:
        raise ValueError(
            f"CLIP projection dimension is {clip.config.projection_dim}, "
            f"but the VAE was trained with dimension {vae.input_dim}"
        )

    all_texts = [*object_texts, *CANONICAL_WORDS]
    text_embeddings = encode_clip_texts(clip, processor, all_texts, device)
    split = len(object_texts)
    return select_from_text_embeddings(
        semantic_features=semantic_features,
        vae=vae,
        object_texts=object_texts,
        object_embeddings=text_embeddings[:split],
        canonical_embeddings=text_embeddings[split:],
        threshold=threshold,
        batch_size=batch_size,
    )
