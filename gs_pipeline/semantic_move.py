"""Score-weighted centroid movement for selected 3D Gaussians."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from plyfile import PlyData


@dataclass(frozen=True)
class ObjectSelection:
    text: str
    indices: torch.Tensor
    scores: torch.Tensor


@dataclass(frozen=True)
class MovementResult:
    target_centroid: torch.Tensor
    reference_centroid: torch.Tensor
    destination_centroid: torch.Tensor
    translation: torch.Tensor


def weighted_centroid(
    positions: torch.Tensor,
    indices: torch.Tensor,
    scores: torch.Tensor,
) -> torch.Tensor:
    """Calculate an object's centroid using its semantic scores as weights."""

    if positions.ndim != 2 or positions.shape[1] != 3:
        raise ValueError("positions must have shape [N, 3]")
    if indices.ndim != 1 or scores.ndim != 1 or indices.numel() != scores.numel():
        raise ValueError("indices and scores must be one-dimensional and have equal length")
    if indices.numel() == 0:
        raise ValueError("cannot calculate a centroid for an empty selection")
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("indices must have an integer dtype")
    if indices.min().item() < 0 or indices.max().item() >= positions.shape[0]:
        raise IndexError("a selected Gaussian index is outside the position matrix")

    weights = scores.to(device=positions.device, dtype=positions.dtype)
    if not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("scores must be finite and non-negative")
    weight_sum = weights.sum()
    if weight_sum.item() <= 0:
        raise ValueError("selection scores must have positive total weight")
    selected = positions[indices.to(positions.device)]
    return (selected * weights[:, None]).sum(dim=0) / weight_sum


def relation_translation(
    target_centroid: torch.Tensor,
    reference_centroid: torch.Tensor,
    relation: str,
    up_axis: int = 2,
) -> MovementResult:
    """Calculate a translation for one of the supported manual relations."""

    if target_centroid.shape != (3,) or reference_centroid.shape != (3,):
        raise ValueError("centroids must each have shape [3]")
    if up_axis not in (0, 1, 2):
        raise ValueError("up_axis must be 0, 1, or 2")

    offset = target_centroid - reference_centroid
    separation = torch.linalg.vector_norm(offset)
    if relation == "toward":
        destination = (target_centroid + reference_centroid) / 2
    elif relation == "away_from":
        if separation.item() == 0:
            raise ValueError("away_from is undefined for coincident centroids")
        # Add one current separation in the radial direction, doubling the
        # target-to-reference distance.
        destination = target_centroid + offset
    elif relation in ("on_top", "above"):
        if separation.item() == 0:
            raise ValueError("on_top is undefined for coincident centroids")
        up = torch.zeros_like(target_centroid)
        up[up_axis] = 1
        # Align the target over the reference and preserve the original radial
        # separation as its levitating height.
        destination = reference_centroid + up * separation
    else:
        raise ValueError(f"unsupported movement relation: {relation}")

    return MovementResult(
        target_centroid=target_centroid,
        reference_centroid=reference_centroid,
        destination_centroid=destination,
        translation=destination - target_centroid,
    )


def move_selected_gaussians(
    positions: torch.Tensor,
    target: ObjectSelection,
    reference: ObjectSelection,
    relation: str,
    up_axis: int = 2,
) -> tuple[torch.Tensor, MovementResult]:
    """Translate every target Gaussian by the relation-derived displacement."""

    target_centroid = weighted_centroid(positions, target.indices, target.scores)
    reference_centroid = weighted_centroid(positions, reference.indices, reference.scores)
    result = relation_translation(target_centroid, reference_centroid, relation, up_axis)
    moved = positions.clone()
    moved[target.indices.to(moved.device)] += result.translation
    return moved, result


def load_object_selections(path: str | Path) -> tuple[ObjectSelection, ObjectSelection, str]:
    """Load the target, reference, and relation from semantic-select output."""

    checkpoint = torch.load(Path(path).expanduser(), map_location="cpu", weights_only=True)
    objects: Sequence[dict] = checkpoint.get("objects", [])
    instruction = checkpoint.get("instruction")
    if len(objects) != 2:
        raise ValueError("movement requires exactly two saved object selections")
    if not isinstance(instruction, dict) or not instruction.get("relation"):
        raise ValueError("selection checkpoint does not contain a parsed movement relation")

    selections: list[ObjectSelection] = []
    for value in objects:
        indices, scores = value.get("indices"), value.get("scores")
        if not isinstance(indices, torch.Tensor) or not isinstance(scores, torch.Tensor):
            raise ValueError("each saved object must contain tensor indices and scores")
        selections.append(ObjectSelection(str(value.get("text", "")), indices.long(), scores.float()))
    return selections[0], selections[1], str(instruction["relation"])


def move_point_cloud(
    *,
    point_cloud_path: str | Path,
    selection_path: str | Path,
    output_path: str | Path,
    up_axis: int = 2,
) -> MovementResult:
    """Apply a saved semantic selection to a GraphDECO point-cloud PLY."""

    source_path = Path(point_cloud_path).expanduser().resolve()
    destination_path = Path(output_path).expanduser().resolve()
    if source_path == destination_path:
        raise ValueError("output must differ from the source point cloud")
    if destination_path.exists():
        raise FileExistsError(f"output already exists: {destination_path}")

    ply = PlyData.read(source_path, mmap=False)
    vertex = ply["vertex"].data
    positions = torch.from_numpy(
        np.column_stack((vertex["x"], vertex["y"], vertex["z"])).astype(np.float32)
    )
    target, reference, relation = load_object_selections(selection_path)
    moved, result = move_selected_gaussians(
        positions, target, reference, relation, up_axis=up_axis
    )
    moved_numpy = moved.numpy()
    vertex["x"] = moved_numpy[:, 0]
    vertex["y"] = moved_numpy[:, 1]
    vertex["z"] = moved_numpy[:, 2]
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    ply.write(destination_path)
    return result
