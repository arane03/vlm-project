from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from .clip_similarity import DEFAULT_CLIP_MODEL, clip_similarity_percent
from .prepare import prepare_dataset
from .semantic_prepare import prepare_semantics
from .semantic_vae import train_vae


ROOT = Path(__file__).resolve().parents[1]
GRAPHDECO = ROOT / "third_party" / "gaussian-splatting"


def _run(script: str, args: list[str]) -> None:
    if not (GRAPHDECO / script).is_file():
        raise SystemExit("GraphDECO source missing; run scripts/bootstrap.sh")
    env = os.environ.copy()
    env["PYTHONPATH"] = str(GRAPHDECO) + os.pathsep + env.get("PYTHONPATH", "")
    subprocess.run([sys.executable, str(GRAPHDECO / script), *args], check=True, env=env, cwd=GRAPHDECO)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="gs-pipeline")
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="convert cameras.json into a GraphDECO dataset")
    prep.add_argument("--manifest", required=True)
    prep.add_argument("--output", required=True)
    prep.add_argument("--seed-points", type=int, default=100_000)
    prep.add_argument("--seed", type=int, default=0)
    prep.add_argument("--overwrite", action="store_true")
    train = commands.add_parser("train", help="train a GraphDECO model")
    train.add_argument("--data", required=True)
    train.add_argument("--output", required=True)
    train.add_argument("--iterations", type=int, default=30_000)
    train.add_argument("--eval", action="store_true")
    train.add_argument("extra", nargs=argparse.REMAINDER)
    render = commands.add_parser("render", help="render dataset train/test cameras")
    render.add_argument("--model", required=True)
    render.add_argument("--iteration", type=int, default=-1)
    render.add_argument("--split", choices=["train", "test", "all"], default="test")
    render.add_argument("extra", nargs=argparse.REMAINDER)
    view = commands.add_parser("render-view", help="render one arbitrary camera")
    view.add_argument("--model", required=True)
    view.add_argument("--camera", required=True)
    view.add_argument("--output", required=True)
    view.add_argument("--iteration", type=int, default=-1)
    view.add_argument("--white-background", action="store_true")
    view.add_argument("--antialiasing", action="store_true")
    clip_eval = commands.add_parser(
        "clip-similarity", help="score a prompt and image with CLIP cosine similarity"
    )
    clip_eval.add_argument("--prompt", required=True)
    clip_eval.add_argument("--image", required=True)
    clip_eval.add_argument("--clip-model", default=DEFAULT_CLIP_MODEL)
    clip_eval.add_argument("--device", default="cpu")
    semantic = commands.add_parser(
        "semantic-prepare",
        help="freeze a trained snapshot and cache SAM masks plus CLIP embeddings",
    )
    semantic.add_argument("--model", required=True)
    semantic.add_argument("--data", required=True)
    semantic.add_argument("--output", required=True)
    semantic.add_argument("--iteration", type=int, default=-1)
    semantic.add_argument("--split", choices=["train", "test", "all"], default="train")
    semantic.add_argument("--sam-model", default="facebook/sam2-hiera-base-plus")
    semantic.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    semantic.add_argument("--device", default="cuda")
    semantic.add_argument("--points-per-batch", type=int, default=64)
    semantic.add_argument("--clip-batch-size", type=int, default=32)
    semantic.add_argument("--min-mask-area", type=int, default=256)
    semantic.add_argument("--max-mask-fraction", type=float, default=0.95)
    semantic.add_argument("--pred-iou-threshold", type=float, default=0.88)
    semantic.add_argument("--duplicate-iou-threshold", type=float, default=0.90)
    semantic.add_argument("--max-masks", type=int, default=64)
    semantic.add_argument("--crop-padding", type=float, default=0.10)
    semantic.add_argument("--clip-mask-mode", choices=["full", "crop"], default="full")
    semantic.add_argument("--views", type=int, default=50, help="uniformly sampled views; use 0 for all")
    semantic.add_argument("--view-seed", type=int, default=0)
    vae = commands.add_parser(
        "semantic-train-vae",
        help="compress cached CLIP features with a reconstruction-only VAE",
    )
    vae.add_argument("--cache", required=True)
    vae.add_argument("--output", required=True)
    vae.add_argument("--latent-dim", type=int, default=3)
    vae.add_argument("--epochs", type=int, default=50)
    vae.add_argument("--batch-size", type=int, default=256)
    vae.add_argument("--learning-rate", type=float, default=1e-3)
    vae.add_argument("--device", default="cuda")
    vae.add_argument("--seed", type=int, default=0)
    sem_train = commands.add_parser(
        "semantic-train",
        help="train three-channel Gaussian semantic vectors on uniformly sampled views",
    )
    sem_train.add_argument("--model", required=True)
    sem_train.add_argument("--data", required=True)
    sem_train.add_argument("--cache", required=True)
    sem_train.add_argument("--vae", required=True)
    sem_train.add_argument("--output", required=True)
    sem_train.add_argument("--iteration", type=int, default=-1)
    sem_train.add_argument("--views", type=int, default=50)
    sem_train.add_argument("--view-seed", type=int, default=0)
    sem_train.add_argument("--epochs", type=int, default=10)
    sem_train.add_argument("--learning-rate", type=float, default=1e-3)
    sem_train.add_argument("--init-std", type=float, default=0.01)
    sem_train.add_argument("--resolution", type=int, default=2)
    sem_train.add_argument("--mask-batch-size", type=int, default=8)
    sem_train.add_argument("--loss-reduction", choices=["sum", "mask_mean"], default="mask_mean")
    sem_train.add_argument("--preview-every", type=int, default=1)
    select = commands.add_parser(
        "semantic-select",
        help="select Gaussian indices for one or more CLIP object queries",
    )
    select.add_argument("--semantics", required=True)
    select.add_argument("--vae", required=True)
    select_input = select.add_mutually_exclusive_group(required=True)
    select_input.add_argument("--prompt")
    select_input.add_argument("--object", action="append", dest="objects")
    select.add_argument("--threshold", type=float, required=True)
    select.add_argument("--clip-model", default="openai/clip-vit-base-patch32")
    select.add_argument("--device", default="cuda")
    select.add_argument("--batch-size", type=int, default=65_536)
    select.add_argument("--output", required=True)
    move = commands.add_parser(
        "semantic-move",
        help="translate selected Gaussians in a point-cloud PLY",
    )
    move.add_argument("--point-cloud", required=True)
    move.add_argument("--selection", required=True)
    move.add_argument("--up-axis", choices=["x", "y", "z"], default="z")
    move.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.command == "prepare":
        result = prepare_dataset(args.manifest, args.output, args.seed_points, args.seed, args.overwrite)
        print(result)
    elif args.command == "train":
        call = ["-s", str(Path(args.data).resolve()), "-m", str(Path(args.output).resolve()),
                "--iterations", str(args.iterations)]
        if args.eval:
            call.append("--eval")
        _run("train.py", call + args.extra)
    elif args.command == "render":
        call = ["-m", str(Path(args.model).resolve()), "--iteration", str(args.iteration)]
        if args.split == "test": call.append("--skip_train")
        if args.split == "train": call.append("--skip_test")
        _run("render.py", call + args.extra)
    elif args.command == "render-view":
        call = ["--model", str(Path(args.model).resolve()), "--camera", str(Path(args.camera).resolve()),
                "--output", str(Path(args.output).resolve()), "--iteration", str(args.iteration)]
        if args.white_background: call.append("--white-background")
        if args.antialiasing: call.append("--antialiasing")
        env = os.environ.copy()
        env["PYTHONPATH"] = str(GRAPHDECO) + os.pathsep + str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.run([sys.executable, "-m", "gs_pipeline.render_view", *call], check=True, env=env)
    elif args.command == "clip-similarity":
        try:
            score = clip_similarity_percent(
                args.prompt, args.image, clip_model=args.clip_model, device_name=args.device
            )
        except (OSError, ValueError) as exc:
            clip_eval.error(str(exc))
        print(f"{score:.2f}%")
    elif args.command == "semantic-prepare":
        result = prepare_semantics(
            model_path=args.model,
            data_path=args.data,
            output_path=args.output,
            iteration=args.iteration,
            split=args.split,
            sam_model=args.sam_model,
            clip_model=args.clip_model,
            device_name=args.device,
            points_per_batch=args.points_per_batch,
            clip_batch_size=args.clip_batch_size,
            min_mask_area=args.min_mask_area,
            max_mask_fraction=args.max_mask_fraction,
            pred_iou_threshold=args.pred_iou_threshold,
            duplicate_iou_threshold=args.duplicate_iou_threshold,
            max_masks=args.max_masks,
            crop_padding=args.crop_padding,
            clip_mask_mode=args.clip_mask_mode,
            views=args.views,
            view_seed=args.view_seed,
        )
        print(result)
    elif args.command == "semantic-train-vae":
        result = train_vae(
            cache_path=args.cache,
            output_path=args.output,
            latent_dim=args.latent_dim,
            epochs=args.epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            device_name=args.device,
            seed=args.seed,
        )
        print(result)
    elif args.command == "semantic-select":
        import torch

        from .instruction_parser import parse_movement_instruction
        from .semantic_select import CANONICAL_WORDS, select_gaussians_for_objects

        instruction = parse_movement_instruction(args.prompt) if args.prompt else None
        object_texts = (
            [instruction.target, instruction.reference]
            if instruction is not None
            else args.objects
        )
        selections = select_gaussians_for_objects(
            semantic_path=args.semantics,
            vae_path=args.vae,
            object_texts=object_texts,
            threshold=args.threshold,
            clip_model=args.clip_model,
            device_name=args.device,
            batch_size=args.batch_size,
        )
        output = Path(args.output).expanduser().resolve()
        output.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "objects": [
                    {
                        "text": selection.object_text,
                        "indices": selection.indices,
                        "scores": selection.scores,
                    }
                    for selection in selections
                ],
                "canonical_words": list(CANONICAL_WORDS),
                "threshold": args.threshold,
                "clip_model": args.clip_model,
                "instruction": (
                    {
                        "prompt": args.prompt,
                        "target": instruction.target,
                        "relation": instruction.relation,
                        "reference": instruction.reference,
                    }
                    if instruction is not None
                    else None
                ),
            },
            output,
        )
        for selection in selections:
            print(f"{selection.object_text}: {selection.indices.numel()} Gaussians")
        print(output)
    elif args.command == "semantic-move":
        from .semantic_move import move_point_cloud

        result = move_point_cloud(
            point_cloud_path=args.point_cloud,
            selection_path=args.selection,
            output_path=args.output,
            up_axis={"x": 0, "y": 1, "z": 2}[args.up_axis],
        )
        print(f"target centroid: {result.target_centroid.tolist()}")
        print(f"reference centroid: {result.reference_centroid.tolist()}")
        print(f"destination centroid: {result.destination_centroid.tolist()}")
        print(f"translation: {result.translation.tolist()}")
        print(Path(args.output).expanduser().resolve())
    else:
        call = [
            "--model", str(Path(args.model).resolve()),
            "--data", str(Path(args.data).resolve()),
            "--cache", str(Path(args.cache).resolve()),
            "--vae", str(Path(args.vae).resolve()),
            "--output", str(Path(args.output).resolve()),
            "--iteration", str(args.iteration),
            "--views", str(args.views),
            "--view-seed", str(args.view_seed),
            "--epochs", str(args.epochs),
            "--learning-rate", str(args.learning_rate),
            "--init-std", str(args.init_std),
            "--resolution", str(args.resolution),
            "--mask-batch-size", str(args.mask_batch_size),
            "--loss-reduction", args.loss_reduction,
            "--preview-every", str(args.preview_every),
        ]
        env = os.environ.copy()
        env["PYTHONPATH"] = str(GRAPHDECO) + os.pathsep + str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        subprocess.run([sys.executable, "-m", "gs_pipeline.semantic_train", *call], check=True, env=env)


if __name__ == "__main__":
    main()
