
## Requirements

- Linux with an NVIDIA CUDA GPU (GraphDECO's rasterizer is CUDA-only)
- A CUDA-compatible PyTorch installation and CUDA compiler
- Python 3.10+
- I tested this on a GPU with a CUDA 13.0 driver.

The repository uses `uv`. The basic CPU-side environment is enough to validate
manifests and prepare datasets:

```bash
uv sync
uv run gs-pipeline --help
```

For training and rendering, use Linux with an NVIDIA GPU and first install a
CUDA/PyTorch combination supported by GraphDECO. Then build its CUDA extensions:

```bash
bash scripts/bootstrap.sh
```

The checkout is pinned and its local compatibility changes are recorded in `THIRD_PARTY.md`.

## 1. Describe the calibrated sequence

Create `cameras.json`; see `examples/cameras.example.json`. Paths are relative to the JSON. `K` can be global or overridden per frame. Every transform is a rigid 4x4 matrix. Set `pose_convention` to `world_to_camera` or `camera_to_world`. Coordinates follow COLMAP/OpenCV: camera X right, Y down, Z forward. Mark optional held-out frames with `"split": "test"`.

## 2. Prepare and train

The repo comes in with two ScanNet++ scenes for now. The scenes contain a folder of images, as well as a `transforms_undistorted.json` file of camera matrices and information. 

To run the 3DGS pipeline, run the `run_3dgs.sh` script while on a GPU runtime. It will guide you through the required data preprocessing that is necessary for the GraphDECO 3DGS to run. 
## 3. Render

To render a view, run the command
```
uv run gs-pipeline render-view \
  --model MODEL_PATH \
  --camera /path/to/novel-view.json \
  --output /path/to/novel-view.png
```
The `novel-view.json` is a `json` file similar to the `cameras.json` file, except it is for one single image. It should be in the structure:

```
{
  "pose_convention": "camera_to_world",
  "width": 1752,
  "height": 1168,
  "K": (a 3x3 intrinsic matrix),
  "transform": (a 4x4 extrinsic matrix)
}
```
While GraphDECO can handle any pose convention, the ScanNet pose data uses the `camera_to_world` convention. A good benchmark is to reuse the information from a particular test image to check performance.


### Evaluate a prompt against an image

```bash
uv run gs-pipeline clip-similarity --prompt "a chair next to a table" --image /path/to/render.png
```

The command prints the cosine similarity of the CLIP text and image embeddings
multiplied by 100. Scores range from `-100%` to `100%`, and higher values mean
greater alignment. The default model is `openai/clip-vit-base-patch32` and
the default device is CPU. The first run downloads the model if it is uncached.

## 4. Prepare semantic distillation targets

After RGB training, cache SAM2 masks and normalized CLIP embeddings for the
prepared training images. This command records the trained PLY as the frozen
geometry snapshot and never invokes the RGB optimizer:

```bash
gs-pipeline semantic-prepare \
  --model models/scene \
  --data dataset/scene/prepared \
  --output dataset/scene/semantic-cache \
  --iteration ITERATION \
  --views k \
  --view-seed seed
```

Model weights are downloaded through Hugging Face on the first run. The command
is resumable: records that already exist are skipped when the saved manifest
matches. Each compressed `.npz` record contains packed boolean masks, boxes,
SAM confidence scores, and float16 unit-normalized CLIP image embeddings.
The default benchmark uniformly samples 50 distinct training images before
running SAM or CLIP; use `--views 0` to preprocess every training image.
By default CLIP receives the literal black-background product `M_i * I`, as in
3DitScene; `--clip-mask-mode crop` is available for crop-based experiments.

Compress the cached CLIP vectors into a rasterizer-friendly latent space with
a small VAE:

```bash
gs-pipeline semantic-train-vae \
  --cache dataset/scene/semantic-cache \
  --output models/scene/semantic-vae \
  --latent-dim 3 \
  --epochs NUM_EPOCHS
```

The current objective is intentionally reconstruction MSE only; it does not add
a KL-divergence term. The saved `clip_vae.pt` exposes the deterministic encoder
mean for compressing both image and text CLIP features. Deterministic compressed
image features are also written below `semantic-vae/latents/`, with filenames
matching the source cache records.

The semantic training objective is available as
`gs_pipeline.semantic_loss.embedding_distillation_loss`. Given a rasterized
embedding image `E`, masks `M`, and one compressed CLIP target per mask, its
default reduction computes the literal 3DitScene objective
`sum_i ||(E - g(M_i * I)) * M_i||^2`. Use `reduction="mask_mean"` to give
different-sized masks equal weight during optimization.

Train one three-channel semantic vector per frozen Gaussian on a reproducible
uniform sample of 50 distinct training views:

```bash
gs-pipeline semantic-train \
  --model models/scene/model_folder \
  --data dataset/scene/graphdeco \
  --cache dataset/scene/semantic-cache \
  --vae dataset/scene/semantic-vae/clip_vae.pt \
  --output models/scene/scene-semantics \
  --iteration 30000 \
  --views 50 \
  --view-seed 0 \
  --epochs 10
```

The sampled filenames are saved in `sampled_views.json`. The trainer loads the
RGB PLY, freezes geometry, opacity, and SH appearance, disables topology
changes, and optimizes only the semantic tensor. Its default half-resolution
renders and mask chunking reduce memory use without changing the sampled view
set. The latest semantic checkpoint is `semantic_features.pt`; false-color
embedding previews are saved once per epoch.

Select Gaussian indices for both the movable object and its reference object:

```bash
gs-pipeline semantic-select \
  --semantics /models/scene-semantics/semantic_features.pt \
  --vae /data/scene/semantic-vae/clip_vae.pt \
  --prompt "Move the chair toward the table." \
  --threshold 0.55 \
  --output /models/scene-semantics/chair-table-selection.pt
```

For each object query, this decodes every Gaussian's semantic latent into the
full CLIP space and computes
`sigmoid(e_gaussian @ e_object - max_i(e_gaussian @ e_canonical_i))`, where the
canonical words are `object`, `thing`, `stuff`, and `item`. Embeddings are
unit-normalized before scoring. The output checkpoint stores the selected
Gaussian indices and their scores separately for every `--object` argument.
For a constrained `--prompt`, the first saved object is the movement target and
the second is its spatial reference. Repeated `--object` arguments remain
available when selection is used without an instruction.

Apply the prompt relation as a rigid translation to the target Gaussians and
write a new point-cloud PLY:

```bash
gs-pipeline semantic-move \
  --point-cloud /models/scene/point_cloud/iteration_30000/point_cloud.ply \
  --selection /models/scene-semantics/chair-table-selection.pt \
  --up-axis z \
  --output /models/edited-chair/point_cloud/iteration_30000/point_cloud.ply
```

Object centroids are weighted by their saved semantic relationship scores.
`toward` moves the target to the midpoint, `away_from` doubles its radial
distance from the reference, and `on_top` places it directly above the
reference at the original centroid separation. Only target Gaussian positions
change; all other PLY properties remain unchanged. The command refuses to
overwrite the source or an existing output file.

The novel-view path supports per-axis focal lengths and off-center principal points. Use `--white-background` if the model was trained with that GraphDECO option.

## Outputs

The trained splats are stored at `MODEL/point_cloud/iteration_N/point_cloud.ply`. Dataset renders are written below `MODEL/{train,test}/ours_N/renders`; arbitrary renders go to the requested output path.

GraphDECO is research software with its own non-commercial license; review `third_party/gaussian-splatting/LICENSE.md` before use.
