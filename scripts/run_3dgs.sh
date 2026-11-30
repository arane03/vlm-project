#!/usr/bin/env bash

set -euo pipefail

read -r -p "Enter the scene name: " SCENE

SCENE_DIR="dataset/${SCENE}"
CAMERA_FILE="${SCENE_DIR}/cameras.json"
PREPARED_DIR="${SCENE_DIR}/prepared"

if [[ ! -d "$SCENE_DIR" ]]; then
    echo "Error: Scene '$SCENE' does not exist at '$SCENE_DIR'." >&2
    exit 1
fi

if [[ ! -f "$CAMERA_FILE" ]]; then
    ./scripts/convert_to_format.sh "$SCENE_DIR"
else
    echo "A cameras.json file already exists. Moving on."
fi

if [[ ! -d "$PREPARED_DIR" ]]; then
    uv run gs-pipeline prepare \
    --manifest "$CAMERA_FILE" \
    --output "$PREPARED_DIR"
else
    echo "A prepared folder already exists. Moving on."
fi

read -r -p "Do you want to run a 3DGS rendering? [y/N] " RUN_3DGS

case "$RUN_3DGS" in
    y|Y|yes|YES)
        read -r -p "Enter the number of iterations: " ITERATIONS

        if [[ ! "$ITERATIONS" =~ ^[1-9][0-9]*$ ]]; then
            echo "Error: Iterations must be a positive integer." >&2
            exit 1
        fi

        OUTPUT_DIR="models/${SCENE}/model-${ITERATIONS}"

        uv run gs-pipeline train \
            --data "$PREPARED_DIR" \
            --output "$OUTPUT_DIR" \
            --iterations "$ITERATIONS" \
            --eval

        PLY_FILE="$(find "$OUTPUT_DIR" -type f -name '*.ply' -print -quit)"

        if [[ -n "$PLY_FILE" ]]; then
            echo "PLY file: $PLY_FILE"
        else
            echo "Warning: No .ply file was found in '$OUTPUT_DIR'." >&2
        fi
        ;;
    *)
        echo "3DGS rendering skipped."
        exit 0
        ;;
esac