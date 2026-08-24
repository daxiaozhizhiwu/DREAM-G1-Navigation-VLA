#!/usr/bin/env bash
set -euo pipefail

# Fetch only into a dedicated cache. Existing files are retained and unzip -n
# never overwrites a previously extracted asset.
CACHE_ROOT="${DREAM_G1_ASSET_CACHE:-/home/dream/.cache/dream_g1_sim_assets}"
DATASET_DIR="$CACHE_ROOT/unitree_sim_isaaclab_usds"
EXTRACT_DIR="$CACHE_ROOT/extracted"
EXPECTED_COMMIT="394cf2448f8a9ed815c77c701a761f3d1ff1c8fb"
EXPECTED_USD_SHA256="01677e6ab1d321e72533dc42393500c17655584d7f272b328857ab5080ef7c98"
USD_RELATIVE="assets/robots/g1-29dof_wholebody_dex3/g1_29dof_with_dex3_rev_1_0.usd"

mkdir -p "$CACHE_ROOT" "$EXTRACT_DIR"
if [[ ! -d "$DATASET_DIR/.git" ]]; then
  GIT_LFS_SKIP_SMUDGE=1 git clone \
    https://huggingface.co/datasets/unitreerobotics/unitree_sim_isaaclab_usds \
    "$DATASET_DIR"
fi

ACTUAL_COMMIT="$(git -C "$DATASET_DIR" rev-parse HEAD)"
if [[ "$ACTUAL_COMMIT" != "$EXPECTED_COMMIT" ]]; then
  echo "unexpected asset repository commit: $ACTUAL_COMMIT" >&2
  echo "expected: $EXPECTED_COMMIT" >&2
  exit 3
fi

git -C "$DATASET_DIR" lfs pull --include=assets.zip
unzip -n "$DATASET_DIR/assets.zip" 'assets/robots/g1-29dof_wholebody_dex3/*' -d "$EXTRACT_DIR"

USD_PATH="$EXTRACT_DIR/$USD_RELATIVE"
ACTUAL_SHA256="$(sha256sum "$USD_PATH" | awk '{print $1}')"
if [[ "$ACTUAL_SHA256" != "$EXPECTED_USD_SHA256" ]]; then
  echo "G1 USD checksum mismatch: $ACTUAL_SHA256" >&2
  exit 4
fi

echo "$USD_PATH"
echo "sha256=$ACTUAL_SHA256"
echo "license=Apache-2.0 (declared by the official asset repository)"
