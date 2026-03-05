#!/bin/bash
########################################################
# Usage:
#   bash ./_1_convert_all_to_tensorrt.sh <path_to_model_folder>
#
# Example:
#   bash ./_1_convert_all_to_tensorrt.sh ./models_onnx/age
#
# Description:
#   This script runs a Dockerized Triton conversion job for a given model folder.
#   It expects the folder to contain a conversion script (default: convert.sh)
#   and one or more .onnx models.
#   All logs are saved to ./logs/convert_<model_name>.log
########################################################

set -euo pipefail

# --------------------------- 0. Configuration ---------------------------
IMAGE="nvcr.io/nvidia/tritonserver:22.06-py3"
NAME="triton_conversion"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HOST_DIR="$SCRIPT_DIR"
CONVERT_SCRIPT_NAME="convert.sh"
LOG_DIR="./logs"

# --------------------------- 1. Parse Arguments + Check Folder ---------------------------
FOLDER_PATH=$1
if [ -z "$FOLDER_PATH" ]; then
  echo "Error: Missing argument."
  echo "Usage: $0 <path_to_model_folder>"
  exit 1
fi

if [ ! -d "$FOLDER_PATH" ]; then
  echo "Error: Folder not found: $FOLDER_PATH"
  exit 1
fi

CONVERT_SCRIPT="$FOLDER_PATH/$CONVERT_SCRIPT_NAME"
if [ ! -f "$CONVERT_SCRIPT" ]; then
  echo "Error: $CONVERT_SCRIPT_NAME not found in $FOLDER_PATH"
  exit 1
fi

mkdir -p "$LOG_DIR"
MODEL_NAME=$(basename "$FOLDER_PATH")
LOG_FILE="$LOG_DIR/convert_${MODEL_NAME}_$(date +%Y%m%d_%H%M%S).log"

# --------------------------- 2. Run Docker Container ---------------------------
echo "🚀 Running Triton conversion for folder: $FOLDER_PATH"
echo "📜 Logs will be saved to: $LOG_FILE"
echo ""

docker rm -f "$NAME" >/dev/null 2>&1 || true

# Run and tee output to both screen and file
docker run --gpus all --rm --name "$NAME" \
  --ipc=host --ulimit memlock=-1 --ulimit stack=67108864 \
  -v "$HOST_DIR":/project \
  -it "$IMAGE" \
  bash -lc "cd /project/$FOLDER_PATH && bash $CONVERT_SCRIPT_NAME" \
  2>&1 | tee "$LOG_FILE"

echo ""
echo "✅ Conversion finished. Logs saved at: $LOG_FILE"
