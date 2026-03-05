#!/bin/bash
set -euo pipefail

# ==========================================================
# CONFIGURATION
# ==========================================================
# Use first script argument as HTTP port, default to 18000 if not provided
HTTP_PORT="${1:-18000}"
GRPC_PORT=$((HTTP_PORT + 1))
METRICS_PORT=$((HTTP_PORT + 2))

IMAGE="nvcr.io/nvidia/tritonserver:22.06-py3"
CONTAINER_NAME="triton_server_run"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
MODEL_PATH="$SCRIPT_DIR/models_tensorrt"
LOG_DIR="$SCRIPT_DIR/logs"
LOG_FILE="$LOG_DIR/triton_server_$(date +%Y%m%d_%H%M%S).log"

mkdir -p "$LOG_DIR"

# ==========================================================
# DOCKER RUN
# ==========================================================
echo "Starting Triton Server..."
echo "Model repository: $MODEL_PATH"
echo "HTTP port: $HTTP_PORT"
echo "GRPC port: $GRPC_PORT"
echo "Metrics port: $METRICS_PORT"
echo "Logs will be saved to: $LOG_FILE"
echo ""

# Stop and remove existing container if any
docker stop "$CONTAINER_NAME" 2>/dev/null || true
docker rm "$CONTAINER_NAME" 2>/dev/null || true

if [ ! -d "$MODEL_PATH" ]; then
  echo "Error: Triton model directory not found at $MODEL_PATH"
  exit 1
fi

# Check port availability (host side)
for p in "$HTTP_PORT" "$GRPC_PORT" "$METRICS_PORT"; do
  if ss -ltn "( sport = :$p )" | awk 'NR>1{exit 1}'; then :; else
    echo "[ERR] Port $p already in use on host. Choose a different base port."
    exit 1
  fi
done



# Start container
docker run --gpus all --name "$CONTAINER_NAME" \
  -p "$HTTP_PORT":8000 \
  -p "$GRPC_PORT":8001 \
  -p "$METRICS_PORT":8002 \
  -v "$MODEL_PATH":/models \
  -d "$IMAGE" tritonserver \
    --model-repository=/models \
    --model-control-mode=explicit \
    --load-model=* \
    --strict-model-config=false \
    --log-verbose 1

# Wait a few seconds for container to start
sleep 2

# Stream logs to console AND save to file
docker logs -f "$CONTAINER_NAME" 2>&1 | tee "$LOG_FILE"
