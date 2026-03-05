#!/bin/bash
set -euo pipefail

CONTAINER_NAME="triton_server_run"

docker stop "$CONTAINER_NAME" 2>/dev/null || true
docker rm "$CONTAINER_NAME" 2>/dev/null || true