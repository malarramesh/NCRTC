#!/bin/bash

# Usage: ./_2_create_structure_triton.sh <model_name> <config.pbtxt_path> <model.plan_path>
# Example: ./_2_create_structure_triton.sh age ./models_onnx/age/config.pbtxt ./models_plan/age/model.plan

# Example Output
#  "├── age/"
#  "│   ├── 1/"
#  "│   │   └── model.plan"
#  "│   └── config.pbtxt"
# === Configuration ===
TRITON_ROOT="./models_tensorrt"   # Base folder for all Triton models

create_structure() {
    local model_name=$1
    local config_path=$2
    local model_plan_path=$3

    if [ -z "$model_name" ] || [ -z "$config_path" ] || [ -z "$model_plan_path" ]; then
        echo "Error: Missing arguments."
        echo "Usage: $0 <model_name> <config.pbtxt_path> <model.plan_path>"
        exit 1
    fi

    echo "Creating Triton structure for model: $model_name"

    # Create directories
    mkdir -p "$TRITON_ROOT/$model_name/1"

    # Copy config.pbtxt
    if [ -f "$config_path" ]; then
        cp "$config_path" "$TRITON_ROOT/$model_name/config.pbtxt"
        echo "📄 Copied config.pbtxt from: $config_path"
    else
        echo "⚠️ Warning: $config_path not found. Skipping config copy."
    fi

    # Copy model.plan
    if [ -f "$model_plan_path" ]; then
        cp "$model_plan_path" "$TRITON_ROOT/$model_name/1/model.plan"
        echo "🧠 Copied model.plan from: $model_plan_path"
    else
        echo "⚠️ Warning: $model_plan_path not found. Skipping model.plan copy."
    fi

    echo "✅ Structure created at: $TRITON_ROOT/$model_name/"
    echo ""
}

# === Main ===
create_structure "$1" "$2" "$3"
