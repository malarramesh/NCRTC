#!/usr/bin/env bash
set -euo pipefail

# ==========================================================
# CONFIGURATION
# ==========================================================
BASE_DIR="./models_onnx"
CONVERT_SCRIPT_RUNNER="./_1_convert_all_to_tensorrt.sh"
TRITON_STRUCTURE_SCRIPT="./_2_create_structure_triton.sh"

TITLE="Model Conversion Scripts: ONNX → TensorRT/Triton"
DESC="Select ONNX model folders to convert and prepare for Triton.\nUse SPACE to toggle; ENTER to confirm; ESC to cancel."

# ==========================================================
# STEP 1: PREPARATION
# ==========================================================
if ! command -v whiptail >/dev/null 2>&1; then
  echo "[ERR] whiptail not installed. Install it with:"
  echo "  sudo apt-get update && sudo apt-get install -y whiptail"
  exit 1
fi

if [ ! -d "$BASE_DIR" ]; then
  echo "[ERR] Base directory not found: $BASE_DIR"
  exit 1
fi

VALID_FOLDERS=()
while IFS= read -r -d '' folder; do
  if [ -f "$folder/convert.sh" ] && compgen -G "$folder/*.onnx" > /dev/null; then
    VALID_FOLDERS+=("$folder")
  fi
done < <(find "$BASE_DIR" -maxdepth 1 -mindepth 1 -type d -print0)

if [ ${#VALID_FOLDERS[@]} -eq 0 ]; then
  echo "[INFO] No valid model folders found (must contain convert.sh and .onnx)"
  exit 0
fi

# ==========================================================
# STEP 2: INTERACTIVE CHECKLIST
# ==========================================================
CHECKLIST_ITEMS=()
for folder in "${VALID_FOLDERS[@]}"; do
  name=$(basename "$folder")
  CHECKLIST_ITEMS+=("$name" "$folder" OFF)
done

set +e
choices=$(whiptail --title "$TITLE" --checklist "$DESC" 20 70 10 \
  "${CHECKLIST_ITEMS[@]}" 3>&1 1>&2 2>&3)
status=$?
set -e

if [[ $status -ne 0 ]]; then
  echo "Cancelled."
  exit 1
fi

if [[ -z "$choices" ]]; then
  echo "No models selected."
  exit 0
fi

# Convert whiptail output to array safely
read -r -a choices_array <<< "$choices"

echo ""
echo "✅ Selected models:"
for choice in "${choices_array[@]}"; do
  folder=$(echo "$choice" | tr -d '"')
  echo " - $BASE_DIR/$folder"
done

# ==========================================================
# STEP 3: LOOP — CONVERT TO TENSORRT
# ==========================================================
echo ""
echo "🚀 Starting TensorRT conversion for selected models..."
for choice in "${choices_array[@]}"; do
  folder=$(echo "$choice" | tr -d '"')
  model_path="$BASE_DIR/$folder"

  if [ -f "$model_path/convert.sh" ]; then
    echo ""
    echo "🔧 Converting model: $folder"
    bash "$CONVERT_SCRIPT_RUNNER" "$model_path"
  else
    echo "⚠️ Skipping $folder — convert.sh not found."
  fi
done

# ==========================================================
# STEP 4: LOOP — CREATE TRITON STRUCTURE
# ==========================================================
echo ""
echo "📦 Creating Triton structure for models..."
for choice in "${choices_array[@]}"; do
  folder=$(echo "$choice" | tr -d '"')
  model_path="$BASE_DIR/$folder"
  model_name="$folder"

  config_path="$model_path/config.pbtxt"
  model_plan_path="./models_onnx/$model_name/model.plan"

  if [ ! -f "$model_plan_path" ]; then
    echo "⚠️ Model plan not found for $model_name — skipping."
    continue
  fi

  bash "$TRITON_STRUCTURE_SCRIPT" "$model_name" "$config_path" "$model_plan_path"
done

echo ""
echo "✅ All selected models have been processed successfully!"

