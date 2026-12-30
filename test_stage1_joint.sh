#!/bin/bash

# ========================================
# Stage 1 Testing: Global Fusion + Segmentation
# ========================================
set -e

GPU_ID=${1:-${GPU_ID:-1}}
CHECKPOINT=${CHECKPOINT:-"./pretrained_weights/stage1/stage1_best_model_best.pth.tar"}
DATA_ROOT=${DATA_ROOT:-"./data"}
TEST_JSON=${TEST_JSON:-"${DATA_ROOT}/test_index.json"}
OUTPUT_DIR=${OUTPUT_DIR:-"./outputs_stage1_$(date +%Y%m%d_%H%M%S)"}
CLIP_MODEL=${CLIP_MODEL:-"RN50"}
NUM_QUERY=${NUM_QUERY:-16}
FUSION_DIM=${FUSION_DIM:-768}
TIME_STEPS=${TIME_STEPS:-17}
SEG_THRESH=${SEG_THRESH:-0.35}
IMAGE_SIZE=${IMAGE_SIZE:-480}


if [ ! -f "$CHECKPOINT" ]; then
    echo "Error: Stage 1 checkpoint not found at $CHECKPOINT"
    echo "Please run train_stage1.sh first or set CHECKPOINT to an existing file."
    exit 1
fi

mkdir -p "$OUTPUT_DIR"

echo "=== Debug Info ==="
echo "GPU_ID: ${GPU_ID}"
echo "CHECKPOINT: ${CHECKPOINT}"
echo "DATA_ROOT: ${DATA_ROOT}"
echo "=================="

python test_crif.py \
    --gpu ${GPU_ID} \
    --workers 4 \
    --clip_model ${CLIP_MODEL} \
    --batch_size 1 \
    --size ${IMAGE_SIZE} \
    --data_root "${DATA_ROOT}" \
    --test_json "${TEST_JSON}" \
    --time ${TIME_STEPS} \
    --resume ${CHECKPOINT} \
    --seg_thresh ${SEG_THRESH} \
    --test_stage 1 \
    --seg_thresh_sweep "0.3,0.35,0.4,0.45,0.5" \
    --tunelang \
    --output_dir ${OUTPUT_DIR} \

printf "\nStage 1 testing completed! Results saved to %s\n" "$OUTPUT_DIR"
