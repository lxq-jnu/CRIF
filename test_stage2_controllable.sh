#!/bin/bash

# ========================================
# Stage 2 Testing: Controllable Fusion
# ========================================
set -e

GPU_ID=${1:-${GPU_ID:-0}}
CHECKPOINT=${CHECKPOINT:-"./pretrained_weights/stage2_ir/stage2_ir_best_loss_model_best.pth.tar"}
DATA_ROOT=${DATA_ROOT:-"./data"}
TEST_JSON=${TEST_JSON:-"${DATA_ROOT}/test_index.json"}
OUTPUT_DIR=${OUTPUT_DIR:-"./outputs_stage2_$(date +%Y%m%d_%H%M%S)"}
CLIP_MODEL=${CLIP_MODEL:-"RN50"}
TIME_STEPS=${TIME_STEPS:-17}
SEG_THRESH=${SEG_THRESH:-0.35}
IMAGE_SIZE=${IMAGE_SIZE:-480}

if [ ! -f "$CHECKPOINT" ]; then
    # If the default checkpoint is absent, use the newest Stage-2 IR checkpoint
    # from the same pretrained_weights directory.
    AUTO_CHECKPOINT=$(ls -t ./pretrained_weights/stage2_ir/*_best_loss_model_best.pth.tar 2>/dev/null | head -n 1 || true)
    if [ -n "$AUTO_CHECKPOINT" ]; then
        CHECKPOINT="$AUTO_CHECKPOINT"
    fi
fi

if [ ! -f "$CHECKPOINT" ]; then
    echo "Error: Stage 2 checkpoint not found at $CHECKPOINT"
    echo "Expected: ./pretrained_weights/stage2_ir/stage2_ir_best_loss_model_best.pth.tar"
    echo "You can specify it explicitly with:"
    echo "  CHECKPOINT=<path_to_stage2_ckpt> bash test_stage2_controllable.sh ${GPU_ID}"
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
    --data_root ${DATA_ROOT} \
    --test_json ${TEST_JSON} \
    --tunelang \
    --time ${TIME_STEPS} \
    --resume ${CHECKPOINT} \
    --seg_thresh ${SEG_THRESH} \
    --test_stage 2 \
    --use_original_size \
    --output_dir ${OUTPUT_DIR} \

printf "\nStage 2 testing completed! Results saved to %s\n" "$OUTPUT_DIR"
