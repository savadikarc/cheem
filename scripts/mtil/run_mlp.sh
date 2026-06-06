#!/bin/bash

if [ $# -lt 2 ]
    then
        echo "The script should be invoked as ./run.sh <GPU> <SEED> [vit_base|deit_tiny]"
        exit 1
fi

if [ $# -gt 3 ]
    then
        echo "The script should be invoked as ./run.sh <GPU> <SEED> [vit_base|deit_tiny]"
        exit 1
fi

# https://stackoverflow.com/questions/242538/unix-shell-script-find-out-which-directory-the-script-file-resides
# Absolute path to this script
SCRIPT=$(readlink -f "$0")
SCRIPT_DIR=$(dirname "$SCRIPT")
ROOT_DIR="$SCRIPT_DIR/../.."

export PYTHONPATH=$ROOT_DIR:$PYTHONPATH

GPU=$1
SEED=$2
MODEL_VARIANT=${3:-vit_base}

export CUDA_VISIBLE_DEVICES=$GPU

# Backbone
COMPONENT=mlp_down

case "$MODEL_VARIANT" in
    vit_base)
        BACKBONE=vit_base_patch16_224
        ARTIFACT_MODEL_DIR=vit_base
        EXP_SUFFIX=vit_base
        ;;
    deit_tiny|diet_tiny)
        BACKBONE=deit_tiny_patch16_224.fb_in1k
        ARTIFACT_MODEL_DIR=diet_tiny
        EXP_SUFFIX=-diet_tiny
        ;;
    *)
        echo "Unknown model variant: $MODEL_VARIANT"
        echo "Expected one of: vit_base, deit_tiny"
        exit 1
        ;;
esac

# Benchmark
BENCHMARK=mtil
NUM_TASKS=12

EPOCHS=50

LOG_WANDB=False
WANDB_PROJECT=cheem
WANDB_USERNAME="<USERNAME>"
EXP_NAME=ee-$SEED$EXP_SUFFIX

OUTPUT_DIR=$ROOT_DIR/artifacts/$ARTIFACT_MODEL_DIR/$BENCHMARK/$EXP_NAME
IMAGENET_MEAN_DIR=$ROOT_DIR/artifacts/$ARTIFACT_MODEL_DIR/$COMPONENT-imagenet-mean

for TASK_IDX in $(seq 1 `expr $NUM_TASKS - 1`)
do
    if [ $TASK_IDX -eq 1 ]
    then
        CHECKPOINT_PATH=$IMAGENET_MEAN_DIR/means.pth
    else
        PREV_TASK_IDX=`expr $TASK_IDX - 1`
        CHECKPOINT_PATH=$OUTPUT_DIR/checkpoints/checkpoint_$PREV_TASK_IDX.pth.tar
    fi
    
    CUDA_VISIBLE_DEVICES=$GPU python $SCRIPT_DIR/search.py \
        ++model=$BACKBONE \
        ++root_dir=$ROOT_DIR \
        ++exp_name=$EXP_NAME \
        ++task_idx=$TASK_IDX \
        +training=cheem_supernet \
        ++training.mean_key=mlp_mean \
        ++training.cheem_component=$COMPONENT \
        ++checkpoint=$CHECKPOINT_PATH \
        ++output_dir=$OUTPUT_DIR \
        ++seed=$SEED \
        ++log_wandb=$LOG_WANDB ++wandb_project=$WANDB_PROJECT ++wandb_username=$WANDB_USERNAME

    CUDA_VISIBLE_DEVICES=$GPU python $SCRIPT_DIR/finetune.py \
        ++model=$BACKBONE \
        ++root_dir=$ROOT_DIR \
        ++exp_name=$EXP_NAME \
        ++task_idx=$TASK_IDX \
        +training=cheem_finetune \
        ++training.mean_key=mlp_mean \
        ++training.cheem_component=$COMPONENT \
        ++checkpoint=$CHECKPOINT_PATH \
        ++output_dir=$OUTPUT_DIR \
        ++seed=$SEED \
        ++log_wandb=$LOG_WANDB ++wandb_project=$WANDB_PROJECT ++wandb_username=$WANDB_USERNAME

    CUDA_VISIBLE_DEVICES=$GPU python $SCRIPT_DIR/evaluate.py \
        ++model=$BACKBONE \
        ++root_dir=$ROOT_DIR \
        ++exp_name=$EXP_NAME \
        ++task_idx=$TASK_IDX \
        +training=cheem_finetune \
        ++training.mean_key=mlp_mean \
        ++training.cheem_component=$COMPONENT \
        ++checkpoint=$OUTPUT_DIR/checkpoints/checkpoint_$TASK_IDX.pth.tar \
        ++output_dir=$OUTPUT_DIR \
        ++seed=$SEED \
        ++log_wandb=$LOG_WANDB ++wandb_project=$WANDB_PROJECT ++wandb_username=$WANDB_USERNAME
done
