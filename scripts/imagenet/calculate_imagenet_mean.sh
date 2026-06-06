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

# Backbone
COMPONENT=mlp_down

case "$MODEL_VARIANT" in
    vit_base)
        BACKBONE=vit_base_patch16_224
        ARTIFACT_MODEL_DIR=vit_base
        ;;
    deit_tiny|diet_tiny)
        BACKBONE=deit_tiny_patch16_224.fb_in1k
        ARTIFACT_MODEL_DIR=diet_tiny
        ;;
    *)
        echo "Unknown model variant: $MODEL_VARIANT"
        echo "Expected one of: vit_base, deit_tiny"
        exit 1
        ;;
esac

# LOG_WANDB=True
LOG_WANDB=False
WANDB_PROJECT=cheem
WANDB_USERNAME="<USERNAME>"
EXP_NAME=$COMPONENT-imagenet-mean

IMAGENET_MEAN_DIR=$ROOT_DIR/artifacts/$ARTIFACT_MODEL_DIR/$COMPONENT-imagenet-mean
OUTPUT_DIR=$IMAGENET_MEAN_DIR

TASK_IDX=0
CUDA_VISIBLE_DEVICES=$GPU python $SCRIPT_DIR/imagenet_means.py \
    ++model=$BACKBONE \
    ++task_idx=$TASK_IDX \
    ++exp_name=$EXP_NAME \
    ++root_dir=$ROOT_DIR \
    +training=cheem_finetune \
    ++training.mean_key=mlp_mean \
    ++training.cheem_component=$COMPONENT ++training.batch_size=128 \
    ++output_dir=$OUTPUT_DIR \
    ++seed=$SEED \
    ++log_wandb=$LOG_WANDB ++wandb_project=$WANDB_PROJECT ++wandb_username=$WANDB_USERNAME \
