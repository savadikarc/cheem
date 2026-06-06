#!/bin/bash

if [ $# -lt 2 ]
    then
        echo "The script should be invoked as ./run.sh <GPU> <SEED>"
        exit 1
fi

if [ $# -gt 2 ]
    then
        echo "The script should be invoked as ./run.sh <GPU> <SEED>"
        exit 1
fi

# https://stackoverflow.com/questions/242538/unix-shell-script-find-out-which-directory-the-script-file-resides
# Absolute path to this script
SCRIPT=$(readlink -f "$0")
SCRIPT_DIR=$(dirname "$SCRIPT")
ROOT_DIR="$SCRIPT_DIR/../../.."

export PYTHONPATH=$ROOT_DIR:$PYTHONPATH

export CUDA_LAUNCH_BLOCKING=1

GPU=$1
SEED=$2

export CUDA_VISIBLE_DEVICES=$GPU

# Backbone
BACKBONE=deit_tiny_patch16_224.fb_in1k

# Benchmark
BENCHMARK=mtil

# Experiment settings
UNIT_TEST=''
UNIT_TEST_EPOCHS=5
EPOCHS=50

# LOG_WANDB=True
LOG_WANDB=False
WANDB_PROJECT=cheem-iccv25-ewc
WANDB_USERNAME=<USERNAME>
EXP_NAME=sprompts-$SEED

OUTPUT_DIR=$ROOT_DIR/artifacts/diet_tiny/$BENCHMARK/baselines/$EXP_NAME

CUDA_VISIBLE_DEVICES=$GPU python $SCRIPT_DIR/train_sprompts.py \
    ++model=$BACKBONE \
    ++root_dir=$ROOT_DIR \
    ++exp_name=$EXP_NAME \
    +training=sprompts \
    ++checkpoint=$CHECKPOINT_PATH \
    ++output_dir=$OUTPUT_DIR \
    ++seed=$SEED \
    ++log_wandb=$LOG_WANDB ++wandb_project=$WANDB_PROJECT ++wandb_username=$WANDB_USERNAME
