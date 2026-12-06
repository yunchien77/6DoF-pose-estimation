#!/bin/bash
# Complete-shape auxiliary loss on the coarse stage (docs/experiments/coarse_matching.md#e-completion_aux; model/completion_aux.py).
# Same training as the R0 runs plus lambda x Chamfer(head(last-block features) -> full mesh points), on the reference and the query side.
# Data: MegaPose tar shards + output/shape_points (scripts/data/build_megapose_shape_points.py), loader
# core/unopose/provider/pfoneref_training_dataset_v2_tar_shape.py (same samples as the plain tar loader).
#
# Usage: LAM=<lambda> scripts/queue/train_completion.sh <finetune|retrain> <gpus, e.g. 3 or 0,1,2,3>     (look at nvidia-smi first; run inside tmux)
#   finetune  lambda screen: from the deployed weights (output/finetune_label/init_R0_weights.pth), the recipe of the C30 control
#             (scripts/queue/finetune_coarse_label.sh: Adam, LR 3e-5 after a 300-step warm-up, cosine over ITERS=10000, seed 1, tar data),
#             checkpoints every 2500 steps, so each checkpoint has a C30 counterpart at the same step (output/finetune_label/C30/ckpts)
#             output: output/completion/ft_lam<LAM>/
#   retrain   from scratch with the R0 retrain recipe (scripts/queue/retrain_arm_tar.sh R0: lr 1e-4, 1000-step warm-up, cosine, 188341 steps),
#             the control is output/retrain/R0/eval_ckpts/model_final.pth; output: output/completion/retrain_lam<LAM>/
#   LAM=10  SIDES=both|ref  ITERS  CKPT_EVERY  NW=4 (loader workers per GPU)  PER_GPU=4  RESUME=1  RESERVE_GB=20  AUTO_RESUME=10 (retrain)
#   RESUME_MIN_MB=16000 RESUME_STABLE_MIN=1 (retrain): an auto-resume starts 15 s after the stop as soon as the host has RESUME_MIN_MB
#             available and the GPUs are free (RESUME_STABLE_MIN > 1: that many consecutive passing checks one minute apart)
#   KEEP_EVERY=30000 (retrain): the checkpointer keeps only the last 2 checkpoints (~0.6 GB each), so every KEEP_EVERY steps one is hard-linked
#             into <out>/eval_ckpts/ (kept for the mid-training evaluations; a hard link costs no extra space while the original exists)
#   POSELOSS_PROBE=1 with ITERS=20: logs the gradient norm of every loss term wrt the coarse parameters (to set lambda)
# Batch 32 always (1, 2 or 4 GPUs with gradient accumulation).  Log: output/logs_diag/completion_<tag>.log
set -e -o pipefail
MODE=$1; GPUS=$2
[[ "$MODE" == finetune || "$MODE" == retrain ]] || { echo "mode must be finetune or retrain"; exit 1; }
[[ -n "$GPUS" ]] || { echo "give the GPUs, e.g. 3"; exit 1; }
LAM=${LAM:-10}; SIDES=${SIDES:-both}
IFS=',' read -ra G <<< "$GPUS"; NGPU=${#G[@]}
PER_GPU=${PER_GPU:-4}
(( 32 % (PER_GPU * NGPU) == 0 )) || { echo "PER_GPU x number of GPUs must divide 32 (use 1, 2 or 4 GPUs)"; exit 1; }
ACCUM=$((32 / (PER_GPU * NGPU))); NW=${NW:-4}
cd "$(dirname "$0")/../.."
PROJ=$(pwd)
for f in output/shape_points/GSO.npy output/shape_points/ShapeNetCore.npy datasets/MegaPose-Training-Data/tar_index/meta.json; do
  [[ -f $f ]] || { echo "missing $f"; exit 1; }
done
source ~/anaconda3/etc/profile.d/conda.sh && conda activate unopose
TAG=${MODE/finetune/ft}_lam$LAM; [[ "$SIDES" != both ]] && TAG=${TAG}_$SIDES
if [[ "$MODE" == finetune ]]; then
  ITERS=${ITERS:-10000}; FULL=10000
  INIT=$PROJ/output/finetune_label/init_R0_weights.pth
  [[ -f $INIT ]] || { echo "missing $INIT (scripts/queue/finetune_coarse_label.sh builds it)"; exit 1; }
  # the schedule is that of a 10000-step run even when ITERS is shorter, so step k matches C30's step k
  SCHED=("optimizer.lr=3e-5" "lr_multiplier.warmup_iters=300" "lr_multiplier.total_iters=$FULL" "lr_multiplier.anneal_point=$(python -c "print(300 / $FULL)")"
         "misc.load_from='$INIT'" "train.checkpointer.period=${CKPT_EVERY:-2500}" "train.checkpointer.max_to_keep=None")
  PORT=29631
else
  FULL=188341; ITERS=${ITERS:-$FULL}
  SCHED=("lr_multiplier.total_iters=$ITERS" "lr_multiplier.anneal_point=$(python -c "print(min(1000 / $ITERS, 1.0))")" "misc.load_from=''"
         "train.checkpointer.period=${CKPT_EVERY:-1000}")
  PORT=29632
fi
[[ "$ITERS" != "$FULL" ]] && TAG=${TAG}_it$ITERS
OUT=$PROJ/output/completion/$TAG
mkdir -p "$OUT" output/logs_diag
CM=model.cfg.coarse_point_matching
OPTS=(
  "misc.output_dir='$OUT'" "misc.exp_name='completion_$TAG'" "misc.world_size=$NGPU"
  "dataloader.train.total_batch_size=$((PER_GPU * NGPU))" "dataloader.train.num_workers=$NW" "dataloader.train.dataset.num_img_per_epoch=$((FULL * 32))"
  "train.grad_accum_steps=$ACCUM" "train.max_iter=$ITERS" "train.eval_period=0" "train.skip_final_test=True"
  "train.reserve_gpu_gb=${RESERVE_GB:-20}" "train.seed=1"
  "dataloader.train.dataset._target_='core.unopose.provider.pfoneref_training_dataset_v2_tar_shape.DatasetPoseFreeOneRefv2TarShape'"
  "$CM.completion_weight=$LAM" "$CM.completion_sides='$SIDES'"
  "${SCHED[@]}"
)
(( NGPU > 1 )) && OPTS+=("misc.ddp.find_unused_parameters=True")   # fine_point_matching.dis_proj is never called (see retrain_arm.sh)

LOG=output/logs_diag/completion_$TAG.log
DONE=output/logs_diag/retrain_done.log
trap 'echo "$(date "+%F %T") stopped by user completion $TAG" | tee -a $DONE; exit 130' INT TERM HUP
free_ok() {   # RESUME_MIN_MB (default 16 GB) host RAM available and every GPU of the run below 3 GB in use
  (( $(free -m | awk '/Mem:/{print $7}') >= ${RESUME_MIN_MB:-16000} )) || return 1
  local g
  for g in ${GPUS//,/ }; do (( $(nvidia-smi -i $g --query-gpu=memory.used --format=csv,noheader,nounits) < 3000 )) || return 1; done
}
if [[ "$MODE" == retrain ]]; then   # milestone keeper, stops with this script
  KEEP=$OUT/eval_ckpts; mkdir -p "$KEEP"
  ( while kill -0 $$ 2>/dev/null; do
      for f in "$OUT"/ckpts/model_*.pth; do
        [[ -f $f ]] || continue
        k=$(basename "$f" .pth); k=${k#model_}; [[ "$k" =~ ^[0-9]+$ ]] || continue; k=$((10#$k + 1))
        (( k % ${KEEP_EVERY:-30000} == 0 )) && [[ ! -e $KEEP/$(basename "$f") ]] && ln "$f" "$KEEP/" 2>/dev/null
      done
      sleep 300
    done ) &
fi
TRY=0
while :; do
  echo "$(date '+%F %T') start completion $TAG gpus=$GPUS per_gpu=$PER_GPU accum=$ACCUM iters=$ITERS lam=$LAM sides=$SIDES${RESUME:+ resume}" | tee -a $DONE
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=$PROJ CUDA_VISIBLE_DEVICES=$GPUS python core/unopose/main_unopose.py \
    --config-file configs/main_cfg.py --num-gpus $NGPU --dist-url tcp://127.0.0.1:$PORT ${RESUME:+--resume} "${OPTS[@]}" 2>&1 | tee -a "$LOG" | grep --line-buffered -a "iter:\|probe grad-norm" \
    && STATUS=0 || STATUS=$?
  echo "$(date '+%F %T') end completion $TAG exit $STATUS" | tee -a $DONE
  [[ "$MODE" == retrain ]] || break
  (( STATUS == 0 || TRY >= ${AUTO_RESUME:-10} )) && break
  TRY=$((TRY + 1)); RESUME=1
  echo "$(date '+%F %T') auto-resume $TRY for completion $TAG: resuming as soon as the same GPUs ($GPUS) are free and ${RESUME_MIN_MB:-16000} MB RAM is available" | tee -a $DONE
  sleep 15   # let the stopped processes release their GPU memory
  OK=0
  while :; do   # resume at the first check that passes (RESUME_STABLE_MIN=n: n consecutive passing checks one minute apart)
    if free_ok; then OK=$((OK + 1)); else OK=0; fi
    (( OK >= ${RESUME_STABLE_MIN:-1} )) && break
    sleep 60
  done
done
