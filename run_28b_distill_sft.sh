#!/usr/bin/env bash
# Full SFT entry point for the exported 28B Qwen4-tokenizer + RWKV7 model.
# Architecture/vocab/context/pad/chunk sizes come from --distill MODEL_DIR/rwkv_config.json.
set -eo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$REPO_DIR/scripts/setup_rwkv_cuda_env.sh"

DISTILL_MODEL_DIR="${DISTILL_MODEL_DIR:-/hikscale/models/XiaoKe/28b-distill-ctx4096-qwen4-2026-12-06-pth/sft/iter_0212500}"
DATA_FILE="${DATA_FILE:-/mnt/data/Datas/xiaoke_28B_distill/sft/binidx/ctx4096_qwen4_packed}"
SFT_MASK_FILE="${SFT_MASK_FILE:-}"
LOAD_MODEL="${LOAD_MODEL:-}"
PROJ_DIR="${PROJ_DIR:-$REPO_DIR/outs/28b-distill-sft}"

CTX_LEN="${CTX_LEN:-4096}"
EPOCH_STEPS="${EPOCH_STEPS:-1000}"
EPOCH_COUNT="${EPOCH_COUNT:-1}"
SFT_ONE_PASS="${SFT_ONE_PASS:-1}"
SFT_TRAIN_SHUFFLE="${SFT_TRAIN_SHUFFLE:-1}"
SFT_TRAIN_SHUFFLE_SEED="${SFT_TRAIN_SHUFFLE_SEED:-1234}"
EPOCH_SAVE="${EPOCH_SAVE:-1}"
SAVE_EVERY_N_STEPS="${SAVE_EVERY_N_STEPS:-0}"
SAVE_AT_STEP="${SAVE_AT_STEP:-0}"
KEEP_LAST_N_CHECKPOINTS="${KEEP_LAST_N_CHECKPOINTS:-3}"

MICRO_BSZ="${MICRO_BSZ:-1}"
ACCUMULATE_GRAD_BATCHES="${ACCUMULATE_GRAD_BATCHES:-1}"
SP_SIZE="${SP_SIZE:-1}"
DP_SIZE="${DP_SIZE:-0}"
GRAD_CP="${GRAD_CP:-1}"

LR_INIT="${LR_INIT:-5e-7}"
LR_FINAL="${LR_FINAL:-1e-7}"
LR_WSD_DECAY_ITERS="${LR_WSD_DECAY_ITERS:-0}"
LR_WSD_DECAY_STYLE="${LR_WSD_DECAY_STYLE:-cosine}"
WARMUP_STEPS="${WARMUP_STEPS:-100}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.1}"
BETA1="${BETA1:-0.9}"
BETA2="${BETA2:-0.995}"
ADAM_EPS="${ADAM_EPS:-1e-8}"
GRAD_CLIP="${GRAD_CLIP:-1.0}"
KERNEL="${KERNEL:-@rwkv3}"
HEAD_CHUNK="${HEAD_CHUNK:-0}"
SFT_MASKED_CE_CHUNK="${SFT_MASKED_CE_CHUNK:-0}"
SFT_MASKED_FUSED_CE_CHUNK="${SFT_MASKED_FUSED_CE_CHUNK:-0}"

FP8="${FP8:-0}"
FP8_SCOPE="${FP8_SCOPE:-ffn}"
FP8_BACKWARD="${FP8_BACKWARD:-1}"

N_NODE="${N_NODE:-1}"
GPU_PER_NODE="${GPU_PER_NODE:-8}"
STRATEGY="${STRATEGY:-deepspeed_stage_3_offload}"
DS_BUCKET_MB="${DS_BUCKET_MB:-64}"
DS_OFFLOAD_PIN_MEMORY="${DS_OFFLOAD_PIN_MEMORY:-1}"
DS_STAGE3_PARAM_PERSISTENCE_THRESHOLD="${DS_STAGE3_PARAM_PERSISTENCE_THRESHOLD:-0}"
DS_STAGE3_PREFETCH_BUCKET_SIZE="${DS_STAGE3_PREFETCH_BUCKET_SIZE:-5000000}"
DS_STAGE3_MAX_LIVE_PARAMETERS="${DS_STAGE3_MAX_LIVE_PARAMETERS:-200000000}"
MASTER_PORT="${MASTER_PORT:-29680}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3,4,5,6,7}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$REPO_DIR/.torch_extensions}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-9.0}"
export MAX_JOBS="${MAX_JOBS:-16}"
export MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
export MASTER_PORT

if [[ ! -d "$DISTILL_MODEL_DIR" ]]; then
  echo "Missing DISTILL_MODEL_DIR: $DISTILL_MODEL_DIR" >&2
  exit 1
fi
if [[ ! -f "$DISTILL_MODEL_DIR/rwkv_config.json" ]]; then
  echo "Missing rwkv_config.json in $DISTILL_MODEL_DIR" >&2
  exit 1
fi
if [[ -z "$SFT_MASK_FILE" ]]; then
  for suffix in .bin .idx .mask.bin .mask.idx; do
    if [[ ! -f "${DATA_FILE}${suffix}" ]]; then
      echo "Missing SFT dataset file: ${DATA_FILE}${suffix}" >&2
      exit 1
    fi
  done
fi
mkdir -p "$PROJ_DIR" "$TORCH_EXTENSIONS_DIR"

EXTRA_ARGS=()
if [[ -n "$SFT_MASK_FILE" ]]; then
  EXTRA_ARGS+=(--sft_mask_file "$SFT_MASK_FILE")
fi
if [[ -n "$LOAD_MODEL" ]]; then
  EXTRA_ARGS+=(--load_model "$LOAD_MODEL")
fi
FP8_ARGS=()
if [[ "$FP8" == "1" ]]; then
  FP8_ARGS+=(--fp8 --fp8_scope "$FP8_SCOPE" --fp8_backward "$FP8_BACKWARD")
fi
FREEZE_ARGS=()
if [[ "${FREEZE_EMB:-0}" == "1" ]]; then
  FREEZE_ARGS+=(--freeze_emb)
fi
if [[ "${FREEZE_HEAD:-0}" == "1" ]]; then
  FREEZE_ARGS+=(--freeze_head)
fi
if [[ "${FREEZE_EMBEDDINGS:-0}" == "1" ]]; then
  FREEZE_ARGS+=(--freeze_embeddings)
fi

"$PYTHON_BIN" train.py --distill "$DISTILL_MODEL_DIR" "${EXTRA_ARGS[@]}" \
 --wandb "${WANDB_PROJECT:-}" --proj_dir "$PROJ_DIR" --my_testing "x070" \
 --ctx_len "$CTX_LEN" --train_stage 0 --epoch_steps "$EPOCH_STEPS" --epoch_count "$EPOCH_COUNT" --epoch_begin "${EPOCH_BEGIN:-0}" \
 --sft_one_pass "$SFT_ONE_PASS" --sft_train_shuffle "$SFT_TRAIN_SHUFFLE" --sft_train_shuffle_seed "$SFT_TRAIN_SHUFFLE_SEED" \
 --data_file "$DATA_FILE" --data_type sft_binidx \
 --sft_masked_ce_chunk "$SFT_MASKED_CE_CHUNK" --sft_masked_fused_ce_chunk "$SFT_MASKED_FUSED_CE_CHUNK" \
 --num_nodes "$N_NODE" --sp_size "$SP_SIZE" --dp_size "$DP_SIZE" --micro_bsz "$MICRO_BSZ" --accumulate_grad_batches "$ACCUMULATE_GRAD_BATCHES" \
 --kernel "$KERNEL" --lr_init "$LR_INIT" --lr_final "$LR_FINAL" --lr_wsd_decay_iters "$LR_WSD_DECAY_ITERS" --lr_wsd_decay_style "$LR_WSD_DECAY_STYLE" \
 --warmup_steps "$WARMUP_STEPS" --beta1 "$BETA1" --beta2 "$BETA2" --adam_eps "$ADAM_EPS" \
 --weight_decay "$WEIGHT_DECAY" --grad_clip "$GRAD_CLIP" --epoch_save "$EPOCH_SAVE" --save_every_n_steps "$SAVE_EVERY_N_STEPS" --save_at_step "$SAVE_AT_STEP" --keep_last_n_checkpoints "$KEEP_LAST_N_CHECKPOINTS" \
 --head_size 64 --head_chunk "$HEAD_CHUNK" \
 --accelerator gpu --devices "$GPU_PER_NODE" --precision bf16 --strategy "$STRATEGY" --grad_cp "$GRAD_CP" --enable_progress_bar True \
 --ds_bucket_mb "$DS_BUCKET_MB" --ds_offload_pin_memory "$DS_OFFLOAD_PIN_MEMORY" --ds_stage3_param_persistence_threshold "$DS_STAGE3_PARAM_PERSISTENCE_THRESHOLD" \
 --ds_stage3_prefetch_bucket_size "$DS_STAGE3_PREFETCH_BUCKET_SIZE" --ds_stage3_max_live_parameters "$DS_STAGE3_MAX_LIVE_PARAMETERS" --master_port "$MASTER_PORT" \
 "${FP8_ARGS[@]}" "${FREEZE_ARGS[@]}"
