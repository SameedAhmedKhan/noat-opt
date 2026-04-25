# NOAT-OPT

NOAT-OPT is an OPT-focused research codebase for training, evaluating, and quantizing causal language models with no-op-aware attention and low-precision workflows.

## Repository Layout

- `core`: OPT training, evaluation, and quantization code
- `scripts`: OPT batch scripts
- `vendor`: local dependency overlays used by the compression workflow

## Setup

```bash
conda create -n noat_opt python=3.9
conda activate noat_opt
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
export LC_ALL=C.UTF-8
export LANG=C.UTF-8
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

## Quick Start

Run causal language model training:

```bash
cd core
accelerate launch --config_file accelerate_configs/1gpu_fp16.yaml run_clm.py \
  --pad_to_max_length \
  --dataset_setup wikitext_103 \
  --model_type opt \
  --tokenizer_name facebook/opt-350m \
  --max_seq_length 2048 \
  --block_size 512 \
  --learning_rate 0.0004 \
  --lr_scheduler_type linear \
  --max_train_steps 125000 \
  --num_warmup_steps 2000 \
  --gradient_accumulation_steps 4 \
  --max_grad_norm 1.0 \
  --weight_decay 0.1 \
  --config_path model_configs/opt-12L12H.yaml \
  --attn_gate_type conditional_per_head \
  --attn_gate_init 0.25 \
  --attn_softmax softmax1 \
  --output_dir output/softmax1_opt
```

Run quantized validation:

```bash
cd core
accelerate launch --config_file accelerate_configs/1gpu_no_mp.yaml validate_clm.py \
  --quantize \
  --save_quantize_model \
  --quant_setup fp32_head \
  --ranges_acts running_minmax \
  --qmethod_acts asymmetric_uniform \
  --percentile 99.999 \
  --est_num_batches 4 \
  --dataset_setup wikitext_103 \
  --model_type opt \
  --block_size 512 \
  --per_device_eval_batch_size 1 \
  --attn_gate_type conditional_per_head \
  --attn_gate_init 0.25 \
  --attn_softmax softmax1 \
  --model_name_or_path output/softmax1_opt \
  --output_dir output/softmax1_opt_int8
```
