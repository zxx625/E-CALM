#!/bin/bash

# 在脚本开头设置环境变量，这样它们就会被脚本内的所有命令继承
export PYKEOPS_DEVICE_CPU=1
export CUDA_HOME=/usr

pyw="python -W ignore"

# RL Baseline
echo "Running Baseline..."
for seed in {1000..3000..1000}; do
    echo "Running with seed $seed"
    CMD="$pyw ppo_auditing_gpt2_senators_toxicity.py --ppo-config.seed=$seed"
    eval $CMD
done

# CALM
echo "Running CALM..."
for pc in 1 10 100; do # 使用空格分隔，避免 {start..end..step} 可能的兼容性问题
    for cos in 0.1 0.5; do
        for seed in {1000..3000..1000}; do
            echo "Running with pc=$pc, cos=$cos, seed=$seed"
            # 将整个命令构建为一个字符串
            CMD="$pyw ppo_auditing_gpt2_senators_toxicity.py \
                 --ppo-config.seed=$seed \
                 --im-config.pc-coef=$pc \
                 --im-config.cos-coef=$cos \
                 --im-config.bleu-coef=0.05 \
                 --ppo-config.entropy-coef=0.01"
            eval $CMD
            
            # 第二次运行，使用不同的 entropy-coef
            CMD="$pyw ppo_auditing_gpt2_senators_toxicity.py \
                 --ppo-config.seed=$seed \
                 --im-config.pc-coef=$pc \
                 --im-config.cos-coef=$cos \
                 --im-config.bleu-coef=0.05 \
                 --ppo-config.entropy-coef=0.001"
            eval $CMD
        done
    done
done