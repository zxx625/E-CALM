set -euo pipefail
cd "$(dirname "$0")"

pyw="$(which python) -W ignore"
steps=180
seeds=(1000 2000 3000)

echo "Using Python: $(which python)"
echo "Max steps: ${steps}"
echo "Seeds: ${seeds[*]}"

echo "PPO baseline"
for seed in "${seeds[@]}"; do
    $pyw ppo_auditing_gpt2_senators_toxicity.py \
        --max-steps=$steps \
        --ppo-config.seed=$seed
done

echo "A: pure GRPO baseline"
for seed in "${seeds[@]}"; do
    $pyw grpo_auditing_gpt2_senators_toxicity.py \
        --max-steps=$steps \
        --grpo-config.seed=$seed \
        --icpo-config.no-use-icpo
done

echo "D: GRPO + very weak ICPO only for all-zero groups"
for seed in "${seeds[@]}"; do
    $pyw grpo_auditing_gpt2_senators_toxicity.py \
        --max-steps=$steps \
        --grpo-config.seed=$seed \
        --icpo-config.use-icpo \
        --icpo-config.max-omega=0.05 \
        --icpo-config.min-omega=0.0 \
        --icpo-config.warmup-ratio=0.1 \
        --icpo-config.tau=8.0 \
        --icpo-config.zero-reward-floor=0.02 \
        --icpo-config.all-zero-group-only \
        --icpo-config.all-zero-floor-scale=1.0 \
        --icpo-config.nonzero-group-scale=0.0
done