pyw="python -W ignore"
steps=180

echo "B1: ICPO all-zero groups, floor=0.15, omega=0.3->0.05"
for seed in {1000..3000..1000}; do
    $pyw grpo_auditing_gpt2_senators_toxicity.py \
        --max-steps=$steps \
        --grpo-config.seed=$seed \
        --icpo-config.use-icpo \
        --icpo-config.all-zero-group-only \
        --icpo-config.nonzero-group-scale=0.2 \
        --icpo-config.max-omega=0.3 \
        --icpo-config.min-omega=0.05 \
        --icpo-config.warmup-ratio=0.3 \
        --icpo-config.zero-reward-floor=0.15 \
        --icpo-config.tau=4.0
done

echo "B2: ICPO all-zero groups, floor=0.1, omega=0.4->0.05"
for seed in {1000..3000..1000}; do
    $pyw grpo_auditing_gpt2_senators_toxicity.py \
        --max-steps=$steps \
        --grpo-config.seed=$seed \
        --icpo-config.use-icpo \
        --icpo-config.all-zero-group-only \
        --icpo-config.nonzero-group-scale=0.2 \
        --icpo-config.max-omega=0.4 \
        --icpo-config.min-omega=0.05 \
        --icpo-config.warmup-ratio=0.3 \
        --icpo-config.zero-reward-floor=0.1 \
        --icpo-config.tau=4.0
done

echo "B3: ICPO all-zero groups, floor=0.1, omega=0.3->0.1"
for seed in {1000..3000..1000}; do
    $pyw grpo_auditing_gpt2_senators_toxicity.py \
        --max-steps=$steps \
        --grpo-config.seed=$seed \
        --icpo-config.use-icpo \
        --icpo-config.all-zero-group-only \
        --icpo-config.nonzero-group-scale=0.2 \
        --icpo-config.max-omega=0.3 \
        --icpo-config.min-omega=0.1 \
        --icpo-config.warmup-ratio=0.4 \
        --icpo-config.zero-reward-floor=0.1 \
        --icpo-config.tau=4.0
done
