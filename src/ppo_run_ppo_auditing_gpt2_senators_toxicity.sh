pyw="python -W ignore"
steps=180

echo "PPO-A: hard-reward PPO baseline aligned with GRPO scheme A"
for seed in {1000..3000..1000}; do
    $pyw ppo_auditing_gpt2_senators_toxicity.py \
        --max-steps=$steps \
        --ppo-config.seed=$seed
done
