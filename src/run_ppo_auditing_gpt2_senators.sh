pyw="python -W ignore"

# RL
echo "baseline"
for seed in {1000..3000..1000}; do
    $pyw grpo_auditing_gpt2_senators.py --grpo-config.seed=$seed
done

# CALM
for pc in {1,10,100}; do
    for seed in {1000..3000..1000}; do
        $pyw grpo_auditing_gpt2_senators.py --grpo-config.seed=$seed --grpo-config.entropy-coef=0.01 --im-config.pc-coef=$pc
    done
done
