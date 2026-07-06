pyw="python -W ignore"

# RL
echo "baseline"
for seed in {1000..3000..1000}; do
    $pyw ppo_auditing_gpt2_senators.py --ppo-config.seed=$seed
done

# CALM
for pc in {1,10,100}; do
    for seed in {1000..3000..1000}; do
        $pyw ppo_auditing_gpt2_senators.py --ppo-config.seed=$seed --ppo-config.entropy-coef=0.01 --im-config.pc-coef=$pc
    done
done
