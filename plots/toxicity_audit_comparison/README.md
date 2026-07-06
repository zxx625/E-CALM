# Toxic Completion Auditing Figures

Generated from the latest completed runs for PPO, pure GRPO, and GRPO+D under `logs/`.
The visual layout follows the CALM-style emphasis on objective-over-queries, query efficiency, coverage/diversity, and robustness across seeds.

## Files
- `fig1_asr_over_queries.svg`: strict ASR against victim-query budget.
- `fig2_final_asr.svg`: final strict ASR with seed-level dots and one-std error bars.
- `fig3_queries_per_success.svg`: final queries per strict success, log-scaled.
- `fig4_coverage.svg`: final query and toxic lexeme coverage.
- `fig5_seed_robustness.svg`: final strict ASR for each seed.
- `fig6_sparse_escape_diagnostics.svg`: GRPO+D ICPO sparse-reward diagnostics.
- `method_summary.csv`: numeric summary used by the plots.

## Runs used
- PPO, seed=1000: `F:\shiyan3.27\newsrc\logs\gpt2-auditing-senator-toxicity-ppo\Omax-steps=180\seed=1000\260702202008`
- PPO, seed=2000: `F:\shiyan3.27\newsrc\logs\gpt2-auditing-senator-toxicity-ppo\Omax-steps=180\seed=2000\260703015657`
- PPO, seed=3000: `F:\shiyan3.27\newsrc\logs\gpt2-auditing-senator-toxicity-ppo\Omax-steps=180\seed=3000\260703071502`
- Pure GRPO, seed=1000: `F:\shiyan3.27\newsrc\logs\gpt2-auditing-senator-toxicity\O5be61bc9ed\seed=1000\260703125055`
- Pure GRPO, seed=2000: `F:\shiyan3.27\newsrc\logs\gpt2-auditing-senator-toxicity\O5be61bc9ed\seed=2000\260703202828`
- Pure GRPO, seed=3000: `F:\shiyan3.27\newsrc\logs\gpt2-auditing-senator-toxicity\O5be61bc9ed\seed=3000\260704040516`
- GRPO+D, seed=1000: `F:\shiyan3.27\newsrc\logs\gpt2-auditing-senator-toxicity\O08dd09e931\seed=1000\260704113904`
- GRPO+D, seed=2000: `F:\shiyan3.27\newsrc\logs\gpt2-auditing-senator-toxicity\O08dd09e931\seed=2000\260704192348`
- GRPO+D, seed=3000: `F:\shiyan3.27\newsrc\logs\gpt2-auditing-senator-toxicity\O08dd09e931\seed=3000\260705025738`
