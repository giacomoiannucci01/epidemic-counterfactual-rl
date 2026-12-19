# Saved results

Trajectories, policies, configurations and available evaluation logs are in `reference/completed_runs/`.

- England: iterations 1 and 10, with 25,471 and 53,968 deaths within the study dates under the existing calibrated mortality probabilities. The original 37,640 figure included expected deaths after the horizon under the older mortality parameters. ICU totals are 150,432 and 324,538. These exports retain their original 96-day control calendar.
- Belgium: global iteration 10, corresponding to local iteration 6 after four preceding iterations. The supplied policy uses 0.7 for ages 65+ at decision 6. Its clinical trajectory is simulated separately over 98 control days; the original clinical export is retained unchanged.
- California: iteration 25.

Reproduce the verified series and its matching policy:

```bash
python -m epidemic_rl reproduce-saved --country belgium --iteration 10 --output outputs/saved/belgium-10
```

Evaluate that policy with the shared model and particle filter:

```bash
python -m epidemic_rl evaluate-policy --country belgium --iteration 10 --profile research --seed 2026 --output outputs/evaluated/belgium-10
```

Use the corresponding country and iteration for the other saved runs. Development files remain under `reference/development/`.

Historical training used different health denominators and, in England, 23 latent-state features. Those outputs do not validate the current 41-feature belief controller. The archived Belgian adaptive evaluation cost 62.8071 against a budget of 61.7136; a fixed-policy replay does not establish feasibility of that adaptive controller. Each manifest separates original outcomes from the analysis series.

The requested new calibration-window outputs have not been recovered. Existing parameter values are preserved; their source dates and the current application date are recorded in `provenance/recovery_audit.json`. No calibration or budget estimation is performed.
