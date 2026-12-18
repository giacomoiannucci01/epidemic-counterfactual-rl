# Saved results

Trajectories, policies, configurations and available evaluation logs are in `reference/completed_runs/`.

- England: iterations 1 and 10.
- Belgium: global iteration 10, corresponding to local iteration 6 after four preceding iterations. The supplied policy uses 0.7 for ages 65+ at decision 6.
- California: iteration 25.

Reproduce the saved series and supplied policy:

```bash
python -m epidemic_rl reproduce-saved --country belgium --iteration 10 --output outputs/saved/belgium-10
```

Evaluate that policy with the shared model and particle filter:

```bash
python -m epidemic_rl evaluate-policy --country belgium --iteration 10 --profile research --seed 2026 --output outputs/evaluated/belgium-10
```

Use the corresponding country and iteration for the other saved runs. Development files remain under `reference/development/`.
