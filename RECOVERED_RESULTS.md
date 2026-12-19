# Saved results

Trajectories, policies, configurations and available evaluation logs are in `reference/completed_runs/`.

- England 10: interventions, cases, mechanical ventilation and the numerical table. Original V18 configurations and seeds are retained. The existing calibrated mortality export is copied unchanged; it gives 53,968 deaths, 324,538 ICU-days and 24.7139 control-period contact-loss days.
- Belgium 10: cases by age and the manuscript intervention sequence.
- California 25: government and RL interventions.

Generate all five figures:

```bash
python -m epidemic_rl reproduce-saved --output outputs/paper
```

Use `--country england`, `--country belgium` or `--country california` to regenerate one application's figures. PNG/PDF files use the manuscript filenames. CSV files contain the plotted values, and `reproduction.json` identifies the source files and operation.

England and Belgium use 96 control days through 15 January, followed by 56 government-intervention days through 12 March. California uses 98 control days through 17 January, followed by 42 government-intervention days through 28 February. The original configurations and provenance record the decision intervals and reward scales.

For the Belgian simulation replay, install `requirements-belgium-replay.txt` in a separate environment, then run:

```bash
python -m epidemic_rl.belgium_replay --output outputs/belgium-replay
```
