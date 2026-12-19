# Saved results

Trajectories, policies, configurations and available evaluation logs are in `reference/completed_runs/`.

- England 10: interventions, cases, mechanical ventilation and the numerical table. Original V18 configurations and seeds are retained. The existing calibrated mortality export is copied unchanged; it gives 53,968 deaths, 324,538 ICU-days and 24.7139 control-period contact-loss days.
- Belgium 10: cases by the original surveillance age groups, from the original local iteration 6 after four preceding iterations.
- California 25: government and RL interventions. The original export does not include its main training seed or effective configuration; these remain explicitly unknown.

Regenerate all five figures without training, fitting, filtering or simulation:

```bash
python -m epidemic_rl reproduce-saved --output outputs/paper
```

Use `--country england`, `--country belgium` or `--country california` to regenerate one application's figures. PNG/PDF files use the manuscript filenames. CSV files contain the plotted values, and `reproduction.json` identifies the source files and operation.

England and Belgium use 96 control days through 15 January, followed by 56 government-intervention days through 12 March. California uses 98 control days through 17 January, followed by 42 government-intervention days through 28 February. The original configurations and provenance record the decision intervals and reward scales.

Original England training used 23 full-state features and different training normalisers; regenerating its figures does not rerun or validate the current 41-feature belief controller. The numerical report distinguishes the manuscript government references from the archived training normalisers.

The requested new calibration-window outputs have not been recovered. Existing parameter values are preserved; their source dates and the current application date are recorded in `provenance/recovery_audit.json`. No calibration or budget estimation is performed.
