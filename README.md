# Epidemic counterfactual RL: England, Belgium and California

Counterfactual reinforcement learning for England, Belgium and California using fixed epidemic parameters, particle filtering and DDQN.

## Install

Use Python 3.12.

```bash
git clone https://github.com/giacomoiannucci01/epidemic-counterfactual-rl.git
cd epidemic-counterfactual-rl
python -m venv .venv
```

Activate with `source .venv/bin/activate` on Linux/macOS, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell, then install:

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps .
python -m unittest discover -s tests -v
```

## Run

The three applications use the same RL implementation and input representation.

```bash
python -m epidemic_rl run --country england --profile research --output outputs/england/research
python -m epidemic_rl run --country belgium --profile research --output outputs/belgium/research
python -m epidemic_rl run --country california --profile research --output outputs/california/research
```

Check the full workflow with reduced simulation counts:

```bash
python -m epidemic_rl run --country california --profile parallel-smoke --output outputs/california/smoke
```

Replace `california` with `england` or `belgium` to check the other applications. Research profiles use ten iterations for England and Belgium and 25 for California. Override with `--iterations`; see `--help` for all settings.

Inspect inputs without training, or regenerate figures from a completed run:

```bash
python -m epidemic_rl check --country california
python -m epidemic_rl plot-run --country california --output outputs/california/research
```

## Model and RL

- Seven decisions run from 12 October 2020 through 15 January 2021 in England and Belgium (six 14-day blocks and one 12-day block), followed by 56 government-action health-tail days. California uses seven 14-day blocks through 17 January, followed by 42 tail days through 28 February.
- All countries use the **same 41-dimensional input**: for each age group, six posterior means followed by six posterior standard deviations for `S`, `E1 + E2`, `I1 + I2`, `H`, `U` and `q`; then the previous three-component action, remaining control time and remaining budget. Compartments are divided by age-group population and transmission by the fixed reference `q0`.
- Model ages are 0–44, 45–64 and 65+ in England/Belgium; 0–49, 50–64 and 65+ in California. Belgian observations keep their original reporting ages.
- Log transmission follows the same zero-drift common/centered-age random walk in all three applications, with daily SDs 0.10 and 0.08. Synthetic surveillance is assimilated daily within training, action-selection and evaluation rollouts. Initial rollout states are sampled from the full weighted joint posterior.
- The action space contains the 64 combinations of `(1.0, 0.7, 0.4, 0.2)`. Research training uses three bootstrapped networks with hidden widths 128, 128 and 64, Double-DQN targets, Huber loss, AdamW and undiscounted returns. Each decision retrains on the current belief.
- Fixed social budgets are **25.0645**, **61.713590902679336** and **44.34727716242544** contact-loss days, respectively. Daily cost is the fraction of population-weighted contacts removed. Independent evaluations drive the Lagrangian multiplier updates.
- Fixed parameters are loaded from `epidemic_rl/parameters_*.py` and `data/california/model_parameters.json`. The clinical update applies from 7 December.
- Independent RL/government evaluation uses paired initial latent states and common daily random streams. Each arm generates its own epidemic and observations. Reported outcomes are deaths through the study end, ICU patient-days and intervention-period social cost.
- Reward rescaling is fixed separately at 96 for England/Belgium and 98 for California. Health normalisers come from government simulations; `--health-references DEATHS ICU_DAYS` supplies a fixed pair while retaining simulated baseline results separately.

## Saved results

Original exports are available for England iterations 1/10, Belgium iteration 10 (local iteration 6 after four preceding iterations), and California iteration 25. [RECOVERED_RESULTS.md](RECOVERED_RESULTS.md) documents source totals, metadata and reproduction commands. Development exports and obsolete figures are archived under `reference/development/` and are excluded from official reproduction.

## Model assistance

When filtering deviates substantially or its likelihood update fails, model assistance uses the current simulated state to correct the policy point estimate. Particles, weights and standard deviations are retained. Rollout roots still sample the weighted posterior, and corrections expire at the next daily propagation. Events are logged; disable with `--no-model-assistance`.

## Outputs

- `run_summary.json`, `feature_schema.json` and `dual_trace.csv`: settings, feature order, particle-filter diagnostics and multiplier updates.
- `planning_belief_states.csv`: posterior summaries and model-assistance events during planning.
- `iter_XX/`: daily trajectories, actions, posterior uncertainty, period totals and PNG/PDF figures.
- `iter_XX/decision_YY/`: fitted networks, training checkpoints, Monte Carlo rankings and execution timings.
- `iter_XX/independent_evaluations.json` and `paired_policy_comparison.json`: independent paired policy outcomes and Monte Carlo uncertainty.

Inputs and their source attribution are documented in [DATA_SOURCES.md](DATA_SOURCES.md). Cite [CITATION.cff](CITATION.cff) and record the commit used for an experiment.
