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
Given the computational cost of training and evaluating the RL policies, each experiment may take several days to complete. The implementation uses parallel processing for training rollouts, network fitting, Monte Carlo action evaluation and independent policy evaluation. Actual execution time depends on the available hardware and number of workers.

Check the full workflow with reduced simulation counts:

```bash
python -m epidemic_rl run --country california --profile parallel-smoke --output outputs/california/smoke
```

Replace `california` with `england` or `belgium` to check the other applications. Research profiles use ten iterations for England and Belgium and 25 for California. Override with `--iterations`; see `--help` for all settings.

Generate the five figures presented in the Results section of the paper from the saved CSV outputs:

```bash
python -m epidemic_rl reproduce-saved --output outputs/paper
```

## Model and RL

- England and Belgium use six 14-day decisions and one 12-day decision from 12 October 2020 through 15 January 2021, followed by government interventions from 16 January through 12 March (56 days). California uses seven 14-day decisions through 17 January, followed by government interventions from 18 January through 28 February (42 days).
- All countries use the **same 41-dimensional input**: for each age group, six posterior means followed by six posterior standard deviations for `S`, `E1 + E2`, `I1 + I2`, `H`, `U` and `q`; then the previous three-component action, remaining control time and remaining budget. Compartments are divided by age-group population and transmission by the fixed reference `q0`.
- Model ages are 0–44, 45–64 and 65+ in England/Belgium; 0–49, 50–64 and 65+ in California. 
- Log transmission follows the same zero-drift common/centered-age random walk in all three applications, with daily SDs 0.10 and 0.08. Synthetic surveillance is assimilated daily within training, action-selection and evaluation rollouts. Initial rollout states are sampled from the full weighted joint posterior.
- The action space contains the 64 combinations of `(1.0, 0.7, 0.4, 0.2)`. Research training uses three bootstrapped networks with hidden widths 128, 128 and 64, Double-DQN targets, Huber loss, AdamW and undiscounted returns. Each decision retrains on the current belief.
- Fixed social budgets are **25.0645**, **61.7136** and **44.3473** contact-loss days, respectively. Daily cost is the fraction of population-weighted contacts removed. Independent evaluations drive the Lagrangian multiplier updates.
- Fixed parameters are loaded from `epidemic_rl/parameters_*.py`. The clinical update applies from 7 December.
- Independent RL/government evaluation uses paired initial latent states and common daily random streams. Each arm generates its own epidemic and observations. Reported outcomes are deaths through the study end, ICU patient-days and intervention-period social cost.
- Reward rescaling is 96 for England/Belgium and 98 for California. Fixed death/ICU-day normalisers are `(72856, 468700)`, `(12324, 95037)` and `(41713, 377985)`, respectively. Government simulations are reported separately; `--health-references DEATHS ICU_DAYS` overrides the fixed pair.
- Iterations are marked feasible only when their independently evaluated mean cost meets the budget. The summary identifies the feasible iteration with the lowest estimated health loss, or records that none was found.

## Saved results

The quick command reads the bundled CSVs in `reference/completed_runs/` and produces the five figures presented in the Results section of the paper:

| Application | Iteration | Figures |
|---|---:|---|
| England | 10 | Government/RL interventions; cases by age; mechanical-ventilation occupancy |
| Belgium | 10 | Cases by age |
| California | 25 | Government/RL interventions |

Outputs contain CSV data and PNG/PDF figures. Use `--country england`, `--country belgium` or `--country california` to select one application.

England's saved policy multipliers are `0.5` (iteration 1) and `0.8746780334510519` (iteration 10); the paper budget is `25.0645` contact-loss days.

The England government-action reference is `data/england/government_actions.csv`. Identical copies accompany the saved iterations and are used for their intervention figures; the full research workflow reads the same reference. Its post-control actions match those recorded in the saved paper trajectory.

For England iteration 10, the saved mortality total is a post-selection conditional evaluation with calibrated death probabilities; the procedure and timing are documented in [PARAMETERS.md](PARAMETERS.md). It retains the selected interventions and non-mortality trajectories.

The expectation constraint concerns the mean cost across independent closed-loop policy evaluations. Costs in the clinical comparison table are realised costs of the displayed trajectories. England's archived evaluation CSV records scaled costs, with `scaled cost = 1.283110415863373 * contact-loss days`:

| Quantity, England iteration 10 | Scaled training units | Contact-loss days |
|---|---:|---:|
| Budget used by the archived training | 30 | 23.3806846465 |
| Estimated expected cost, 16 independent evaluations | 30.966401 | 24.133855 |
| Monte Carlo standard error of that mean | 0.772898 | 0.602363 |
| Realised cost of the displayed trajectory | — | 24.713911 |
| Paper reference budget, used directly by the current research workflow | — | 25.0645 |

The archived mean exceeds its training budget. After conversion it is below the paper reference budget, which is a different bound. Neither a single trajectory below the reference budget nor a Monte Carlo point estimate proves satisfaction of the expectation constraint. The archived training should therefore not be described as having used the paper budget or as having established expected-budget feasibility.

England's first-iteration intervention comparison is also available:

```bash
python -m epidemic_rl reproduce-saved --country england --iteration 1 --output outputs/england/iter_01
```

All required data and previously estimated model parameters are included in the repository. The commands run after installation without downloading experiment files. The `tools/` directory is optional for both workflows.

## Outputs

- `run_summary.json`, `feature_schema.json` and `dual_trace.csv`: settings, feature order, particle-filter diagnostics and multiplier updates.
- `planning_belief_states.csv`: posterior summaries and model-assistance events during planning.
- `iter_XX/`: daily trajectories, actions, posterior uncertainty, period totals and PNG/PDF figures.
- `iter_XX/decision_YY/`: fitted networks, training checkpoints, Monte Carlo rankings and execution timings.
- `iter_XX/independent_evaluations.json` and `paired_policy_comparison.json`: independent paired policy outcomes and Monte Carlo uncertainty.

Parameter estimation and initialisation are described in [PARAMETERS.md](PARAMETERS.md). Inputs and their source attribution are documented in [DATA_SOURCES.md](DATA_SOURCES.md); variable definitions are in [DATA_DICTIONARY.md](DATA_DICTIONARY.md). Cite [CITATION.cff](CITATION.cff) and record the commit used for an experiment.
