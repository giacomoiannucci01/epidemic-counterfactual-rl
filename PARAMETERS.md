# Epidemic model parameters

The counterfactual experiments use fixed, previously calibrated epidemiological and observation parameters. Running the reinforcement-learning code does not perform parameter estimation. The numerical values are supplied in `epidemic_rl/parameters_england.py`, `epidemic_rl/parameters_belgium.py` and `epidemic_rl/parameters_california.py`. The California profile is also recorded in `data/california/model_parameters.json`.

## Parameter specification

Clinical progression rates and age-specific severity probabilities are informed by published epidemiological estimates. Selected transmission, clinical and reporting parameters are calibrated against historical surveillance under reconstructed government interventions, using deterministic-trajectory approximate likelihoods for the main epidemic calibration and channel-specific observation refinements where applicable. Compartmental transition probabilities, delay distributions, reporting factors and observation dispersion parameters are supplied as fixed inputs. The stochastic transmission process in the current runner uses daily common and centred age-specific log-transmission innovations with standard deviations 0.10 and 0.08, respectively.

## Calibration and initialisation

The initial epidemic and observation parameter specification uses surveillance observations from 10 September to 11 October 2020 in England, Belgium and California. Subsequent recalibration uses observations available through 6 December 2020, with updated parameters applied from 7 December onwards. The initial belief for intervention planning corresponds to the end of 11 October 2020. The additional mortality evaluation used for the saved England iteration-10 results is described separately below.

Clinical and observation parameters are specific to each application. Belgian mortality probabilities are informed by the English clinical reference; for California, clinical reference risks are aggregated to the local age groups and adjusted using California-specific multipliers.

## England: mortality evaluation of the saved policy

The 53,968 deaths in `reference/completed_runs/england/iter_10/rl_daily.csv` are a conditional mortality re-evaluation of the already selected policy. The original death labels totalled 72,161 over the same 152 study days. Policy optimisation preceded this additional mortality calibration, and the policy was not reoptimised afterwards. Intervention sequences, epidemic compartments, hospital admissions, ICU occupancy and cases were held fixed.

A single multiplier was fitted using government-labelled mortality counts and historically observed all-age deaths from 12 October 2020 through 31 January 2021. The observed total was 58,812 and the model death-label total used by that fit was 78,475, giving

```text
m = 58812 / 78475 = 0.7494361261548264
p_calibrated(age, pathway) = m * p_reference(age, pathway)
```

The actions underlying those fitting counts do not match `data/england/government_actions.csv`, the sole government intervention reference distributed with the paper. The fitting counts must therefore not be attributed to that reference.

The RL arm was not used to fit this multiplier. The fitted probabilities, also stored in `epidemic_rl/parameters_england.py::MORTALITY`, are:

| Age | Death on I2-to-R exit | Death on H-to-R exit | Death on U-to-R exit |
|---|---:|---:|---:|
| 0–44 | 0.00008076362825341453 | 0.1629798923551669 | 0.15446923396891976 |
| 45–64 | 0.0006935029676143896 | 0.23465428453374892 | 0.30320855206895087 |
| 65+ | 0.0023176719748709035 | 0.3433113281100467 | 0.44205989800753265 |

All entries are conditional death probabilities. For each day, age group and clinical exit route, the existing death labels were independently retained with probability `m`: `D_new | D_old ~ Binomial(D_old, m)`. Conditional on the original clinical exit counts, this has the same marginal death distribution as using `p_calibrated` in the binomial mortality model. It changes mortality labels while preserving the saved epidemic and intervention trajectories; it is not a new policy optimisation or a deterministic rescaling of the reported death total.

The first 112 days use NumPy PCG64 with seed `2026111701`; `SeedSequence.spawn(2)` assigns child 0 to government and child 1 to RL. Those saved draws were preserved, and 1 February–12 March was evaluated with the same multiplier using seed `2026111702` and the same child assignment. February and March observations were not used for fitting. The RL death counts are 46,217 through 31 January and 7,751 thereafter, totalling 53,968. These are unshifted integer mortality draws, excluding pre-study deaths and deaths pending after 12 March.

The current research command reads the fitted probabilities as fixed inputs from the start of a new experiment. Consequently, a new training run is a different experiment from the archived policy followed by this conditional mortality re-evaluation. The saved result establishes the reported mortality under the revised evaluation model, rather than optimality of that policy for the revised mortality objective.

## Use in counterfactual experiments

The particle filter updates latent states using incoming surveillance. Fixed fitted parameters are not re-estimated during policy optimisation. The California initial particle distribution is supplied as a saved snapshot.

The `reference/completed_runs/` directory contains previously generated results. Regenerating figures from these outputs does not retrain the agent or establish that a new training run will reproduce identical numerical outcomes. See `DATA_SOURCES.md` for the surveillance and contact data sources.
