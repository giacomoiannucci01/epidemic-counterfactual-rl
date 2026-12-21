# Epidemic model parameters

The counterfactual experiments use fixed, previously calibrated epidemiological and observation parameters. Running the reinforcement-learning code does not perform parameter estimation. The numerical values are supplied in `epidemic_rl/parameters_england.py`, `epidemic_rl/parameters_belgium.py` and `epidemic_rl/parameters_california.py`. The California profile is also recorded in `data/california/model_parameters.json`.

## Parameter specification

Clinical progression rates and age-specific severity probabilities are informed by published epidemiological estimates. Selected transmission, clinical and reporting parameters are calibrated against historical surveillance under reconstructed government interventions, using deterministic-trajectory approximate likelihoods for the main epidemic calibration and channel-specific observation refinements where applicable. Compartmental transition probabilities, delay distributions, reporting factors and observation dispersion parameters are supplied as fixed inputs. The stochastic transmission process in the current runner uses daily common and centred age-specific log-transmission innovations with standard deviations 0.10 and 0.08, respectively.

## Calibration and initialisation

The initial epidemic and observation parameter specification uses surveillance observations from 10 September to 11 October 2020 in England, Belgium and California. Subsequent recalibration uses observations available through 6 December 2020, with updated parameters applied from 7 December onwards. The initial belief for intervention planning corresponds to the end of 11 October 2020.

Clinical and observation parameters are specific to each application. Belgian mortality probabilities are informed by the English clinical reference; for California, clinical reference risks are aggregated to the local age groups and adjusted using California-specific multipliers.

## Use in counterfactual experiments

The particle filter updates latent states using incoming surveillance. Fixed fitted parameters are not re-estimated during policy optimisation. The California initial particle distribution is supplied as a saved snapshot.

The `reference/completed_runs/` directory contains previously generated results. Regenerating figures from these outputs does not retrain the agent or establish that a new training run will reproduce identical numerical outcomes. See `DATA_SOURCES.md` for the surveillance and contact data sources.
