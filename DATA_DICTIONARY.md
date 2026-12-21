# Data dictionary

This document describes the input columns used by the counterfactual experiments and the saved variables used to reproduce the figures. Source attribution is in [DATA_SOURCES.md](DATA_SOURCES.md); model parameters and calibration are described in [PARAMETERS.md](PARAMETERS.md).

## Conventions

- A daily flow counts events during one day; occupancy is a stock of patients on that date. Summing daily ICU occupancy gives ICU patient-days.
- Age suffixes are inclusive: `0_44` means ages 0–44 and `65_plus` means ages 65 and above. England and Belgium model ages are `0_44`, `45_64`, `65_plus`; California uses `0_49`, `50_64`, `65_plus`.
- Belgian observed cases retain their reporting bands `0_39`, `40_59`, `60_plus`. The model maps predictions to these bands.
- Counts can be stored as integers or floating-point numbers. Simulated observation means and posterior summaries can be non-integer. Empty fields represent unavailable or inapplicable values.
- Daily contact loss is a fraction of reference contacts removed. Its sum over the intervention period is measured in contact-loss days. Block costs are already sums over their decision interval.

## Surveillance inputs

These columns occur in `data/<country>/pf_observations.csv`. The England and Belgium `real_observations.xlsx` workbooks contain the corresponding date and observed case columns.

| Variable | Description | Type | Unit |
|---|---|---|---|
| `date` | Observation date | Date | YYYY-MM-DD |
| `cases_0_44`, `cases_45_64`, `cases_65_plus` | England daily confirmed cases by age | Integer | Cases/day |
| `cases_0_39`, `cases_40_59`, `cases_60_plus` | Belgium daily confirmed cases in the original reporting bands | Integer | Cases/day |
| `cases_0_49`, `cases_50_64`, `cases_65_plus` | California daily confirmed cases by age | Float, count-valued | Cases/day |
| `hospital_additions_0_44`, `hospital_additions_45_64`, `hospital_additions_65_plus` | England age-specific hospital-additions observation channel | Integer | Patients/day |
| `mv_beds_all_ages` | England occupied mechanical-ventilation beds, all ages | Integer | Occupied beds |
| `admissions_total` | Belgium all-age daily admissions; California also retains this admissions series | Integer | Patients/day |
| `icu_occupied_total` | Belgium or California all-age ICU occupancy | Integer or float | Patients |
| `hospital_occupied_total` | California total hospital occupancy, including ICU | Float, count-valued | Patients |
| `hospital_non_icu_total` | California hospital occupancy excluding ICU; the hospital-stock filter channel | Float, count-valued | Patients |
| `admissions_reported_previous_day` | California admissions for the preceding day; the admissions filter channel | Integer | Patients/day |

Mechanical-ventilation occupancy and total ICU occupancy are distinct observation channels.

## Mortality and additional observed series

Mortality inputs are `data/england/deaths_total.csv`, `data/england/deaths_by_age.csv`, `data/belgium/deaths.csv` and `data/california/deaths.csv`. California's additional comparison channels are in `data/california/observed_validation.csv`, which also contains the surveillance columns above.

| Variable | Description | Type | Unit |
|---|---|---|---|
| `deaths_total` | All-age deaths on the date | Integer or float | Deaths/day |
| `deaths_0_44`, `deaths_45_64`, `deaths_65_plus` | Deaths on the date by model age group, England or Belgium | Integer | Deaths/day |
| `deaths_age_unknown` | Belgium deaths with unknown age | Integer | Deaths/day |
| `state_deaths`, `state_cases` | Additional California statewide daily death and case series | Float, count-valued | Deaths/day or cases/day |
| `state_reported_deaths`, `state_reported_cases` | California statewide daily series indexed by reporting date | Float, count-valued | Deaths/day or cases/day |
| `mortality_report_valid` | Validity indicator for the retained California mortality-report observation | Boolean | Dimensionless |

Mortality and the additional statewide comparison series are not particle-filter observation channels in the retained counterfactual workflow.

## Intervention calendars and contact inputs

Daily government multipliers are in `data/<country>/government_actions.csv`; California also has `government_periods.csv`. Saved comparisons retain government-action CSVs alongside their RL outputs. England and Belgium transmission inputs are in `scenario_q.csv`; Belgium's contact initialisation input is `bootstrap_contacts.csv`.

| Variable | Description | Type | Unit |
|---|---|---|---|
| `a_0_44`, `a_45_64`, `a_65_plus` | England or Belgium intervention multipliers by model age; smaller values impose greater contact reductions | Float | Dimensionless |
| `a_0_49`, `a_50_64`, `a_65_plus` | California intervention multipliers by model age | Float | Dimensionless |
| `start_date`, `end_date` | Inclusive boundaries of a California government period | Date | YYYY-MM-DD |
| `regime_start`, `regime_end` | Government-period boundaries attached to each California daily row | Date | YYYY-MM-DD |
| `restrictions`, `severity` | Descriptive labels for the government intervention period | String | Not applicable |
| `q_<age>` | Saved age-specific transmission intensity | Float | Per-contact intensity |
| `C_i_j` | Contacts made by an individual in age group `i` with age group `j`; indices 0, 1, 2 follow the model-age order | Float | Contacts/person/day |

## Saved inputs for the five figures

Paths below are relative to `reference/completed_runs/`.

| Application | Saved file | Variables used |
|---|---|---|
| England, iteration 10 | `england/iter_10/rl_daily.csv` | Complete control-and-tail trajectory; age-specific actions and cases, mechanical-ventilation occupancy and clinical outcomes |
| England, iteration 10 | `england/iter_10/government_actions.csv` | Daily government action multipliers |
| Belgium, iteration 10 | `belgium/iter_10/manuscript_daily.csv` | `reported_cases_simulated_0_39`, `reported_cases_simulated_40_59`, `reported_cases_simulated_60_plus` |
| California, iteration 25 | `california/iter_25/rl_daily.csv` | Daily RL action multipliers |
| California, iteration 25 | `california/iter_25/government_actions.csv` | Daily government action multipliers |
| California, iteration 25 | `california/iter_25/decisions_and_policy_state.csv` | Decision dates, durations and selected action multipliers |

England's iteration-10 `rl_daily.csv` spans all 152 study days. Its daily deaths sum to 53,968; daily ICU occupancy sums to 324,538 patient-days. Historical comparison values come from the surveillance inputs above.

## Saved trajectory variables

`<age>` follows the file's model or reporting age bands. These names describe column families, rather than additional aggregate observations.

| Variable or column family | Description | Type | Unit |
|---|---|---|---|
| `policy` | Policy-arm label | String | Not applicable |
| `alpha` | Relative death weight in the health objective | Float | Dimensionless |
| `cases_<age>` | Daily cases for the indicated age band in the saved trajectory | Numeric count | Cases/day |
| `reported_cases_simulated_<age>` | Belgium simulated cases in observed reporting-age bands; used for the case figure | Float, count-valued | Cases/day |
| `reported_cases_total`, `cases_reported` | All-age daily reported cases in the saved trajectory | Numeric count | Cases/day |
| `cases_mean_<age>` | California simulated case observation mean | Float | Expected cases/day |
| `hospital_additions_<age>`, `hospital_additions_total`, `admissions`, `admissions_simulated` | Daily hospital-additions or admissions outputs, according to the country observation model | Numeric count | Patients/day |
| `mv_beds_all_ages` | England simulated mechanical-ventilation occupancy | Numeric count | Occupied beds |
| `true_U_total`, `icu`, `icu_occupancy`, `icu_occupied_simulated` | Simulated all-age ICU occupancy | Numeric count | Patients |
| `icu_patient_days` in Belgium's daily CSV | The current day's contribution to cumulative ICU patient-days | Float | Patient-days |
| `true_H_total` | England simulated all-age non-ICU hospital occupancy | Numeric count | Patients |
| `new_deaths_total`, `deaths` | Daily simulated deaths, rather than cumulative deaths | Numeric count | Deaths/day |
| `D_total`, `D_<age>` | Cumulative simulated deaths through the date | Numeric count | Deaths |
| `new_deaths_<age>` | Daily simulated deaths by age | Numeric count | Deaths/day |
| `new_deaths_community_<age>`, `new_deaths_ward_<age>`, `new_deaths_icu_<age>` | Daily deaths by age and clinical exit pathway | Numeric count | Deaths/day |
| `true_new_infections_total`, `latent_new_infections`, `true_new_infections_<age>` | New latent infections on the date | Numeric count | Individuals/day |
| `true_new_hospital_<age>`, `admissions_true_<age>` | New simulated hospital admissions by age | Numeric count | Patients/day |
| `new_icu_<age>` | New simulated ICU admissions by age | Numeric count | Patients/day |
| `true_<state>_<age>`, `<age>_<state>_true` | Latent compartment stocks; states are `S`, `E1`, `E2`, `I1`, `I2`, `H`, `U`, `R` | Numeric count | Individuals |
| `infectious_<age>`, `infectious_total` | Age-specific or all-age combined infectious stock | Numeric count | Individuals |
| `true_q_<age>` | Simulated transmission intensity | Float | Per-contact intensity |
| `true_rho_<age>` | Simulated case-reporting probability | Float | Proportion |
| `social_contact_loss_original_units` | England daily intervention cost in contact-loss days; control-period rows are used for the budget total | Float | Daily contact-loss fraction |
| `daily_social_cost` | Belgium daily intervention cost used by the saved-data reader | Float | Daily contact-loss fraction |
| `social_cost` | California daily intervention cost; also the common name exposed by the saved-data reader for all countries | Float | Daily contact-loss fraction |
| `raw_contact_loss` | California contact reduction before the control-period accounting restriction | Float | Daily contact-loss fraction |
| `parameter_regime`, `clinical_model` | Label identifying the active fixed parameter set | String | Not applicable |

`S` is susceptible; `E1`, `E2` are exposed stages; `I1`, `I2` are infectious stages; `H` is the non-ICU hospital stock; `U` is ICU occupancy; `R` is the removed compartment. Saved auxiliary diagnostics are not used as observed surveillance.

## Decision tables and exported figure data

| Variable or column family | Description | Type | Unit |
|---|---|---|---|
| `decision`, `decision_index` | Decision identifier; `decision_index` is zero-based in the saved England table | Integer | Index |
| `start`, `end`, `date`, `end_date` | Decision interval boundaries, according to the table schema | Date | YYYY-MM-DD |
| `days`, `duration_days` | Number of days covered by the decision | Integer | Days |
| `action_id`, `action_index` | Identifier of the selected action-space combination | Integer | Index |
| `lambda`, `lambda_used` | Lagrangian multiplier attached to the saved policy | Float | Dimensionless |
| `social_cost` in `manuscript_decisions.csv` | Contact loss summed over a Belgian decision interval | Float | Contact-loss days |
| `cumulative_social_cost` | Contact loss accumulated through the decision | Float | Contact-loss days |
| `*_rl`, `*_historical` | Exported RL and historical values in `actions_figure_data.csv`, `cases_figure_data.csv` and `ventilation_figure_data.csv`; units follow the underlying variable | Numeric | Same as underlying variable |
| `quantity`, `government_reference`, `rl_iteration_10`, `paper_rl`, `matches_reported_precision` | Metric label, comparison values and precision check in `england_results.csv` | String, numeric or boolean | Defined by `quantity` |

In England's `validation_MC_policy.csv`, each row is an independent policy evaluation. Its `social_cost` is the cumulative evaluation cost in scaled training units, and `budget_target` is the training bound in those same units. They are not daily fractions or the realised cost of the displayed trajectory. Divide by `1.283110415863373` to obtain contact-loss days. The iteration-10 mean and standard error are 30.966401 and 0.772898 scaled units, or 24.133855 and 0.602363 contact-loss days. The realised trajectory cost is 24.713911 contact-loss days. Training and paper-reference bounds are distinguished in [README.md](README.md).

## California model inputs and particle snapshot

`data/california/model_inputs.json` and `model_parameters.json` record model-age definitions, populations, contact matrices, fixed probabilities and reporting parameters. Parameter interpretation is detailed in [PARAMETERS.md](PARAMETERS.md).

| Field or array | Description | Type | Unit |
|---|---|---|---|
| `population` | Population in each model age group | Integer vector | Individuals |
| `matrices`, `contacts` | Age-specific contact matrices by setting | Float matrices | Contacts/person/day |
| `case_population_mapping` | Model-age to reported-case-age mapping weights | Float matrix | Proportion |
| `x` in `initial_cloud_oct11.npz` | Particle compartment states, shape `(5000, 3, 8)` in the state order above | Integer array | Individuals |
| `ch` | Particle infection histories used for delayed case observations, shape `(5000, 3, 29)` | Integer array | Individuals/day |
| `logq` | Log transmission intensity by particle and age, shape `(5000, 3)` | Float array | Log intensity |
| `previous_admissions` | Prior-day admissions by particle and age, shape `(5000, 3)` | Integer array | Patients/day |
| `logw` | Log particle weights, shape `(5000,)` | Float vector | Log weight |

The snapshot also retains `observation_admissions`, `deaths` and `dh` as reference arrays. The current initialisation reads `x`, `ch`, `logq`, `previous_admissions` and `logw`.
