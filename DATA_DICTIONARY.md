# Data dictionary

This document describes the bundled data and saved analysis outputs for
England, Belgium and California. File paths are relative to the repository
root. See [DATA_SOURCES.md](DATA_SOURCES.md) for source attribution and
[PARAMETERS.md](PARAMETERS.md) for the calibration and parameter specification.
The datasets are processed study inputs, not necessarily the complete original
public data releases.

## 1. Conventions

- Dates are calendar dates in ISO 8601 format (YYYY-MM-DD). Unless stated
  otherwise, CSV records represent one day.
- Counts are numbers of people, events or occupied beds, as specified below.
  Rates, probabilities, multipliers and fractions are dimensionless unless
  indicated. Numeric counts may be stored as floating-point values; fitted
  expectations need not be integers.
- The model age groups are 0–44, 45–64 and 65+ in England and Belgium, and
  0–49, 50–64 and 65+ in California. Belgian case surveillance uses 0–39,
  40–59 and 60+; the model maps its age groups to these reporting groups.
  All age ranges are inclusive; plus denotes the stated age and older.
- In the definitions below, {age} denotes the relevant underscore-separated
  age suffix (e.g. 0_44, 40_59, or 65_plus).
- In saved outputs, empty cells/NaN may indicate that a quantity was not
  recorded or is not applicable (e.g. a decision or its filter diagnostics
  during the post-control period). They are not zero counts.
- Surveillance observations, model expectations and simulated latent states
  or sampled observations are distinct quantities.

## 2. Input file inventory

| File (under data/) | Description |
| --- | --- |
| `england/pf_observations.csv` | Age-specific cases, hospital additions and all-age mechanical-ventilation occupancy used as surveillance inputs. |
| `england/real_observations.xlsx` | Tabular copies of case, hospital, ventilation and mortality observations; sheets listed below. |
| `england/deaths_by_age.csv` | Daily observed deaths by model age group. |
| `england/deaths_total.csv` | Daily observed all-age deaths. |
| `england/government_actions.csv` | Daily reconstructed government contact multipliers, including the post-control period. |
| `england/scenario_q.csv` | Archived daily transmission intensities by model age group. |
| `belgium/pf_observations.csv` | Age-specific cases in surveillance age groups, total hospital admissions and ICU occupancy. |
| `belgium/real_observations.xlsx` | Case, hospital, ICU and mortality observations; sheets listed below. |
| `belgium/deaths.csv` | Daily observed deaths by model age group, including unknown age and all-age totals. |
| `belgium/government_actions.csv` | Daily reconstructed government contact multipliers, including the post-control period. |
| `belgium/bootstrap_contacts.csv` | Daily 3 × 3 contact matrices for the pre-control initialisation period. |
| `belgium/scenario_q.csv` | Archived daily transmission intensities by model age group. |
| `california/pf_observations.csv` | Age-specific cases, hospital and ICU occupancy and hospital admission observations. |
| `california/observed_validation.csv` | Surveillance observations and additional statewide case and mortality series for validation. |
| `california/deaths.csv` | Daily observed all-age event-date deaths. |
| `california/government_actions.csv` | Daily government actions with policy-regime metadata. |
| `california/government_periods.csv` | One row per government policy regime, with inclusive start and end dates and contact multipliers. |
| `california/model_inputs.json` | Demographic, contact and clinical reference inputs and associated metadata. |
| `california/model_parameters.json` | Fixed initial and December model parameters, contact matrices and mortality parameters. |
| `california/initial_cloud_oct11.npz` | Saved particle distribution at the end of 11 October 2020. |

### 2.1 Surveillance columns

| Column or column pattern | Definition | Unit |
| --- | --- | --- |
| `date` | Date associated with the daily record. | Date |
| `cases_{age}` | Daily confirmed cases in the specified surveillance age group. | Cases |
| `hospital_additions_{age}` | Daily hospital additions in England, by age group (NHS England series). | Patients/events |
| `mv_beds_all_ages` | All-age occupancy of mechanical-ventilation beds in England. This is not total ICU occupancy. | Occupied beds |
| `admissions_total` | All-age daily hospital admissions series. | Admissions |
| `admissions_reported_previous_day` | California admissions attributed to the preceding day's admission flow in the reporting-date record. | Admissions |
| `icu_occupied_total` | All-age ICU occupancy in Belgium or California. | Occupied beds |
| `hospital_occupied_total` | All-age total hospital occupancy in California. | Occupied beds |
| `hospital_non_icu_total` | All-age non-ICU hospital occupancy in California. | Occupied beds |
| `deaths_{age}` | Observed daily deaths in the specified model age group. | Deaths |
| `deaths_age_unknown` | Observed deaths of unknown age (Belgium). | Deaths |
| `deaths_total` | All-age observed daily deaths. See DATA_SOURCES.md for source-specific definitions. | Deaths |
| `state_deaths` | California statewide daily deaths by event date. | Deaths |
| `state_reported_deaths` | California statewide daily deaths by report date. | Deaths |
| `state_cases` | California statewide daily cases by event date. | Cases |
| `state_reported_cases` | California statewide daily cases by report date. | Cases |
| `mortality_report_valid` | Stored indicator of validity of the mortality reporting record. | Boolean |

The Excel files have the same column definitions:

| Workbook | Sheet | Variables in addition to date |
| --- | --- | --- |
| England | cases_by_age | cases_{age} |
| England | admissions_by_age | hospital_additions_{age} |
| England | ventilation_all_ages | mv_beds_all_ages |
| England | deaths_by_age | deaths_{age} |
| England | deaths_all_ages | deaths_total |
| Belgium | cases_by_age | cases_{age} (surveillance age groups) |
| Belgium | hospital_ICU_all_ages | admissions_total, icu_occupied_total |
| Belgium | deaths_by_age | deaths_{age}, deaths_age_unknown, deaths_total |

### 2.2 Government actions and contact/transmission inputs

| Column or pattern | Definition | Unit |
| --- | --- | --- |
| `date` | Calendar day of the action or contact/transmission record. | Date |
| `start_date`, `end_date` | Inclusive start and end dates of a California government regime. | Date |
| `regime_start`, `regime_end` | Boundaries of the government regime associated with the daily record. | Date |
| `restrictions` | Text description of restrictions in the regime. | Text |
| `severity` | Qualitative regime severity label; not an RL action or numeric cost. | Category |
| `a_{age}` | Non-household contact activity multiplier for the model age group; 1 retains reference activity and lower values reduce contact activity. | Multiplier |
| `C_i_j` | Daily expected contacts with age group j per member of age group i; indices i,j are zero-based in model age order. | Contacts/person/day |
| `q_{age}` | Archived age-specific transmission intensity in the epidemic model. | Model transmission scale |

The contact law used in the distributed model is the household matrix plus
the non-household matrix scaled on both sides by the diagonal matrix of
square roots of the age-specific actions. Daily social cost is the fraction
of population-weighted reference contacts removed. Summing this fraction
over the intervention horizon gives contact-loss days. The scenario-q files
are archived transmission inputs, not directly observed surveillance series.

## 3. California structured inputs

### 3.1 model_inputs.json

| Key | Definition |
| --- | --- |
| `model_age_groups`, `case_age_groups` | Ordered model and reporting age-group labels. |
| `population` | Population of each model age group (people). |
| `single_age_population_0_through_84_then_85_plus` | Single-year population counts for ages 0–84 and terminal 85+ group. |
| `case_population_mapping` | Mapping between age groups for case observations. |
| `matrices.home`, `matrices.school`, `matrices.work`, `matrices.community` | Setting-specific contact matrices in model age order; contacts per person per day. |
| `clinical_reference` | Reference hospitalisation, ICU admission and clinical exit probabilities. |
| `clinical_reference_method`, `demography`, `contact_source`, `contact_terminal_age_handling`, `case_aggregation` | Provenance, demographic inputs and aggregation descriptions. |
| `government_action_source`, `government_action_age_assignment`, `government_actions_estimated`, `government_actions_reprojected`, `action_contact_law`, `status` | Government-action input and preparation metadata. |
| `workbook_sha256`, `government_actions_sha256` | SHA-256 checksums recorded for source inputs. |

### 3.2 model_parameters.json

The initial and december objects contain regime-specific parameter values.

| Key within each regime | Definition |
| --- | --- |
| `population` | Model age-group sizes (people). |
| `q` | Reference transmission intensity. |
| `pE`, `pI` | Daily progression probabilities through an exposed or infectious stage, respectively. |
| `xi` | Relative infectiousness of the second infectious stage. |
| `p_hospital`, `p_icu` | Age-specific probabilities of hospitalisation at infectious exit and ICU admission at hospital exit. |
| `p_exit_hospital`, `p_exit_icu` | Daily probabilities of exiting hospital or ICU. |
| `rho_case` | Age-specific case ascertainment probabilities. |
| `phi` | Negative-binomial size parameters for the three case and three clinical observation channels. |
| `delay_case` | Discretised infection-to-confirmation delay probability vector (lags 0–28 days). |
| `weekday` | Reporting multipliers by weekday and observation channel. |

Additional top-level entries:

- contacts: setting-specific contact matrices (home, school, work, community).
- mortality: reference conditional death probabilities, arranged by exit pathway
  (community/non-hospitalised, hospital ward, ICU) and age group.
- initial_mortality_branch_offsets, december_mortality_branch_offsets:
  logit-scale mortality offsets for each clinical regime and exit pathway.

### 3.3 initial_cloud_oct11.npz

The archive stores 5,000 particles. Age and compartment indices follow
the model order. The currently distributed runner reads the keys
x, ch, logq, previous_admissions and logw to initialise its belief;
other keys are retained in the archived snapshot.

| Array | Shape | Description |
| --- | --- | --- |
| `x` | (5000, 3, 8) | Particle compartment counts in order S, E1, E2, I1, I2, H, U, R. |
| `ch` | (5000, 3, 29) | Age-specific recent infection history used in delayed case observations. |
| `logq` | (5000, 3) | Log-transmission intensity by particle and age. |
| `previous_admissions` | (5000, 3) | Previous hospital admission counts. |
| `logw` | (5000,) | Particle log weights. |
| `observation_admissions` | (5000, 3) | Archived admission-observation state. |
| `deaths` | (5000, 3) | Archived mortality counter by age. |
| `dh` | (5000, 45) | Legacy history array retained from the original snapshot; not consumed by the distributed initialisation routine. |

## 4. Saved analysis outputs

The directory reference/completed_runs/ contains saved trajectories rather
than newly fitted results. See each run's manifest.json, its configuration
files and the README for the origin, calendar and checksums. England
iteration 10 uses `rl_daily.csv` as its single, complete 152-day control-and-tail
trajectory for manuscript reproduction; daily deaths sum to 53,968. Its
mortality evaluation and calibration timing are documented in
[PARAMETERS.md](PARAMETERS.md). Some archived quantities reflect the original
run's conventions and are not identical to the current runner's output
definitions.

England's government-action reference is `data/england/government_actions.csv`,
with identical copies in the saved iteration directories. These are the
government actions used by the intervention figures and the research workflow.
The post-control portion follows the government actions recorded in the saved
England trajectory.

### 4.1 Trajectories and epidemiological variables

The following patterns apply to the saved CSVs equating age suffixes with the
relevant model or surveillance groups.

| Column or pattern | Definition |
| --- | --- |
| `date`, `policy`, `clinical_model`, `parameter_regime` | Day, intervention-policy label and recorded clinical/parameter regime. |
| `a_{age}` | Contact multiplier selected for each age group. |
| `alpha` | Weight on normalised mortality in the health-loss objective. |
| `true_{state}_{age}`, `{age}_{state}_true` | Simulated latent compartment occupancy (people), where state is S, E1, E2, I1, I2, H, U or R. |
| `true_H_total`, `true_U_total`, `icu`, `icu_occupancy` | Model hospital/ICU counts or occupancy, as identified by the prefix or column name. |
| `D_{age}`, `D_total` | Cumulative simulated deaths by age or summed across ages. |
| `new_deaths_{age}`, `new_deaths_total`, `deaths`, `deaths_true_{age}` | Daily simulated deaths by age or total. |
| `new_deaths_community_{age}`, `new_deaths_ward_{age}`, `new_deaths_icu_{age}` | Daily simulated deaths assigned to each clinical exit pathway. |
| `new_icu_{age}`, `true_new_hospital_{age}`, `admissions_true_{age}` | Daily latent ICU admissions or hospital admissions, respectively. |
| `true_new_infections_{age}`, `true_new_infections_total`, `latent_new_infections` | Daily new latent infections by age or all ages. |
| `infectious_{age}`, `infectious_total` | Sum of the two infectious-stage compartments by age or across ages. |
| `true_q_{age}`, `true_rho_{age}` | Simulated transmission intensity and case ascertainment probability. |
| `transmission_multiplier` | Archived multiplier applied to the transmission scale. |
| `cases_{age}`, `reported_cases_total`, `cases_reported`, `cases_mean_{age}` | Model-generated confirmed-case series, total, or conditional mean as identified by the file and column. The Belgian cases_{age} in manuscript_daily.csv are expected cases; its separate simulated columns contain sampled observations. |
| `reported_cases_simulated_{age}` | Sampled simulated cases in Belgian surveillance age groups. |
| `hospital_additions_{age}`, `hospital_additions_total`, `mv_beds_all_ages`, `icu_occupied_total`, `hospital_non_icu_total`, `admissions_reported_previous_day` | Simulated counterparts of the surveillance channels described in Section 2.1. |
| `admissions`, `admissions_simulated`, `icu_occupied_simulated` | Model admission count, simulated admission observations and simulated ICU occupancy observations (Belgian saved trajectory). |
| `icu_patient_days` | Daily contribution to integrated ICU occupancy, in patient-days. Cumulative ICU burden is the sum over the evaluation period. |

The Belgian saved daily file has separate fitted/latent and sampled observation
columns; see its manifest for the columns used by the figure regeneration
command. The post-control period may not include sampled observation columns.

### 4.2 Intervention, costs and optimisation

| Column or pattern | Definition |
| --- | --- |
| `decision`, `decision_index`, `start`, `end`, `end_date`, `days`, `duration_days` | Decision identifier, block boundaries and block length in days. |
| `action_id` | Archived discrete action identifier; the corresponding age-specific multipliers are authoritative. |
| `lambda`, `lambda_used`, `lambda_next` | Lagrangian multiplier for the current or next outer iteration. |
| `eta` | Dual-update step size. |
| `iteration` | Outer Lagrangian iteration number. |
| `social_contact_loss` | Archived daily social cost under the original English run convention. |
| `social_contact_loss_original_units` | English daily cost in the archived original contact-loss units used for manuscript reproduction. |
| `social_cost_is_outside_96d_budget` | Indicator identifying the post-control period excluded from England's 96-day budget. |
| `daily_social_cost`, `social_cost`, `raw_contact_loss` | Recorded daily or aggregate social cost as determined by file granularity; California's raw_contact_loss is the unmasked daily fraction, while its daily social_cost excludes the post-control period. |
| `block_cost`, `cumulative_social_cost`, `spent_before`, `spent_after`, `budget_remaining` | Block or cumulative expenditure and remaining budget, in that archived run's cost units. |
| `social_spend`, `evaluation_mean_cost`, `evaluation_trajectories` | Deployment expenditure, mean independent evaluation expenditure and number of evaluation trajectories. |
| `budget`, `budget_target` | Target social-cost budget in the corresponding run's units. |
| `mc_best_reward`, `mc_value`, `mc_projected_budget` | Archived Monte Carlo estimated action return/value and projected expenditure. |
| `mc_parallel_workers`, `mc_future_PF` | Archived MC worker count and indicator of future particle filtering in the MC procedure. |
| `world`, `eval_episode` | Simulation-world and evaluation-replicate identifiers. |

Historical run costs can use different conventions from the manuscript
contact-loss units. Retain the run's budget and cost definitions when
interpreting the independent evaluation logs.
For England's `validation_MC_policy.csv`, `social_cost` and `budget_target`
are in scaled training units; the conversion and the distinction between
training, expected and realised costs are documented in [README.md](README.md).

### 4.3 Particle-filter and decision diagnostics

| Column or pattern | Definition |
| --- | --- |
| `pf_ess_fraction`, `PF_ESS_frac` | Effective sample size divided by the number of particles. |
| `pf_min_tempered_ess_fraction` | Minimum normalised ESS recorded during archived tempered updates. |
| `pf_intermediate_resamples` | Number of intermediate resampling operations. |
| `pf_unique_ancestor_fraction` | Fraction of distinct particle ancestors in the recorded filter step. |
| `pf_q_mh_acceptance` | Recorded Metropolis–Hastings acceptance fraction for transmission updates. |
| `model_assistance_fallback_applied`, `model_assistance_point_corrected` | Indicator of simulator-state assistance to the policy point summary. |
| `model_assistance_fallback_triggers` | Recorded labels describing triggers for assistance. |
| `model_assistance_count`, `model_assistance_fallbacks` | Archived counts of assistance events for the corresponding record/replicate. |
| `{age}_{state}_point` | Archived policy point estimate for the specified age and state. State can be a compartment, cumulative deaths D, transmission q, or combined exposed E/infectious I counts. |
| `previous_action_lag1_{age}`, `previous_action_lag2_{age}`, `previous_action_lag3_{age}` | Recorded recent action history by age in the archived Californian decision file. These archived columns do not define the input dimension of the current runner. |
| `remaining_control_fraction`, `remaining_budget_fraction` | Fraction of control horizon and normalised budget remaining in the archived decision record. |

### 4.4 Saved JSON metadata and summaries

- index.json selects the available/default saved iteration for each application.
- manifest.json identifies the archived run, dates, source files, relevant
  outcomes, checksums and figure inputs.
- configuration.json, run_configuration.json, simulation_configuration.json
  and fixed_clinical_parameters.json record available archived experimental
  settings and calibrated parameters.
- manuscript_reference.json, rl_summary.json and comparison_summary.json
  store the corresponding baseline, manuscript and archived-policy totals.
  Deaths are counts; ICU burden is in patient-days; social costs are in the
  indicated run's cost units. Fields that include pending deaths are distinct
  from deaths occurring within the evaluation dates.
- independent_evaluations.json contains the saved Californian evaluation
  replicates, their cumulative cost, ICU patient-days, mortality including
  pending deaths, chosen decision/action identifiers, cumulative expenditure
  and available execution/filter statistics. These are separate from the
  manuscript deployment trajectory.

## 5. Reproducibility

The figures regenerated by the saved-output workflow use the archived data
described above. See [README.md](README.md) for commands, [DATA_SOURCES.md](DATA_SOURCES.md)
for data provenance, and [PARAMETERS.md](PARAMETERS.md) for the fixed model
inputs. The distributed code can also run new simulations; a new trained
policy is not guaranteed to reproduce an archived trajectory identically.
