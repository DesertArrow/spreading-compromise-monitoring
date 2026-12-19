# spreading-compromise-monitoring

Code, data and manuscript for *Resource allocation under partial observability against a compromise spreading through a segmented network*.

Everything reported in the manuscript is produced by the files in this
repository. Python 3.11 or later with NumPy, SciPy and Matplotlib; one core; no
GPU; no network access required. A full campaign runs in minutes.

The simulator models a segmented enterprise network carrying a compromise that
spreads by lateral movement, and a defender that must decide, under a traffic
budget and with unreliable host analyses, which segments to monitor each round.
The rule studied keeps an exact posterior per segment and sends the monitoring
effort to the segments of highest posterior mean.

## Model and policy

| file | contents |
|---|---|
| `world.py` | segmented network, sparse reachability graph, spreading compromise, evasive adversary, undefended reference run |
| `policy.py` | per-segment Bayesian filter and the allocation policy, with every ranking arm (posterior mean, Whittle index, model-free upper confidence, evidence-blind coverage, perfect knowledge) |
| `whittle.py` | single-segment model, value iteration, indexability check, index by bisection |

## Campaigns

| file | what it runs | output |
|---|---|---|
| `campaign2.py` | 40 networks, 4 spread regimes, 3 budgets, exploration weight swept | `campaign2.json` |
| `ucb_fix.py` | the model-free baseline with its own constant swept, so both sides are tuned on the training networks | `ucb_fix.json` |
| `misspec.py` | assumed spread rate at 0.25, 0.5, 1, 2 and 4 times the true rate | `misspec.json` |
| `extended.py` | scale (segments, hosts) and sensitivity (detection probability, false-alarm rate, boundary crossing) | `extended.json` |
| `confirm.py` | confirmatory study: 30 networks, seeds disjoint from all exploratory work, hypotheses H1 to H3 fixed before running, evasion and partial visibility | `confirm.json` |
| `density.py` | reachability degree 3, 6, 12 and 30 on 25 networks | `density.json` |
| `mechanisms.py` | three mechanisms that vary the headcount over time (a price on the budget, a front-loaded schedule, growth on detection), each against a constant headcount performing the same number of analyses | `mechanisms.json` |

Each campaign takes its network count and output path on the command line, for
example `python3 confirm.py 30 confirm.json`.

## Analysis and figures

| file | contents |
|---|---|
| `final_analysis.py` | the definitive held-out analysis: both arms tuned on the training half, comparisons pooled over budgets, plus misspecification and the sweeps |
| `check_numbers.py` | re-derives every confirmatory and density number quoted in the manuscript, with effect sizes |
| `timing_cal.py` | measured run time against network size, and calibration of the filter against the true compromise |
| `verify.py` | the four verification checks reported in the manuscript: filter calibration on its own model, the prediction model against the simulated spread, traffic accounting, and indexability of the priority index |
| `style.py` | the figure style: serif type matching the body text, a four-hue palette ordered by lightness on the blue-yellow axis, and a marker shape and dash pattern per series so every figure reads in greyscale and under colour blindness |
| `figures.py` | produces `f1_setting.pdf`, `f2_main.pdf`, `f3_sweeps.pdf`, `f4_confirm.pdf` |

## Manuscript

`manuscript_anonymous.tex` and `manuscript_anonymous.pdf`, the anonymised
version under review, which compiles with the four figure files beside it.
`highlights.txt` holds the five article highlights, and `rule_process.mp4` is a
29-second video of one run of the rule on a network of sixty segments.

## Outputs

`figures.py` writes the four manuscript figures beside it, and `video_rule.py`
writes the simulation video. `verify.py`, `final_analysis.py` and
`check_numbers.py` print to the terminal. Every script resolves its paths from
its own location, so the folder can be moved or cloned anywhere.

## Tuning

Each comparison gives the method and the model-free baseline the same tuning:
both have their single constant chosen on the training half of the exploratory
networks. The confirmatory, density and sweep studies use the values training
selected for their configuration, which are no exploration bonus for the method
and a constant of 0.1 for the baseline.

## Verification (`verify.py`)

1. The filter, run on data drawn from its own per-segment chain, is calibrated
   in expectation: its average posterior mean matches the average true count.
2. The rule's prediction model, run without observations, tracks the simulated
   undefended spread to within one per cent over the first hundred rounds.
3. Traffic recomputed from recorded trajectories equals the recorded totals, and
   spending stops within one round of the budget.
4. The single-segment priority index is indexable at every spread rate from 0
   to 0.12 over 401 price levels.

## Seeds

Exploratory network seeds start at 2000, the misspecification study at 3000,
the extended sweeps at 5000, the confirmatory study at 8000 and the density
sweep at 8500, with outbreak seeds derived from them by a fixed offset recorded in each campaign file. No seed is
shared between the exploratory and confirmatory studies.
