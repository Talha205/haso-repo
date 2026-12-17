# HASO — Human–Agent Sales Orchestration

Code accompanying:

> **Risk-Controlled Human–AI Task Allocation for AI Sales Agents Using Conformal Prediction**
> S. Iqbal, M. H. Naqvi, T. Talha, M. Sajjad, M. Qasim, M. T. Waqar
> *8th International Conference on Advancements in Computational Sciences (ICACS'27)*,
> University of Lahore, Pakistan, 2–3 February 2027.

HASO decides which customers an AI sales agent may handle on its own. A
classifier scores each customer's probability of converting or churning, and a
**Mondrian conformal router** releases a customer to the automated channel only
when a positive outcome can be ruled out at a risk level α chosen by the
manager. Under exchangeability this bounds the share of would-be buyers or
churners reaching the agent:

```
P(routed to AI | Y = 1) ≤ α
```

The bound is distribution-free, holds in finite samples, and does not depend on
the quality of the underlying classifier — a better model simply allows more
customers to be automated at the same α.

---

## Why this matters

With the same CatBoost scores on the Bank dataset, the share of eventual buyers
lost to automation ranges from **1.3% to 74.6%** depending only on the routing
rule. The default `p̂ < 0.5` cut-off sits at the bad end of that range and never
measures the error it is making. HASO turns that error into a number the firm
sets in advance.

---

## Install

```bash
git clone https://github.com/<user>/<repo>.git
cd <repo>
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Then download the two public datasets into `data/` — see [`data/README.md`](data/README.md).

Not using the command line? See [`GITHUB_DESKTOP_SETUP.md`](GITHUB_DESKTOP_SETUP.md).

The experiment scripts degrade gracefully: if XGBoost, LightGBM, CatBoost or
PyTorch are not installed, those learners are skipped rather than crashing the
run. Experiment 2 on Bank does require CatBoost.

---

## Run

```bash
# Experiment 1 (RQ1) — Tables II and III
python experiments/exp1_predictive.py --dataset bank
python experiments/exp1_predictive.py --dataset telco

# Experiment 2 (RQ2–RQ3) — Tables IV and V, Figures 3 and 4
python experiments/exp2_routing.py --dataset bank
python experiments/exp2_routing.py --dataset telco
```

Per-fold CSVs and summary files are written to `results/`.

---

## Using the router on your own data

```python
from haso.conformal import MondrianConformalRouter, routing_metrics

router = MondrianConformalRouter(alpha=0.10)
router.calibrate(cal_proba, cal_y)            # cal_proba: (n, 2) from predict_proba
to_agent = router.route(test_proba)           # boolean mask

print(routing_metrics(to_agent, test_y))
# {'automated_pct': ..., 'missed_pos_pct': ..., 'human_tier_lift': ...}
```

Group-conditional calibration, which controls the miss rate *inside* each
customer segment rather than only on average, needs one extra argument:

```python
router.calibrate(cal_proba, cal_y, groups=cal_age_band)
to_agent = router.route(test_proba, groups=test_age_band)
```

This matters. On Bank at α = 0.10, class-conditional calibration missed 13.8% of
buyers aged 30–59 but only 0.4% of those over 60. Calibrating per group brought
every band close to the target.

---

## Layout

```
haso/
  conformal.py      Mondrian conformal router — Eqs. (2)–(4)
  data.py           loading and preprocessing — Section III.C
  models.py         the seven learners — Section III.D
  ft_transformer.py FT-Transformer in PyTorch
  metrics.py        evaluation, Nadeau–Bengio corrected t-test, Holm
experiments/
  exp1_predictive.py  cross-validation, significance, chronological hold-out
  exp2_routing.py     routing sweep, subgroup audit, drift analysis
results/            generated output (git-ignored by default)
```

---

## Preprocessing notes

Reproducing the paper's numbers depends on three choices described in
Section III.C, all implemented in `haso/data.py`:

* **Bank** — `duration` is dropped. It is only known once the call has ended, so
  keeping it leaks the outcome; the UCI documentation advises removing it. The
  placeholder `pdays == 999` becomes a binary `previously_contacted` flag.
  Row order is preserved, since the chronological experiments depend on it.
* **Telco** — `customerID` is dropped and the 11 blank `TotalCharges` values,
  all belonging to zero-tenure customers, are set to 0. `SeniorCitizen` is a 0/1
  indicator and is treated as categorical, giving the 16 categorical / 3 numeric
  split reported in Table I.
* All runs use seed 42, and hyperparameters are fixed in advance rather than
  tuned, so every learner is compared under identical conditions.

---

## Reproduction

A check of the Telco routing experiment against the published tables:

| Rule | Paper (automated / missed %) | This code |
|---|---|---|
| α = 0.01 | 15.2 / 0.9 | 15.0 / 0.6 |
| α = 0.05 | 33.6 / 4.4 | 32.7 / 4.0 |
| α = 0.10 | 45.3 / 8.9 | 45.6 / 9.2 |
| α = 0.20 | 57.0 / 18.8 | 58.9 / 20.3 |
| naive p̂ < 0.5 | 77.9 / 44.8 | 77.6 / 45.0 |

Subgroup audit at α = 0.10 (missed positives): non-senior 10.8% → 8.8% and
senior 3.5% → 9.0% in the paper, against 10.9% → 8.9% and 4.2% → 8.3% here.

Small differences come from library versions and fold-assignment details.
Exact figures in the paper were produced on the authors' own runs.

---

## Citation

```bibtex
@inproceedings{iqbal2027haso,
  title     = {Risk-Controlled Human--AI Task Allocation for AI Sales Agents
               Using Conformal Prediction},
  author    = {Iqbal, Sajid and Naqvi, Mustahsan Hammad and Talha, Talha and
               Sajjad, Muhammad and Qasim, Muhammad and Waqar, Muhammad Tayyab},
  booktitle = {Proc. 8th Int. Conf. on Advancements in Computational Sciences (ICACS)},
  year      = {2027}
}
```

## License

MIT — see [LICENSE](LICENSE).
