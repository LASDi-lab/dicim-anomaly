# dicim-anomaly

Learn what a measurement *should* be, given the settings it was taken under, and flag
the measurements that deviate.

You describe your data: which columns are the **inputs** (settings, parameters: program,
temperature, load, speed, …) and which are the **targets** (what is measured: energy,
cycle time, peak torque, …). The library learns the expected value of every target from
the inputs, sets thresholds on data you consider normal, and tells you for each new
measurement whether it is an anomaly.

It works on tabular data with **one row per cycle / part / run** and scalar measurements.

The method comes from the anomaly detector developed in the DICIM project for household
appliances, where it runs on service data of washing machines.

## Install

```bash
pip install -e .            # from a clone of this repository
pip install -e .[parquet]   # + Parquet support
```

Python ≥ 3.10; depends on numpy, pandas, scikit-learn, joblib and PyYAML.

## Quick start

```python
from dicim_anomaly import AnomalyDetector, DetectorConfig, load_detector

config = DetectorConfig.from_dict({
    "group": "machine_id",                     # optional: which machine a row belongs to
    "inputs": {
        "categorical": ["program", "temperature"],
        "numeric": ["load_kg", "speed_rpm"],
    },
    "targets": {
        "energy":     {"column": "energy_wh",     "unit": "Wh", "transform": "log"},
        "cycle_time": {"column": "duration_s",    "unit": "s",  "transform": "log"},
        "torque":     {"column": "torque_max_nm", "unit": "Nm"},
    },
})

detector = AnomalyDetector(config).fit(train_df, calibration=healthy_df)
detector.save("model/")

scored = load_detector("model/").score(new_df)
scored[["energy_expected", "energy_score", "anomaly"]]

detector.score_one(
    {"program": "cotton", "temperature": 60, "load_kg": 5.0, "speed_rpm": 1200},
    {"energy": 2500.0, "cycle_time": 9600.0, "torque": 4.8},
)
```

A runnable version on synthetic data is in [examples/quickstart.py](examples/quickstart.py).

## Command line

The same with a YAML file ([examples/config.yaml](examples/config.yaml)):

```bash
python examples/make_synthetic.py                       # writes examples/data/*.csv
dicim-anomaly fit examples/config.yaml -o model/        # fit + calibrate, prints a summary
dicim-anomaly score model/ examples/data/test.csv -o scored.csv
dicim-anomaly calibrate model/ more_healthy.csv         # new thresholds, same models
dicim-anomaly info model/                               # what was fitted, on what
```

Input files can be CSV or Parquet.

## Your data

| Column kind | Required | Notes |
| --- | --- | --- |
| inputs (`categorical`) | yes (≥ 1 input in total) | any values; up to 254 distinct per column; values not seen in training are treated as missing |
| inputs (`numeric`) | | numbers |
| targets | yes (≥ 1) | numbers; each target gets its own models and thresholds |
| `group` | no | machine / device id. Strongly recommended when you have several rows per machine |
| anything else | no | ignored and passed through by `score()` |

Inputs and targets may not contain missing values; drop or fill those rows first.

**Which data to train on.** Training data should be mostly normal; a few anomalies do
little harm because all spread estimates are robust. Thresholds mean "this share of the
calibration data would be flagged", so calibrate on data you trust to be healthy when you
have it (`fit(train, calibration=healthy)` or `calibrate(healthy)`). Without it, the
thresholds are set on machines held out of training.

**`target_rate` is a calibration budget, not a guaranteed false-alarm rate.** It holds on
the calibration data; on new machines expect it to be somewhat higher (on the synthetic
example, 0.2 % per criterion on calibration gives about 0.3–0.6 % per target on new
healthy machines). The threshold is a high percentile, so give calibration enough rows:
with 0.002, every 1 000 rows put only two above the cutoff.

**Only include inputs that are settings**, known before the measurement, never other
measurements of the same cycle: an input that already reflects a fault teaches the model
to expect the fault.

**Absolute or relative deviations.** By default a deviation is judged in the target's
units. When a target spans very different magnitudes and its spread grows with its size
(energy of a cold quick wash vs a hot long one), set `transform: log` on it: the models
then work on `log(1 + value)` and a deviation means "+30 % more than expected". Without
it, the same +30 % on a small value can disappear inside the spread of the large values.
Results (`expected`, `lower`, `upper`, `residual`) are always reported in the target's
own units; only the `z` values are in log units. The target must be non-negative.

## How it decides

For every target:

1. A gradient-boosted model (`HistGradientBoostingRegressor`) predicts the **expected
   value** from the inputs. Two quantile models predict a lower and upper bound (by
   default the 10th and 90th percentile).
2. The **residual** is measured − expected.
3. The residual is compared with three estimates of the normal spread:
   - **global** – one robust (MAD-based) sigma for all data;
   - **combo** – a sigma per combination of settings (categorical values plus quantile
     bins of numeric inputs), shrunk towards the global one when a combination is rare;
   - **quantile** – the width of the quantile band of this very measurement.
4. Each criterion has its own cutoff, set so that it alone flags `target_rate` (default
   0.2 %) of the calibration data. A criterion **votes** when the residual exceeds its
   cutoff.
5. The measurement is an **anomaly when at least two of the three criteria vote**.

The reported `<target>_score` is the second-largest of the three ratios
`|residual| / (sigma × cutoff)`: it is ≥ 1 exactly when two criteria vote, and it can
be used to rank measurements. A row is an `anomaly` when any target is.

Training and calibration never share a `group` value, so thresholds are not set on
machines the model has memorised.

## Output of `score()`

The input table plus, for each target `t`:

| Column | Meaning |
| --- | --- |
| `t_expected`, `t_lower`, `t_upper` | expected value and quantile band |
| `t_residual` | measured − expected |
| `t_z_global`, `t_z_combo`, `t_z_quantile` | residual in units of each sigma |
| `t_ratio_*` | residual relative to each criterion's cutoff (≥ 1 = vote) |
| `t_votes` | number of criteria voting (0–3) |
| `t_score` | second-largest ratio (≥ 1 = anomaly) |
| `t_anomaly` | anomaly on this target |

and `anomaly` (any target) and `anomaly_score` (largest target score).
`predict()` returns only the expected values and bands, without measurements.

## Configuration reference

```yaml
data: {train: train.csv, calibration: healthy.csv}   # CLI only; relative to the YAML file
group: machine_id
inputs: {categorical: [...], numeric: [...]}
targets: {name: {column: ..., unit: ..., transform: none | log}}
calibration:
  target_rate: 0.002            # share each criterion may flag on calibration data
  test_size: 0.2                # share of groups (or rows) held out for calibration
  combo_columns: auto           # inputs defining a "settings combination"
  n_bins: 5                     # quantile bins per numeric combo column
  shrinkage_prior_n: 100        # rows of prior weight pulling a combo sigma to the global one
  quantile_floor_fraction: 0.0  # lower bound on the quantile sigma (share of global sigma)
model:                          # HistGradientBoostingRegressor settings
  max_iter: 300
  learning_rate: 0.06
  max_leaf_nodes: 31
  min_samples_leaf: 20
  early_stopping: true
  validation_fraction: 0.1
  n_iter_no_change: 20
  quantiles: [0.1, 0.9]
random_state: 42
```

Unknown keys are rejected.

## Saved models

`save()` writes `detector.joblib` and a readable `metadata.json` (configuration,
cutoffs, calibration anomaly rate, interval coverage, library versions). The joblib file
is a pickle: load only models you trust, with the scikit-learn version they were saved
with.

## Development

```bash
pip install -e .[dev]
pytest
```

## License

MIT
