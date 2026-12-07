"""The whole workflow in Python, on synthetic data.

    python examples/quickstart.py
"""

from pathlib import Path

from dicim_anomaly import AnomalyDetector, DetectorConfig, load_detector
from dicim_anomaly.datasets import make_synthetic

MODEL_DIR = Path(__file__).parent / "model"

# 1. Your data: one row per cycle, settings + measurements (+ optional machine id).
train = make_synthetic(60, 150, fault_share=0.01, seed=1, machine_prefix="F")
healthy = make_synthetic(20, 150, seed=2, machine_prefix="H")
new = make_synthetic(20, 150, fault_share=0.05, seed=3, machine_prefix="T")

# 2. Say what is what.
config = DetectorConfig.from_dict({
    "group": "machine_id",
    "inputs": {"categorical": ["program", "temperature"], "numeric": ["load_kg", "speed_rpm"]},
    "targets": {
        "energy": {"column": "energy_wh", "unit": "Wh", "transform": "log"},  # judge relative deviations
        "cycle_time": {"column": "duration_s", "unit": "s", "transform": "log"},
        "torque": {"column": "torque_max_nm", "unit": "Nm"},
    },
})

# 3. Learn what is normal; set thresholds on known-healthy machines.
detector = AnomalyDetector(config).fit(train, calibration=healthy)
detector.save(MODEL_DIR)

# 4. Score new cycles.
scored = load_detector(MODEL_DIR).score(new)
truth = scored["injected_fault"] != "none"
print(f"flagged {int(scored.anomaly.sum())} of {len(scored)} cycles")
print(f"  faulty cycles caught: {scored.anomaly[truth].mean():.0%}")
print(f"  healthy cycles flagged: {scored.anomaly[~truth].mean():.2%}")

# 5. One cycle at a time (e.g. inside a service).
result = detector.score_one(
    {"program": "cotton", "temperature": 60, "load_kg": 5.0, "speed_rpm": 1200},
    {"energy": 2500.0, "cycle_time": 9600.0, "torque": 4.8},
)
for name, target in result["targets"].items():
    print(f"  {name:<11} observed {target['observed']:>8.1f} expected {target['expected']:>8.1f} "
          f"[{target['lower']:.1f}, {target['upper']:.1f}] {target['unit']:<3} "
          f"anomaly={target['is_anomaly']}")
