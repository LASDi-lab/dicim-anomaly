"""Write the synthetic example data to examples/data/.

    python examples/make_synthetic.py

* train.csv   - 60 fleet machines, 1 % of cycles faulty (unlabelled in practice);
* healthy.csv - 20 other machines known to be healthy, for calibration;
* test.csv    - 20 new machines, 5 % of cycles faulty, with the truth in ``injected_fault``.
"""

from pathlib import Path

from dicim_anomaly.datasets import make_synthetic

OUT = Path(__file__).parent / "data"


def main() -> None:
    OUT.mkdir(exist_ok=True)
    sets = {
        "train": make_synthetic(60, 150, fault_share=0.01, seed=1, machine_prefix="F"),
        "healthy": make_synthetic(20, 150, fault_share=0.0, seed=2, machine_prefix="H"),
        "test": make_synthetic(20, 150, fault_share=0.05, seed=3, machine_prefix="T"),
    }
    for name, frame in sets.items():
        path = OUT / f"{name}.csv"
        frame.to_csv(path, index=False)
        print(f"{path}: {len(frame)} rows, {int((frame.injected_fault != 'none').sum())} faulty")


if __name__ == "__main__":
    main()
