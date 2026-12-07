import shutil
from pathlib import Path

import pandas as pd

from dicim_anomaly.cli import main

EXAMPLE_CONFIG = Path(__file__).parents[1] / "examples" / "config.yaml"


def test_fit_info_calibrate_score(tmp_path, train, healthy, test_set, capsys):
    shutil.copy(EXAMPLE_CONFIG, tmp_path / "config.yaml")
    (tmp_path / "data").mkdir()
    train.to_csv(tmp_path / "data" / "train.csv", index=False)
    healthy.to_csv(tmp_path / "data" / "healthy.csv", index=False)
    test_set.to_csv(tmp_path / "test.csv", index=False)
    model = tmp_path / "model"

    assert main(["fit", str(tmp_path / "config.yaml"), "-o", str(model)]) == 0
    assert "calibrated on: calibration data" in capsys.readouterr().out
    assert main(["info", str(model), "--json"]) == 0
    assert '"energy"' in capsys.readouterr().out
    assert main(["calibrate", str(model), str(tmp_path / "data" / "healthy.csv"), "--target-rate", "0.001"]) == 0
    assert main(["score", str(model), str(tmp_path / "test.csv"), "-o", str(tmp_path / "scored.csv")]) == 0

    scored = pd.read_csv(tmp_path / "scored.csv")
    assert len(scored) == len(test_set) and "anomaly" in scored
