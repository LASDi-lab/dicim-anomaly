"""Command-line interface.

    dicim-anomaly fit config.yaml -o model/
    dicim-anomaly calibrate model/ healthy.csv
    dicim-anomaly score model/ new.csv -o scored.csv
    dicim-anomaly info model/
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from dicim_anomaly import __version__
from dicim_anomaly.config import DetectorConfig
from dicim_anomaly.detector import AnomalyDetector
from dicim_anomaly.io import load_detector, read_table, save_detector, write_table


def _print_summary(detector: AnomalyDetector) -> None:
    summary = detector.summary()
    print(f"calibrated on: {summary.get('calibrated_on')} ({summary.get('n_calibration_rows')} rows), "
          f"target rate per criterion: {summary.get('target_rate')}")
    for name, stats in summary["targets"].items():
        unit = f" {stats['unit']}" if stats.get("unit") else ""
        if stats.get("transform") == "log":
            sigma = f"sigma~{stats['global_sigma']:.1%} (relative)"
        else:
            sigma = f"sigma={stats['global_sigma']:.4g}{unit}"
        print(
            f"  {name:<16} {sigma}  MAE={stats['mae']:.4g}{unit}  "
            f"interval coverage={stats['interval_coverage']:.1%}  "
            f"calibration anomaly rate={stats['anomaly_rate']:.2%}"
        )


def _fit(args: argparse.Namespace) -> int:
    config = DetectorConfig.from_yaml(args.config)
    train_path = args.data or config.data.get("train")
    if not train_path:
        raise SystemExit("no training data: set data.train in the config or pass --data")
    calibration_path = args.calibration or config.data.get("calibration")
    train = read_table(train_path)
    calibration = read_table(calibration_path) if calibration_path else None
    detector = AnomalyDetector(config).fit(train, calibration=calibration)
    save_detector(detector, args.output)
    _print_summary(detector)
    print(f"saved to {args.output}")
    return 0


def _calibrate(args: argparse.Namespace) -> int:
    detector = load_detector(args.model)
    detector.calibrate(read_table(args.data), target_rate=args.target_rate)
    save_detector(detector, args.output or args.model)
    _print_summary(detector)
    return 0


def _score(args: argparse.Namespace) -> int:
    detector = load_detector(args.model)
    scored = detector.score(read_table(args.data))
    if args.output:
        write_table(scored, args.output)
        print(f"wrote {len(scored)} rows to {args.output}")
    else:
        scored.to_csv(sys.stdout, index=False)
    n = int(scored["anomaly"].sum())
    print(f"{n} of {len(scored)} rows flagged as anomalies ({n / len(scored):.2%})", file=sys.stderr)
    return 0


def _info(args: argparse.Namespace) -> int:
    detector = load_detector(args.model)
    if args.json:
        print(json.dumps(detector.summary(), indent=2, default=str))
    else:
        print(detector)
        _print_summary(detector)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dicim-anomaly", description=__doc__.split("\n")[0])
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    fit = sub.add_parser("fit", help="fit models and calibrate thresholds from a YAML config")
    fit.add_argument("config")
    fit.add_argument("-o", "--output", required=True, help="directory to save the detector to")
    fit.add_argument("--data", help="training data (overrides data.train)")
    fit.add_argument("--calibration", help="calibration data (overrides data.calibration)")
    fit.set_defaults(func=_fit)

    cal = sub.add_parser("calibrate", help="recalibrate a saved detector on other (healthy) data")
    cal.add_argument("model")
    cal.add_argument("data")
    cal.add_argument("--target-rate", type=float)
    cal.add_argument("-o", "--output", help="save elsewhere instead of overwriting the model")
    cal.set_defaults(func=_calibrate)

    score = sub.add_parser("score", help="score measurements with a saved detector")
    score.add_argument("model")
    score.add_argument("data")
    score.add_argument("-o", "--output", help="CSV or Parquet file (default: CSV to stdout)")
    score.set_defaults(func=_score)

    info = sub.add_parser("info", help="show a saved detector's configuration and calibration")
    info.add_argument("model")
    info.add_argument("--json", action="store_true")
    info.set_defaults(func=_info)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
