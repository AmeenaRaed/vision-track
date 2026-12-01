"""Check reports/performance_metrics.json against the minimum passing thresholds."""

import argparse
import json
import sys
from pathlib import Path

from utils.config import load_config

PROJECT_DIR = Path(__file__).resolve().parents[1]

REQUIRED_KEYS = (
    "detection_precision",
    "detection_recall",
    "f1_score",
    "average_fps_per_stream",
    "average_latency_ms",
)


def load_metrics(metrics_path):
    metrics_path = Path(metrics_path)
    if not metrics_path.is_file():
        return {}

    with open(metrics_path, "r") as file:
        return json.load(file)


def check_metrics(metrics, thresholds):
    checks = []

    for key in REQUIRED_KEYS:
        value = metrics.get(key)
        minimum = thresholds.get(key)
        is_number = isinstance(value, (int, float)) and not isinstance(value, bool)

        checks.append(
            {
                "metric": key,
                "value": value if is_number else None,
                "minimum": minimum,
                "present": is_number,
                "passed": is_number and (minimum is None or value >= minimum),
            }
        )

    return checks


def main():
    config = load_config()

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=PROJECT_DIR / config["metrics_file"])
    args = parser.parse_args()

    checks = check_metrics(load_metrics(args.metrics), config["thresholds"])

    for check in checks:
        value = "missing" if not check["present"] else f'{check["value"]:.4f}'
        minimum = "-" if check["minimum"] is None else f'>= {check["minimum"]}'
        print(f'{"PASS" if check["passed"] else "FAIL"}  {check["metric"]:<25} {value:>10}  {minimum}')

    sys.exit(0 if all(check["passed"] for check in checks) else 1)


if __name__ == "__main__":
    main()
