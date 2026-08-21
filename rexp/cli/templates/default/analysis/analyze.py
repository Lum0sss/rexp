"""Analysis: read artifacts/metrics -> summary + plots (never modify raw artifacts)."""

import json


def analyze(run_dir):
    metrics = {}
    metrics_file = run_dir / "evaluation" / "metrics.json"
    if metrics_file.exists():
        metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    sample_files = sorted((run_dir / "artifacts").glob("sample_*.json"))
    summary = {
        "sample_count": len(sample_files),
        "metrics": metrics,
    }
    plots_dir = run_dir / "analysis" / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    (plots_dir / "progress.txt").write_text(
        "\n".join(f"sample {i + 1}" for i in range(len(sample_files))), encoding="utf-8"
    )
    (run_dir / "analysis" / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary

