"""Evaluation: read run artifacts -> metrics dict."""

import json


def evaluate(run_dir):
    final = json.loads((run_dir / "artifacts" / "final.json").read_text(encoding="utf-8"))
    sample_files = sorted((run_dir / "artifacts").glob("sample_*.json"))
    return {
        "samples": final["samples"],
        "experiment": final["experiment"],
        "artifacts": len(sample_files),
    }

