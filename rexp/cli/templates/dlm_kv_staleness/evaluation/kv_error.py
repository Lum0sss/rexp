"""KV error evaluation skeleton: read saved KV artifacts -> metrics."""


def evaluate(run_dir):
    kv_files = sorted((run_dir / "artifacts").glob("kv_step_*.json"))
    return {
        "kv_steps_saved": len(kv_files),
        "kv_error": None,  # TODO: implement KV staleness metric from saved artifacts
    }

