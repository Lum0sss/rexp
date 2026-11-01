#!/usr/bin/env python
"""Research Experiment Platform CLI entry point.

Usage:
    python -m rexp <command> [options]

The interpreter used to run rexp itself needs the platform core dependencies
(pyyaml, pydantic, typer, rich). Experiments run in whatever environment is
configured on the node (e.g. llm-platform).
"""

try:
    from rexp.cli.main import main
except ModuleNotFoundError as exc:
    if exc.name in ("typer", "pydantic", "yaml", "rich"):
        print(
            "REXP platform dependencies are missing in this Python environment "
            f"(missing module: {exc.name}).\n"
            "Install them first:\n"
            "    python -m pip install pyyaml pydantic typer rich\n"
            "Then run this command again."
        )
        raise SystemExit(1)
    raise


if __name__ == "__main__":
    main()

