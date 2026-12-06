"""Run one live investigation from the terminal (local development only).

    python scripts/run_cli.py calculator "Investigate this program..."
    python scripts/run_cli.py task_counter --json
"""
import json
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from buddy.controller import run_investigation  # noqa: E402
from buddy.llm import DEFAULT_MODEL, GeminiSession  # noqa: E402


def main():
    args = [a for a in sys.argv[1:] if a != "--json"]
    case_id = args[0] if args else "calculator"
    task = args[1] if len(args) > 1 else None
    secrets = ROOT / ".streamlit" / "secrets.toml"
    key = tomllib.loads(secrets.read_text()).get("GEMINI_API_KEY") if secrets.exists() else None

    result = run_investigation(
        case_id, task,
        lambda prompt, decls: GeminiSession(key, prompt, decls, DEFAULT_MODEL),
        model_name=DEFAULT_MODEL,
    )
    if "--json" in sys.argv:
        print(json.dumps(result.to_dict(), indent=2))
        return
    print(f"case={result.case_id} model={result.model_name} outcome={result.outcome} "
          f"model_calls={result.model_calls} tool_calls={result.tool_calls}")
    for s in result.trace:
        print(f"\n[{s.number}] {s.kind.upper()} {s.action}\n    reason: {s.reason}\n"
              f"    result: {s.result}\n    next:   {s.next}")
    if result.interpretation:
        print("\nINTERPRETATION")
        for k, v in result.interpretation.items():
            print(f"  {k}: {v}")
    if result.error:
        print(f"\nERROR ({result.error_kind}): {result.error}")


if __name__ == "__main__":
    main()
