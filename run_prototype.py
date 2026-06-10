from __future__ import annotations

from pathlib import Path

from src.verification import load_scenarios, render_expert_note, verify_scenario


def main() -> None:
    root = Path(__file__).resolve().parent
    scenarios_path = root / "data" / "control_scenarios.json"
    out_dir = root / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_note = out_dir / "expert_note.md"

    scenarios = load_scenarios(scenarios_path)
    results = [verify_scenario(scenario) for scenario in scenarios]

    note_text = render_expert_note(results)
    out_note.write_text(note_text, encoding="utf-8")

    passed = sum(1 for r in results if r.checks_passed)
    print("Verification prototype completed.")
    print(f"Scenarios passed: {passed}/{len(results)}")
    print(f"Expert note generated: {out_note}")


if __name__ == "__main__":
    main()
