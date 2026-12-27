"""Offline verification report. Run: python scripts/offline_check.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core.offline_verify import run_all  # noqa: E402


def main() -> int:
    report = run_all(ROOT, ROOT / "outputs" / "reports" / "offline_report.json")
    for c in report["checks"]:
        print(("PASS " if c["passed"] else "FAIL ") + c["name"])
        if not c["passed"]:
            print("     ", json.dumps(c["detail"], indent=2))
    print("\nLimits:", *report["limits"], sep="\n - ")
    print("\nReport saved to outputs/reports/offline_report.json")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
