import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


# ==========================================
# PROJECT STATUS
# ==========================================

def project_status():

    required_files = [
        "data/raw/market_data.csv",
        "data/processed/point_in_time_data.csv",
        "data/processed/market_returns.csv",
        "data/processed/macro_features.csv",
        "data/processed/daily_prediction_dataset.csv",
        "data/processed/backtest_test_summary.csv",
        "reports/dashboard/event_driven_macro_dashboard.html"
    ]

    print("\nEvent-Driven Macro Analysis Project")
    print("=" * 50)

    for filename in required_files:

        path = ROOT / filename

        if path.is_file():
            status = "AVAILABLE"
        else:
            status = "MISSING"

        print(f"{status:12} {filename}")


# ==========================================
# DASHBOARD GENERATION
# ==========================================

def build_dashboard():

    subprocess.run(
        [
            sys.executable,
            str(ROOT / "src" / "build_research_dashboard.py")
        ],
        cwd=ROOT,
        check=True
    )


# ==========================================
# MAIN COMMAND-LINE INTERFACE
# ==========================================

def main():

    parser = argparse.ArgumentParser(
        description="Event-Driven Macro Analysis Project"
    )

    parser.add_argument(
        "command",
        nargs="?",
        choices=[
            "status",
            "dashboard"
        ]
    )

    args = parser.parse_args()

    if args.command == "status":
        project_status()

    elif args.command == "dashboard":
        build_dashboard()

    else:
        parser.print_help()


if __name__ == "__main__":
    main()