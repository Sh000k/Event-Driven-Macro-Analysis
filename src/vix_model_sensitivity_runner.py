"""Milestone 7A.5B: isolated, frozen-specification VIX sensitivity analysis.

Save in Work_Project/src and run with the existing project Python interpreter.
This is a retrospective sensitivity analysis, not a new untouched test.
"""
from pathlib import Path
from datetime import datetime, timezone
import ast
import hashlib
import os
import re
import shutil
import subprocess
import sys
import uuid

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
CANDIDATE = ROOT / "data" / "audit" / "vix_sensitivity"
SRC = ROOT / "src"

# Uploaded source versions, normalised for Windows/Unix line endings and BOM.
REVIEWED_SOURCES = {
    "daily_macro_econometric_models.py": "f8c8f6ae2c7ad5370df0a1a1a8641d587255f5902a4511a3c77c3f7877fb875e",
    "final_out_of_sample_evaluation.py": "0ae361cee3a0e559b3a8668c697274fa923ce89065168a41d9b63db993628f12",
    "strategy_backtesting.py": "bde3852c4d432850cd6b81cbc9328233d9807e2694904ec84b290ec98be8fe55",
}

# Additional local modules imported by the frozen evaluation.
HELPERS = [
    "daily_return_prediction.py",
    "daily_direction_prediction.py",
    "event_driven_return_prediction.py",
]

INPUTS = [
    "market_returns.csv",
    "macro_features.csv",
    "point_in_time_data.csv",
    "daily_prediction_dataset.csv",
    "regression_model_selection.csv",
    "classification_model_selection.csv",
    "event_prediction_dataset.csv",
    "backtest_validation_summary.csv",
]
REPLACEMENTS = ["macro_features.csv", "daily_prediction_dataset.csv"]
ECON_OUTPUTS = [
    "daily_econometric_panel.csv",
    "daily_macro_model_coefficients.csv",
    "daily_macro_model_summary.csv",
    "daily_macro_model_residuals.csv",
]
FROZEN_OUTPUTS = [
    "regression_test_predictions.csv",
    "regression_test_metrics.csv",
    "regression_test_comparison.csv",
    "classification_test_predictions.csv",
    "classification_test_metrics.csv",
    "classification_test_comparison.csv",
    "final_forecast_loss_tests.csv",
    "event_test_predictions.csv",
    "event_test_metrics.csv",
    "daily_execution_test_forecasts.csv",
    "daily_execution_test_metrics.csv",
    "backtest_test_daily.csv",
    "backtest_test_summary.csv",
    "backtest_test_weights.csv",
    "final_backtest_comparison.csv",
    "final_strategy_return_tests.csv",
    "final_fit_audit.csv",
]
ALL_OUTPUTS = ECON_OUTPUTS + FROZEN_OUTPUTS
VIX_FEATURE = "Prior_VIX_Change_5D"
ATOL = 1e-9
RTOL = 1e-7
BASELINE_MODEL_NAMES = {
    "Zero_Return", "Expanding_Historical_Mean", "Previous_Day_Return",
    "Neutral_Probability_50", "Expanding_Up_Probability",
}
DAILY_STRATEGIES = {"Daily_Regression", "Daily_Classification"}


def sha256(path):
    with path.open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_text(path):
    return path.read_text(encoding="utf-8-sig")


def normalized_source_hash(path):
    return hashlib.sha256(source_text(path).encode("utf-8")).hexdigest()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def discover_source_files():
    """Copy reviewed scripts plus locally imported dependencies, not all src."""
    pending = list(REVIEWED_SOURCES) + HELPERS
    discovered = set()
    while pending:
        name = pending.pop()
        if name in discovered:
            continue
        path = SRC / name
        require(path.is_file(), f"Missing source file: {path}")
        source = source_text(path)
        tree = ast.parse(source, filename=name)
        if name in REVIEWED_SOURCES:
            require(
                normalized_source_hash(path) == REVIEWED_SOURCES[name],
                f"{name} differs from the reviewed attachment. "
                "Do not run a changed version without reviewing it first.",
            )
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                # Conservative preflight for hardcoded original drive paths.
                if re.match(r"^(?:[A-Za-z]:[\\/]|\\\\)", node.value.strip()):
                    raise RuntimeError(
                        f"Hardcoded absolute path detected in {name}. "
                        "Review it before running in a mirrored project."
                    )
            modules = []
            if isinstance(node, ast.Import):
                modules = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                modules = [node.module.split(".")[0]]
            for module in modules:
                local = module + ".py"
                if (SRC / local).is_file() and local not in discovered:
                    pending.append(local)
        discovered.add(name)
    return sorted(discovered)


def read_csv(directory, name):
    return pd.read_csv(directory / name)


def compare_frames(left, right, label, keys=None):
    """Numerical equality up to round-off, with strict schema/row checks."""
    if keys:
        require(not left.duplicated(keys).any(), f"Duplicate keys: {label} (left)")
        require(not right.duplicated(keys).any(), f"Duplicate keys: {label} (right)")
        left = left.sort_values(keys)
        right = right.sort_values(keys)
    pd.testing.assert_frame_equal(
        left.reset_index(drop=True),
        right.reset_index(drop=True),
        check_dtype=False, check_exact=False, rtol=RTOL, atol=ATOL,
        obj=label,
    )


def confirm_inputs():
    for name in INPUTS + ALL_OUTPUTS:
        require((PROCESSED / name).is_file(), f"Missing original file: {name}")
    for name in REPLACEMENTS:
        require((CANDIDATE / name).is_file(), f"Missing candidate file: {name}")

    old_macro = read_csv(PROCESSED, "macro_features.csv")
    new_macro = read_csv(CANDIDATE, "macro_features.csv")
    old_pred = read_csv(PROCESSED, "daily_prediction_dataset.csv")
    new_pred = read_csv(CANDIDATE, "daily_prediction_dataset.csv")

    require(old_macro.shape == new_macro.shape == (1508, 9),
            "Unexpected macro dataset shape.")
    require(old_pred.shape == new_pred.shape == (7230, 14),
            "Unexpected predictive dataset shape.")
    require(old_macro.columns.tolist() == new_macro.columns.tolist(),
            "Changed macro schema.")
    require(old_pred.columns.tolist() == new_pred.columns.tolist(),
            "Changed predictive schema.")

    compare_frames(old_macro.drop(columns="VIX"), new_macro.drop(columns="VIX"),
                   "Non-VIX macro inputs", ["Date"])
    compare_frames(old_pred.drop(columns=VIX_FEATURE),
                   new_pred.drop(columns=VIX_FEATURE),
                   "Non-VIX predictive inputs", ["Asset", "Date"])

    old = old_pred.sort_values(["Asset", "Date"]).reset_index(drop=True)
    new = new_pred.sort_values(["Asset", "Date"]).reset_index(drop=True)
    require(np.isfinite(new[VIX_FEATURE]).all(), "Non-finite candidate VIX feature.")
    changed = ~np.isclose(old[VIX_FEATURE], new[VIX_FEATURE], atol=1e-8, rtol=0)
    observed = new.loc[changed, ["Date", "Sample"]].drop_duplicates()
    counts = observed.groupby("Sample").size().to_dict()
    require(int(changed.sum()) == 576, "Candidate change count differs from 7A.5A.")
    require(counts == {"Training": 36, "Validation": 14, "Testing": 46},
            f"Candidate sample changes differ from 7A.5A: {counts}")

    for name in ["regression_model_selection.csv", "classification_model_selection.csv"]:
        table = read_csv(PROCESSED, name)
        require(table["Selection_Sample"].eq("Validation").all(),
                f"Non-validation model selection: {name}")
        require(table["Asset"].is_unique and len(table) == 6,
                f"Unexpected frozen selection: {name}")
    print("Candidate input validation: PASS")
    print("Changed predictive rows:", int(changed.sum()))
    print("Changed dates by sample:", counts)


def original_manifest():
    """Hash original inputs, outputs and Python sources, excluding audit runs."""
    files = list(SRC.glob("*.py"))
    for folder in [ROOT / "data" / "raw", PROCESSED]:
        if folder.exists():
            files.extend(p for p in folder.rglob("*") if p.is_file())
    files.extend(CANDIDATE / name for name in REPLACEMENTS)
    return {p.relative_to(ROOT).as_posix(): sha256(p) for p in sorted(set(files))}


def manifest_diff(before, after):
    records = []
    for name in sorted(set(before) | set(after)):
        previous, current = before.get(name), after.get(name)
        records.append({
            "File": name, "SHA256_Before": previous,
            "SHA256_After": current, "Unchanged": previous == current,
        })
    return pd.DataFrame(records)


def create_mirror(run_root, sources, reconciled):
    """Independent physical copies; no hardlinks or symlinks to originals."""
    mirror_src = run_root / "src"
    mirror_data = run_root / "data" / "processed"
    mirror_src.mkdir(parents=True, exist_ok=False)
    mirror_data.mkdir(parents=True, exist_ok=False)
    for name in sources:
        shutil.copy2(SRC / name, mirror_src / name)
    for name in INPUTS:
        source_dir = CANDIDATE if reconciled and name in REPLACEMENTS else PROCESSED
        shutil.copy2(source_dir / name, mirror_data / name)
    return mirror_data


def run_script(run_root, script):
    log = run_root / (Path(script).stem + ".log")
    print(f"Running {run_root.name}: {script}", flush=True)
    # Run with the same installed Python environment, but mirrored code/cwd.
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["PYTHONIOENCODING"] = "utf-8"
    with log.open("w", encoding="utf-8") as stream:
        completed = subprocess.run(
            [sys.executable, "-B", str(run_root / "src" / script)],
            cwd=run_root, env=env, stdout=stream, stderr=subprocess.STDOUT,
        )
    if completed.returncode:
        tail = "\n".join(log.read_text(encoding="utf-8", errors="replace").splitlines()[-30:])
        print(tail)
        raise RuntimeError(f"{script} failed; complete log: {log}")
    print("Completed. Log:", log.name, flush=True)


def run_mirror(run_root, sources, reconciled):
    mirror = create_mirror(run_root, sources, reconciled)
    hashes = {name: sha256(mirror / name) for name in INPUTS}
    run_script(run_root, "daily_macro_econometric_models.py")
    run_script(run_root, "final_out_of_sample_evaluation.py")
    for name, previous in hashes.items():
        require(sha256(mirror / name) == previous,
                f"Mirrored input changed during evaluation: {name}")
    for name in ALL_OUTPUTS:
        require((mirror / name).is_file(), f"Missing generated output: {name}")
    # Check the econometric and predictive VIX features agree over common rows.
    panel = read_csv(mirror, "daily_econometric_panel.csv")
    pred = read_csv(mirror, "daily_prediction_dataset.csv")
    eligible = panel.loc[panel["Common_Sample_Eligible"], ["Asset", "Date", VIX_FEATURE]]
    compare_frames(eligible, pred[["Asset", "Date", VIX_FEATURE]],
                   f"{run_root.name} econometric/predictive lineage", ["Asset", "Date"])
    return mirror


def confirm_baseline(baseline, output):
    records = []
    for name in ALL_OUTPUTS:
        try:
            compare_frames(read_csv(PROCESSED, name), read_csv(baseline, name), name)
            records.append({"Dataset": name, "Passed": True, "Details": ""})
        except (AssertionError, RuntimeError, ValueError) as exc:
            records.append({"Dataset": name, "Passed": False, "Details": str(exc)[:1500]})
    result = pd.DataFrame(records)
    result.to_csv(output / "baseline_reproduction.csv", index=False)
    print("\nOriginal Baseline Reproduction:")
    print(result[["Dataset", "Passed"]].to_string(index=False))
    if not result["Passed"].all():
        print(result.loc[~result["Passed"], ["Dataset", "Details"]].to_string(index=False))
        raise RuntimeError("Original baseline not reproduced. Sensitivity run not started.")
    print(f"All {len(result)} original outputs reproduced within numerical tolerance.")


def check_controls(baseline, corrected, output):
    checks = []

    def check(label, a, b, keys=None):
        try:
            compare_frames(a, b, label, keys)
            checks.append({"Control": label, "Passed": True, "Details": ""})
        except (AssertionError, RuntimeError, ValueError) as exc:
            checks.append({"Control": label, "Passed": False, "Details": str(exc)[:1500]})

    for name in ["event_test_predictions.csv", "event_test_metrics.csv", "final_fit_audit.csv"]:
        check(name, read_csv(baseline, name), read_csv(corrected, name))

    a = read_csv(baseline, "daily_econometric_panel.csv")
    b = read_csv(corrected, "daily_econometric_panel.csv")
    check("Econometric panel except VIX", a.drop(columns=VIX_FEATURE),
          b.drop(columns=VIX_FEATURE), ["Asset", "Date"])

    for kind, actual, forecast in [
        ("regression", "Return_Pct", "Predicted_Return_Pct"),
        ("classification", "Actual_Up", "Probability_Up"),
    ]:
        name = f"{kind}_test_predictions.csv"
        a, b = read_csv(baseline, name), read_csv(corrected, name)
        keys = ["Asset", "Date", "Model"]
        check(f"{kind} targets, dates and model identities",
              a[keys + [actual, "Sample"]], b[keys + [actual, "Sample"]], keys)
        check(f"{kind} unaffected benchmark forecasts",
              a.loc[a["Model"].isin(BASELINE_MODEL_NAMES), keys + [forecast]],
              b.loc[b["Model"].isin(BASELINE_MODEL_NAMES), keys + [forecast]], keys)

        name = f"{kind}_test_comparison.csv"
        a, b = read_csv(baseline, name), read_csv(corrected, name)
        cols = ["Asset", "Selected_Model", "Best_Validation_Candidate",
                "Fixed_Benchmark", "Validation_Selected_Loss", "Test_Benchmark_Loss"]
        check(f"{kind} frozen selection and benchmark", a[cols], b[cols], ["Asset"])

    a = read_csv(baseline, "daily_execution_test_forecasts.csv")
    b = read_csv(corrected, "daily_execution_test_forecasts.csv")
    cols = [c for c in a.columns if c not in ["Predicted_Return_Pct", "Probability_Up"]]
    check("Executable dates, targets and selected models", a[cols], b[cols],
          ["Asset", "Entry_Date"])

    for name in ["backtest_test_daily.csv", "backtest_test_summary.csv", "backtest_test_weights.csv"]:
        a, b = read_csv(baseline, name), read_csv(corrected, name)
        check(f"Unaffected strategies: {name}",
              a.loc[~a["Strategy"].isin(DAILY_STRATEGIES)],
              b.loc[~b["Strategy"].isin(DAILY_STRATEGIES)])

    table = pd.DataFrame(checks)
    table.to_csv(output / "sensitivity_control_checks.csv", index=False)
    print("\nSensitivity Controls:")
    print(table[["Control", "Passed"]].to_string(index=False))
    require(table["Passed"].all(),
            "Sensitivity control failures; inspect sensitivity_control_checks.csv.")


def metric_comparison(baseline, corrected, name, keys, metrics=None):
    a, b = read_csv(baseline, name), read_csv(corrected, name)
    if metrics is None:
        metrics = [c for c in a.select_dtypes(include="number").columns if c not in keys]
    cols = keys + metrics
    require(not a.duplicated(keys).any() and not b.duplicated(keys).any(),
            f"Duplicate metric keys: {name}")
    merged = a[cols].merge(b[cols], on=keys, how="outer",
                           suffixes=("_Original", "_Reconciled"),
                           validate="one_to_one", indicator=True)
    require(merged["_merge"].eq("both").all(), f"Unmatched metric rows: {name}")
    merged = merged.drop(columns="_merge")
    for metric in metrics:
        merged[metric + "_Change"] = (
            merged[metric + "_Reconciled"] - merged[metric + "_Original"]
        )
    return merged


def produce_comparisons(baseline, corrected, output):
    summary = {}
    specs = [
        ("econometric_models", "daily_macro_model_summary.csv", ["Asset", "Model"], None),
        ("econometric_coefficients", "daily_macro_model_coefficients.csv",
         ["Asset", "Model", "Feature"], None),
        ("regression_frozen", "regression_test_comparison.csv",
         ["Asset", "Selected_Model", "Best_Validation_Candidate", "Fixed_Benchmark"], None),
        ("classification_frozen", "classification_test_comparison.csv",
         ["Asset", "Selected_Model", "Best_Validation_Candidate", "Fixed_Benchmark"], None),
        ("regression_metrics", "regression_test_metrics.csv", ["Asset", "Model"], None),
        ("classification_metrics", "classification_test_metrics.csv", ["Asset", "Model"], None),
        ("execution_metrics", "daily_execution_test_metrics.csv", ["Asset"], None),
        ("strategy_performance", "backtest_test_summary.csv", ["Strategy", "Cost_BPS"], None),
        ("forecast_loss_tests", "final_forecast_loss_tests.csv",
         ["Forecast_Type", "Asset", "Candidate_Model", "Benchmark_Model"], None),
        ("strategy_return_tests", "final_strategy_return_tests.csv",
         ["Strategy", "Benchmark", "Cost_BPS"], None),
    ]
    for label, name, keys, metrics in specs:
        table = metric_comparison(baseline, corrected, name, keys, metrics)
        table.to_csv(output / (label + "_sensitivity.csv"), index=False)
        summary[label] = table

    econ = summary["econometric_models"]
    print("\nEconometric Sensitivity - Full Model:")
    print(econ.loc[econ["Model"].eq("Financial and Macro Conditions"), [
        "Asset", "Adjusted_R_Squared_Original", "Adjusted_R_Squared_Reconciled",
        "Macro_Joint_Holm_P_Original", "Macro_Joint_Holm_P_Reconciled",
    ]].round(6).to_string(index=False))

    for label, title in [("regression_frozen", "Regression RMSE"),
                         ("classification_frozen", "Classification Brier Score")]:
        table = summary[label]
        print(f"\nFrozen {title} Sensitivity:")
        print(table[["Asset", "Selected_Model", "Test_Selected_Loss_Original",
                     "Test_Selected_Loss_Reconciled", "Test_Selected_Loss_Change",
                     "Selected_Improvement_Pct_Original",
                     "Selected_Improvement_Pct_Reconciled"]].round(6).to_string(index=False))

    table = summary["execution_metrics"]
    print("\nExecutable Forecast Sensitivity:")
    print(table[["Asset", "Executable_RMSE_Original", "Executable_RMSE_Reconciled",
                 "Executable_Brier_Original", "Executable_Brier_Reconciled"]]
          .round(6).to_string(index=False))

    table = summary["strategy_performance"]
    cols = ["Strategy", "Cost_BPS", "Cumulative_Return_Pct_Original",
            "Cumulative_Return_Pct_Reconciled", "Cumulative_Return_Pct_Change",
            "Maximum_Drawdown_Pct_Original", "Maximum_Drawdown_Pct_Reconciled",
            "Return_Volatility_Ratio_Original", "Return_Volatility_Ratio_Reconciled"]
    print("\n2025 Strategy Sensitivity - 10 BPS:")
    print(table.loc[table["Cost_BPS"].eq(10), cols].round(6).to_string(index=False))

    print("\nDaily Strategy Net Return Sensitivity - All Costs:")
    print(table.loc[table["Strategy"].isin(DAILY_STRATEGIES), cols[:5]]
          .round(6).to_string(index=False))


def main():
    print("Milestone 7A.5B - Reconciled VIX Sensitivity")
    sources = discover_source_files()
    confirm_inputs()
    print("Local source files to mirror:", ", ".join(sources))

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "_" + uuid.uuid4().hex[:8]
    output = CANDIDATE / "runs" / run_id
    output.mkdir(parents=True, exist_ok=False)
    print("Run directory:", output)

    before = original_manifest()
    pd.DataFrame([{"Source": name, "SHA256": sha256(SRC / name)}
                  for name in sources]).to_csv(output / "source_manifest.csv", index=False)
    try:
        baseline = run_mirror(output / "original_baseline", sources, reconciled=False)
        confirm_baseline(baseline, output)
        require(original_manifest() == before,
                "Original project files changed during the baseline run.")

        corrected = run_mirror(output / "reconciled_vix", sources, reconciled=True)
        check_controls(baseline, corrected, output)
        produce_comparisons(baseline, corrected, output)
    finally:
        integrity = manifest_diff(before, original_manifest())
        integrity.to_csv(output / "original_file_integrity.csv", index=False)
        print("\nOriginal project file integrity:")
        print("Files checked:", len(integrity))
        print("Changed files:", int((~integrity["Unchanged"]).sum()))
        require(integrity["Unchanged"].all(),
                "Original project file changes detected. Inspect original_file_integrity.csv.")

    print("\nSensitivity run completed.")
    print("Model selection frozen; 2024 validation selections retained.")
    print("2025 was re-evaluated retrospectively; not a new untouched test.")
    print("Original research datasets preserved.")
    print("Run directory:", output)


if __name__ == "__main__":
    main()
