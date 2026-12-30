import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    brier_score_loss,
    log_loss,
    confusion_matrix
)

from daily_return_prediction import (
    PROCESSED_DIR,
    FEATURE_SETS,
    ID_COLUMNS,
    TARGET
)


# ============================================================
# 1. Configuration
# ============================================================

DIRECTION_TARGET = "Actual_Up"

BASELINES = [
    "Neutral_Probability_50",
    "Expanding_Up_Probability"
]

MODEL_SPECS = {}

for feature_set in FEATURE_SETS:

    for c in [0.01, 0.1, 1.0]:

        MODEL_SPECS[f"Logistic_{c}_{feature_set}"] = {
            "Family": f"Logistic_{c}",
            "Feature_Set": feature_set,
            "Algorithm": "Logistic Regression",
            "C": c
        }

    MODEL_SPECS[f"RF_Classifier_{feature_set}"] = {
        "Family": "Random Forest",
        "Feature_Set": feature_set,
        "Algorithm": "Random Forest",
        "C": None
    }


# ============================================================
# 2. Model construction
# ============================================================

def build_classifier(spec):

    if spec["Algorithm"] == "Logistic Regression":

        return Pipeline([
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                C=spec["C"],
                max_iter=1000,
                random_state=42
            ))
        ])

    elif spec["Algorithm"] == "Random Forest":

        return RandomForestClassifier(
            n_estimators=120,
            max_depth=3,
            min_samples_leaf=30,
            max_features=1.0,
            random_state=42,
            n_jobs=-1
        )

    else:

        raise ValueError("Unknown classifier.")


# ============================================================
# 3. Directional benchmark forecasts
# ============================================================

def build_directional_baselines(
    asset_data,
    evaluation_sample="Validation"
):

    data = asset_data.sort_values("Date").copy()

    # Use only realised outcomes before the forecast date.

    data["Expanding_Up_Probability"] = (
        data[DIRECTION_TARGET]
        .shift(1)
        .expanding()
        .mean()
    )

    data["Neutral_Probability_50"] = 0.5

    evaluation = data.loc[
        data["Sample"] == evaluation_sample
    ].copy()

    predictions = evaluation.melt(
        id_vars=ID_COLUMNS + [DIRECTION_TARGET],
        value_vars=BASELINES,
        var_name="Model",
        value_name="Probability_Up"
    )

    # Probabilities equal to 0.5 are classified as positive
    # under our fixed threshold convention.

    predictions["Predicted_Up"] = (
        predictions["Probability_Up"] >= 0.5
    ).astype(int)

    return predictions


# ============================================================
# 4. Walk-forward classification
# ============================================================

def walk_forward_classifier(
    asset_data,
    model_name,
    evaluation_sample="Validation"
):

    spec = MODEL_SPECS[model_name]

    features = FEATURE_SETS[
        spec["Feature_Set"]
    ]

    asset_data = asset_data.sort_values("Date").copy()

    evaluation_data = asset_data.loc[
        asset_data["Sample"] == evaluation_sample
    ].copy()

    evaluation_data["Forecast_Month"] = (
        evaluation_data["Date"]
        .dt.to_period("M")
    )

    prediction_records = []
    audit_records = []

    for month, batch in evaluation_data.groupby(
        "Forecast_Month"
    ):

        first_forecast_date = batch["Date"].min()

        training_data = asset_data.loc[
            asset_data["Date"] < first_forecast_date
        ].copy()

        last_training_date = training_data["Date"].max()

        earliest_feature_date = (
            batch["Feature_As_Of_Date"].min()
        )

        assert len(training_data) >= 250

        assert (
            last_training_date <= earliest_feature_date
        ), "Training information leakage detected."

        X_train = training_data[features]
        y_train = training_data[DIRECTION_TARGET]

        X_forecast = batch[features]

        assert y_train.nunique() == 2

        model = build_classifier(spec)

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(
            X_forecast
        )

        positive_class_index = list(
            model.classes_
        ).index(1)

        probability_up = probabilities[
            :, positive_class_index
        ]

        predictions = batch[
            ID_COLUMNS + [DIRECTION_TARGET]
        ].copy()

        predictions["Model"] = model_name

        predictions["Probability_Up"] = (
            probability_up
        )

        predictions["Predicted_Up"] = (
            probability_up >= 0.5
        ).astype(int)

        prediction_records.append(predictions)

        audit_records.append({
            "Asset": batch["Asset"].iloc[0],
            "Model": model_name,
            "Sample": evaluation_sample,
            "Forecast_Month": str(month),
            "Training_Observations": len(training_data),
            "Training_End_Date": last_training_date,
            "First_Forecast_Date": first_forecast_date,
            "Earliest_Feature_Date": earliest_feature_date,
            "Forecast_Observations": len(batch)
        })

    return (
        pd.concat(
            prediction_records,
            ignore_index=True
        ),
        pd.DataFrame(audit_records)
    )


# ============================================================
# 5. Evaluate classification performance
# ============================================================

def evaluate_classifiers(predictions):

    records = []

    for asset, asset_data in predictions.groupby("Asset"):

        reference = asset_data.loc[
            asset_data["Model"]
            == "Expanding_Up_Probability"
        ].sort_values("Date")

        reference_brier = brier_score_loss(
            reference[DIRECTION_TARGET],
            reference["Probability_Up"]
        )

        for model_name, group in asset_data.groupby(
            "Model"
        ):

            group = group.sort_values("Date")

            assert np.array_equal(
                group["Date"].to_numpy(),
                reference["Date"].to_numpy()
            )

            assert np.array_equal(
                group[DIRECTION_TARGET].to_numpy(),
                reference[DIRECTION_TARGET].to_numpy()
            )

            actual = group[
                DIRECTION_TARGET
            ].to_numpy()

            predicted = group[
                "Predicted_Up"
            ].to_numpy()

            probability = group[
                "Probability_Up"
            ].to_numpy()

            brier = brier_score_loss(
                actual, probability
            )

            tn, fp, fn, tp = confusion_matrix(
                actual,
                predicted,
                labels=[0, 1]
            ).ravel()

            spec = MODEL_SPECS.get(model_name)

            records.append({
                "Asset": asset,
                "Model": model_name,
                "Sample": group["Sample"].iloc[0],
                "Model_Type": (
                    "Classifier"
                    if spec is not None
                    else "Benchmark"
                ),
                "Family": (
                    spec["Family"]
                    if spec is not None
                    else model_name
                ),
                "Feature_Set": (
                    spec["Feature_Set"]
                    if spec is not None
                    else "Benchmark"
                ),
                "Observations": len(group),
                "Actual_Up_Pct": np.mean(actual) * 100,
                "Predicted_Up_Pct": (
                    np.mean(predicted) * 100
                ),
                "Accuracy_Pct": (
                    accuracy_score(actual, predicted)
                    * 100
                ),
                "Balanced_Accuracy_Pct": (
                    balanced_accuracy_score(
                        actual, predicted
                    ) * 100
                ),
                "ROC_AUC": (
                    roc_auc_score(actual, probability)
                    if len(np.unique(actual)) == 2
                    else np.nan
                ),
                "Brier_Score": brier,
                "Brier_Skill_Score": (
                    1 - brier / reference_brier
                    if reference_brier > 0
                    else np.nan
                ),
                "Log_Loss": log_loss(
                    actual,
                    probability,
                    labels=[0, 1]
                ),
                "True_Negatives": tn,
                "False_Positives": fp,
                "False_Negatives": fn,
                "True_Positives": tp
            })

    return pd.DataFrame(records)


# ============================================================
# 6. Select models using validation Brier score
# ============================================================

def select_classifiers(metrics):

    records = []

    for asset, group in metrics.groupby("Asset"):

        benchmarks = group.loc[
            group["Model_Type"] == "Benchmark"
        ]

        classifiers = group.loc[
            group["Model_Type"] == "Classifier"
        ]

        best_benchmark = benchmarks.loc[
            benchmarks["Brier_Score"].idxmin()
        ]

        best_classifier = classifiers.loc[
            classifiers["Brier_Score"].idxmin()
        ]

        selected = (
            best_classifier
            if best_classifier["Brier_Score"]
            < best_benchmark["Brier_Score"]
            else best_benchmark
        )

        improvement = (
            1
            - best_classifier["Brier_Score"]
            / best_benchmark["Brier_Score"]
        ) * 100

        records.append({
            "Asset": asset,
            "Best_Benchmark": best_benchmark["Model"],
            "Benchmark_Brier": best_benchmark["Brier_Score"],
            "Best_Classifier": best_classifier["Model"],
            "Classifier_Brier": best_classifier["Brier_Score"],
            "Brier_Improvement_Pct": improvement,
            "Selected_Model": selected["Model"],
            "Selected_Brier": selected["Brier_Score"],
            "Selected_Accuracy_Pct": selected["Accuracy_Pct"],
            "Selected_Balanced_Accuracy_Pct": (
                selected["Balanced_Accuracy_Pct"]
            ),
            "Selected_ROC_AUC": selected["ROC_AUC"],
            "Selection_Sample": "Validation"
        })

    return pd.DataFrame(records)


# ============================================================
# 7. Main analysis
# ============================================================

def main():

    df = pd.read_csv(
        PROCESSED_DIR / "daily_prediction_dataset.csv",
        parse_dates=["Date", "Feature_As_Of_Date"]
    )

    # Continue to exclude 2025 from model development.

    development_data = df.loc[
        df["Sample"].isin(
            ["Training", "Validation"]
        )
    ].copy()

    development_data[DIRECTION_TARGET] = (
        development_data[TARGET] > 0
    ).astype(int)

    assert not development_data.duplicated(
        ["Asset", "Date"]
    ).any()

    assert (
        development_data["Feature_As_Of_Date"]
        < development_data["Date"]
    ).all()

    all_predictions = []
    all_audits = []

    # ========================================================
    # 8. Generate forecasts
    # ========================================================

    for asset, asset_data in development_data.groupby(
        "Asset"
    ):

        print(f"\nEstimating classifiers for {asset}...")

        baseline_predictions = build_directional_baselines(
            asset_data
        )

        all_predictions.append(baseline_predictions)

        for model_name in MODEL_SPECS:

            predictions, audit = walk_forward_classifier(
                asset_data,
                model_name
            )

            all_predictions.append(predictions)
            all_audits.append(audit)

    forecast_results = pd.concat(
        all_predictions,
        ignore_index=True
    )

    fit_audit = pd.concat(
        all_audits,
        ignore_index=True
    )

    assert not forecast_results.duplicated(
        ["Asset", "Date", "Model"]
    ).any()

    assert np.isfinite(
        forecast_results["Probability_Up"]
    ).all()

    assert forecast_results[
        "Probability_Up"
    ].between(0, 1).all()

    assert (
        forecast_results["Sample"] == "Validation"
    ).all()

    # ========================================================
    # 9. Evaluate models
    # ========================================================

    metrics = evaluate_classifiers(
        forecast_results
    )

    selection = select_classifiers(metrics)

    # ========================================================
    # 10. Incremental macroeconomic feature comparison
    # ========================================================

    classifier_metrics = metrics.loc[
        metrics["Model_Type"] == "Classifier"
    ].copy()

    feature_comparison = (
        classifier_metrics.pivot(
            index=["Asset", "Family"],
            columns="Feature_Set",
            values="Brier_Score"
        )
        .reset_index()
    )

    feature_comparison["Macro_Brier_Improvement_Pct"] = (
        1
        - feature_comparison["Full"]
        / feature_comparison["Financial"]
    ) * 100

    # ========================================================
    # 11. Actual class distribution
    # ========================================================

    validation = development_data.loc[
        development_data["Sample"] == "Validation"
    ]

    class_distribution = (
        validation.groupby("Asset")
        .agg(
            Observations=(DIRECTION_TARGET, "size"),
            Positive_Return_Pct=(DIRECTION_TARGET, "mean"),
            Zero_Return_Days=(
                TARGET,
                lambda x: (x == 0).sum()
            )
        )
    )

    class_distribution["Positive_Return_Pct"] *= 100

    # ========================================================
    # 12. Save results
    # ========================================================

    forecast_results.to_csv(
        PROCESSED_DIR / "classification_validation_predictions.csv",
        index=False
    )

    metrics.to_csv(
        PROCESSED_DIR / "classification_validation_metrics.csv",
        index=False
    )

    selection.to_csv(
        PROCESSED_DIR / "classification_model_selection.csv",
        index=False
    )

    feature_comparison.to_csv(
        PROCESSED_DIR / "classification_macro_feature_comparison.csv",
        index=False
    )

    fit_audit.to_csv(
        PROCESSED_DIR / "classification_fit_audit.csv",
        index=False
    )

    # ========================================================
    # 13. Diagnostics
    # ========================================================

    print("\nCandidate Classifier Specifications:")
    print(len(MODEL_SPECS))

    print("\nTotal Specifications Including Benchmarks:")
    print(forecast_results["Model"].nunique())

    print("\nForecast Dataset Shape:")
    print(forecast_results.shape)

    print("\nTotal Model Fits:")
    print(len(fit_audit))

    print("\nTraining Alignment Violations:")
    print(
        (
            fit_audit["Training_End_Date"]
            > fit_audit["Earliest_Feature_Date"]
        ).sum()
    )

    print("\nValidation Class Distribution:")
    print(class_distribution.round(4))

    print("\nBrier Scores:")
    print(
        metrics.pivot(
            index="Asset",
            columns="Model",
            values="Brier_Score"
        ).round(4).to_string()
    )

    print("\nClassification Accuracy (%):")
    print(
        metrics.pivot(
            index="Asset",
            columns="Model",
            values="Accuracy_Pct"
        ).round(2).to_string()
    )

    print("\nBalanced Accuracy (%):")
    print(
        metrics.pivot(
            index="Asset",
            columns="Model",
            values="Balanced_Accuracy_Pct"
        ).round(2).to_string()
    )

    print("\nROC-AUC:")
    print(
        metrics.pivot(
            index="Asset",
            columns="Model",
            values="ROC_AUC"
        ).round(4).to_string()
    )

    print("\nBest Classifier Selection:")
    print(selection.round(4).to_string(index=False))

    print("\nIncremental Macroeconomic Feature Performance:")
    print(
        feature_comparison.round(4).to_string(index=False)
    )

    print("\nTest-period forecasts evaluated: 0")

    print("\nDirectional prediction successfully completed.")


if __name__ == "__main__":

    main()