"""
Export VBD model predictions in the Results (80-10-10) folder layout.

Output structure:
  abc/4 - Results (80-10-10)/
    1 - [VBD] Logistic Regression/
      Classification/
      Regression/
    2 - [VBD] Neural Network/
      Classification/
      Regression/
    3 - [VBD] Ensemble/
      Classification/
      Regression/

Each Classification CSV has:
  Actual_Label, Predicted_Label, Actual_Numeric, Predicted_Numeric

Each Regression CSV has:
  Actual_Score, Predicted_Continuous, Predicted_Rounded_Integer, Absolute_Error
"""

import os
import sys
from pathlib import Path

CURRENT = Path(__file__).resolve()
UTILS_DIR = CURRENT.parents[1]
sys.path.insert(0, str(UTILS_DIR))

from utils import *  # noqa: F403

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor, VotingClassifier, VotingRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.svm import SVC, SVR


OUTPUT_ROOT = os.path.join(BASE, "abc", "4 - Results (80-10-10)")
WINE_TYPES = ["Combined", "Red", "White"]
LABEL_MAP = {0: "Bad", 1: "Medium", 2: "Good"}


def ensure_model_dirs(model_folder):
    classification_dir = os.path.join(OUTPUT_ROOT, model_folder, "Classification")
    regression_dir = os.path.join(OUTPUT_ROOT, model_folder, "Regression")
    os.makedirs(classification_dir, exist_ok=True)
    os.makedirs(regression_dir, exist_ok=True)
    return classification_dir, regression_dir


def build_logistic_classifier(X_train):
    base_model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    )
    return make_standardized_model_pipeline(base_model, X_train, skew_threshold=1.0)[0]


def build_linear_regressor(X_train):
    base_model = LinearRegression()
    return make_standardized_model_pipeline(base_model, X_train, skew_threshold=1.0)[0]


def build_neural_classifier(X_train):
    base_model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=800,
        early_stopping=True,
        random_state=42,
    )
    return make_standardized_model_pipeline(base_model, X_train, skew_threshold=1.0)[0]


def build_neural_regressor(X_train):
    base_model = MLPRegressor(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        max_iter=1000,
        early_stopping=True,
        random_state=42,
    )
    return make_standardized_model_pipeline(base_model, X_train, skew_threshold=1.0)[0]


def build_ensemble_classifier(X_train):
    log_reg_base = LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    )
    log_reg = make_standardized_model_pipeline(log_reg_base, X_train, skew_threshold=1.0)[0]

    random_forest = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=1,
    )

    svm_base = SVC(
        kernel="rbf",
        probability=True,
        class_weight="balanced",
        random_state=42,
    )
    svm = make_standardized_model_pipeline(svm_base, X_train, skew_threshold=1.0)[0]

    return VotingClassifier(
        estimators=[
            ("logistic_regression", log_reg),
            ("random_forest", random_forest),
            ("svm", svm),
        ],
        voting="soft",
    )


def build_ensemble_regressor(X_train):
    random_forest = RandomForestRegressor(
        n_estimators=300,
        random_state=42,
        n_jobs=1,
    )

    svr_base = SVR(kernel="rbf", C=10.0, epsilon=0.1)
    svr = make_standardized_model_pipeline(svr_base, X_train, skew_threshold=1.0)[0]

    linear_base = LinearRegression()
    linear_regression = make_standardized_model_pipeline(linear_base, X_train, skew_threshold=1.0)[0]

    return VotingRegressor(
        estimators=[
            ("random_forest", random_forest),
            ("svr", svr),
            ("linear_regression", linear_regression),
        ]
    )


def export_classification(model_name, model_folder, build_model, classification_dir):
    rows = []
    for wine_type in WINE_TYPES:
        X_train, y_train, X_val, y_val, X_test, y_test = load_vbd_data_unscaled(wine_type=wine_type)
        model = build_model(X_train)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        export_df = pd.DataFrame({
            "Actual_Label": [LABEL_MAP[int(v)] for v in y_test],
            "Predicted_Label": [LABEL_MAP[int(v)] for v in y_pred],
            "Actual_Numeric": y_test.astype(int),
            "Predicted_Numeric": y_pred.astype(int),
        })
        out_path = os.path.join(classification_dir, f"Classification_{wine_type}.csv")
        export_df.to_csv(out_path, index=False)
        print(f"  Saved: {out_path} {export_df.shape}")

        metrics = evaluate_classification(y_test, y_pred, split_name=f"{model_name} {wine_type}", verbose=False)
        rows.append({"Model": model_name, "Task": "Classification", "Wine_Type": wine_type, **metrics})
    return rows


def export_regression(model_name, model_folder, build_model, regression_dir, file_prefix="Regression"):
    rows = []
    for wine_type in WINE_TYPES:
        X_train, y_train, X_val, y_val, X_test, y_test = load_vbd_regression_data(wine_type=wine_type)
        model = build_model(X_train)
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        y_round = np.clip(np.rint(y_pred), 3, 9).astype(int)

        export_df = pd.DataFrame({
            "Actual_Score": y_test.astype(int),
            "Predicted_Continuous": y_pred,
            "Predicted_Rounded_Integer": y_round,
            "Absolute_Error": np.abs(y_test - y_pred),
        })
        out_path = os.path.join(regression_dir, f"{file_prefix}_{wine_type}.csv")
        export_df.to_csv(out_path, index=False)
        print(f"  Saved: {out_path} {export_df.shape}")

        metrics = evaluate_regression(y_test, y_pred, split_name=f"{model_name} {wine_type}", verbose=False)
        rows.append({"Model": model_name, "Task": "Regression", "Wine_Type": wine_type, **metrics})
    return rows


def main():
    print_section("EXPORT RESULTS BY MODEL")
    all_rows = []

    model_specs = [
        {
            "name": "Logistic Regression",
            "folder": "1 - [VBD] Logistic Regression",
            "classification_builder": build_logistic_classifier,
            # LogisticRegression is classification-only; LinearRegression is its regression counterpart.
            "regression_builder": build_linear_regressor,
            "regression_prefix": "Regression_LinearRegression",
        },
        {
            "name": "Neural Network",
            "folder": "2 - [VBD] Neural Network",
            "classification_builder": build_neural_classifier,
            "regression_builder": build_neural_regressor,
            "regression_prefix": "Regression_NeuralNetwork",
        },
        {
            "name": "Ensemble",
            "folder": "3 - [VBD] Ensemble",
            "classification_builder": build_ensemble_classifier,
            "regression_builder": build_ensemble_regressor,
            "regression_prefix": "Regression_Ensemble",
        },
    ]

    for spec in model_specs:
        print_section(spec["name"])
        classification_dir, regression_dir = ensure_model_dirs(spec["folder"])
        all_rows.extend(export_classification(
            spec["name"],
            spec["folder"],
            spec["classification_builder"],
            classification_dir,
        ))
        all_rows.extend(export_regression(
            spec["name"],
            spec["folder"],
            spec["regression_builder"],
            regression_dir,
            file_prefix=spec["regression_prefix"],
        ))

    summary_df = pd.DataFrame(all_rows)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    summary_path = os.path.join(RESULTS_DIR, "03g_export_results_by_model_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print_section("SUMMARY")
    print(f"  Export root: {OUTPUT_ROOT}")
    print(f"  Summary saved: {summary_path}")
    print("  DONE!")


if __name__ == "__main__":
    main()
