import io
import os
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
import openpyxl
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter


DEFAULT_CSV = os.path.join(os.path.dirname(__file__), "data", "healthcare_dataset.csv")


def load_and_clean_dataset(csv_path=DEFAULT_CSV, max_rows=15000):
    """
    Task 1 & Task 2: Import dataset, identify input & target variables,
    and perform preprocessing (cleaning, date feature engineering, encoding).
    """
    df_raw = pd.read_csv(csv_path)
    original_shape = df_raw.shape
    missing_before = int(df_raw.isnull().sum().sum())
    duplicates_before = int(df_raw.duplicated().sum())

    # Remove exact duplicates
    df = df_raw.drop_duplicates().copy()

    # Sample if huge so interactive UI retraining stays fast (<2 seconds) while preserving distribution
    sampled = False
    if len(df) > max_rows:
        df = df.sample(n=max_rows, random_state=42).reset_index(drop=True)
        sampled = True

    # Standardize string casing where messy (e.g., Name column)
    for col in df.select_dtypes(include=["object"]).columns:
        df[col] = df[col].astype(str).str.strip()
        if col.lower() == "name":
            df[col] = df[col].str.title()

    # Date feature engineering if admission/discharge dates exist
    engineered_cols = []
    if "Date of Admission" in df.columns and "Discharge Date" in df.columns:
        adm = pd.to_datetime(df["Date of Admission"], errors="coerce")
        dis = pd.to_datetime(df["Discharge Date"], errors="coerce")
        df["Length_of_Stay_Days"] = (dis - adm).dt.days.fillna(0).clip(lower=0)
        df["Admission_Month"] = adm.dt.month.fillna(1).astype(int)
        engineered_cols.extend(["Length_of_Stay_Days", "Admission_Month"])

    # Clean numeric anomalies (e.g., negative billing amounts)
    if "Billing Amount" in df.columns:
        df["Billing Amount"] = pd.to_numeric(df["Billing Amount"], errors="coerce").fillna(0).clip(lower=0).round(2)

    # Fill any remaining missing values
    for col in df.columns:
        if df[col].isnull().any():
            if pd.api.types.is_numeric_dtype(df[col]):
                df[col] = df[col].fillna(df[col].median())
            else:
                df[col] = df[col].fillna(df[col].mode()[0])

    # Identify high-cardinality ID/Name columns to drop from model features
    drop_candidates = []
    for col in df.columns:
        if col.lower() in ["name", "id", "patient_id", "doctor", "hospital", "date of admission", "discharge date"]:
            drop_candidates.append(col)

    return df, {
        "original_rows": int(original_shape[0]),
        "original_cols": int(original_shape[1]),
        "processed_rows": int(df.shape[0]),
        "processed_cols": int(df.shape[1]),
        "missing_before": missing_before,
        "duplicates_removed": duplicates_before,
        "sampled_for_speed": sampled,
        "engineered_features": engineered_cols,
        "dropped_high_cardinality": drop_candidates,
    }


def run_random_forest_pipeline(
    csv_path=DEFAULT_CSV,
    target_col="Test Results",
    test_size=0.2,
    n_estimators=100,
    max_depth=12,
    random_state=42,
):
    """
    Executes Tasks 1 through 7 end-to-end and returns structured JSON metrics,
    chart distributions, feature importances, confusion matrix, and sample predictions.
    """
    df, prep_stats = load_and_clean_dataset(csv_path)

    if target_col not in df.columns:
        # Fallback to last categorical column if user uploaded a custom Kaggle dataset
        cat_cols = [c for c in df.columns if df[c].nunique() <= 15 and c not in prep_stats["dropped_high_cardinality"]]
        target_col = cat_cols[-1] if cat_cols else df.columns[-1]

    # Candidate target columns for UI dropdown (categorical with 2..15 classes)
    available_targets = [
        c for c in df.columns
        if 2 <= df[c].nunique() <= 15 and c not in prep_stats["dropped_high_cardinality"]
    ]
    if target_col not in available_targets:
        available_targets.append(target_col)

    # Task 1: Separate Input Features (X) and Target Variable (y)
    exclude_cols = set(prep_stats["dropped_high_cardinality"] + [target_col])
    feature_cols = [c for c in df.columns if c not in exclude_cols]

    X_raw = df[feature_cols].copy()
    y_raw = df[target_col].astype(str).copy()

    # Encode categorical predictors and target
    encoders = {}
    X_encoded = X_raw.copy()
    categorical_features = []
    numerical_features = []

    for col in feature_cols:
        if pd.api.types.is_numeric_dtype(X_encoded[col]):
            numerical_features.append(col)
        else:
            categorical_features.append(col)
            le = LabelEncoder()
            X_encoded[col] = le.fit_transform(X_encoded[col].astype(str))
            encoders[col] = {
                "classes": le.classes_.tolist(),
                "mapping": {cls: int(idx) for idx, cls in enumerate(le.classes_)},
            }

    target_encoder = LabelEncoder()
    y_encoded = target_encoder.fit_transform(y_raw)
    class_names = target_encoder.classes_.tolist()

    # Task 3: Split dataset into Training and Testing sets (Stratified)
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X_encoded,
        y_encoded,
        df.index,
        test_size=float(test_size),
        random_state=int(random_state),
        stratify=y_encoded if len(np.unique(y_encoded)) > 1 else None,
    )

    # Task 4: Implement and Train Random Forest Classifier
    depth_val = None if int(max_depth) <= 0 else int(max_depth)
    rf_model = RandomForestClassifier(
        n_estimators=int(n_estimators),
        max_depth=depth_val,
        random_state=int(random_state),
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)

    # Task 5: Generate Predictions for the Testing Dataset
    y_pred = rf_model.predict(X_test)
    y_proba = rf_model.predict_proba(X_test)

    # Task 6: Display Model Performance (Accuracy Score & Confusion Matrix)
    acc = float(accuracy_score(y_test, y_pred))
    prec = float(precision_score(y_test, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_test, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    cm = confusion_matrix(y_test, y_pred).tolist()

    cls_report_dict = classification_report(
        y_test, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    per_class_metrics = []
    for cname in class_names:
        m = cls_report_dict.get(cname, {})
        per_class_metrics.append({
            "class": cname,
            "precision": round(float(m.get("precision", 0)) * 100, 2),
            "recall": round(float(m.get("recall", 0)) * 100, 2),
            "f1_score": round(float(m.get("f1-score", 0)) * 100, 2),
            "support": int(m.get("support", 0)),
        })

    # Feature Importances
    importances = rf_model.feature_importances_
    feat_imp = sorted(
        [{"feature": col, "importance": round(float(imp) * 100, 2)} for col, imp in zip(feature_cols, importances)],
        key=lambda x: x["importance"],
        reverse=True,
    )

    # Exploratory Data Distributions for Charts (Pie, Bar, Doughnut, Histogram, Grouped Bar)
    target_counts = y_raw.value_counts()
    target_dist = {
        "labels": target_counts.index.tolist(),
        "values": [int(v) for v in target_counts.values],
    }

    # Additional domain charts
    secondary_charts = {}
    if "Medical Condition" in df.columns:
        mc = df["Medical Condition"].value_counts()
        secondary_charts["medical_condition"] = {
            "labels": mc.index.tolist(),
            "values": [int(v) for v in mc.values],
        }
    if "Admission Type" in df.columns:
        at = df["Admission Type"].value_counts()
        secondary_charts["admission_type"] = {
            "labels": at.index.tolist(),
            "values": [int(v) for v in at.values],
        }
    if "Insurance Provider" in df.columns:
        ip = df["Insurance Provider"].value_counts()
        secondary_charts["insurance_provider"] = {
            "labels": ip.index.tolist(),
            "values": [int(v) for v in ip.values],
        }
    if "Age" in df.columns:
        bins = [0, 20, 35, 50, 65, 80, 120]
        labels = ["0-20", "21-35", "36-50", "51-65", "66-80", "80+"]
        age_groups = pd.cut(df["Age"], bins=bins, labels=labels).value_counts().reindex(labels).fillna(0)
        secondary_charts["age_distribution"] = {
            "labels": labels,
            "values": [int(v) for v in age_groups.values],
        }

    # Build Sample Predictions Table (Top 35 test rows)
    sample_indices = idx_test[:35]
    sample_predictions = []
    for i, orig_idx in enumerate(sample_indices):
        row_data = df.loc[orig_idx]
        actual_lbl = class_names[y_test[i]]
        pred_lbl = class_names[y_pred[i]]
        conf = round(float(np.max(y_proba[i])) * 100, 1)
        record = {
            "row_id": int(orig_idx) + 1,
            "actual": actual_lbl,
            "predicted": pred_lbl,
            "confidence": conf,
            "match": bool(actual_lbl == pred_lbl),
        }
        # Include key readable attributes
        for preview_col in ["Name", "Age", "Gender", "Medical Condition", "Admission Type", "Billing Amount", "Medication"]:
            if preview_col in df.columns and preview_col != target_col:
                val = row_data[preview_col]
                record[preview_col] = float(val) if isinstance(val, (np.floating, float)) else (int(val) if isinstance(val, (np.integer, int)) else str(val))
        # Fallback for custom datasets
        if len(record) <= 5:
            for c in feature_cols[:4]:
                val = row_data[c]
                record[c] = str(val)
        sample_predictions.append(record)

    # Raw Dataset Preview (First 20 rows)
    dataset_preview = df.head(20).fillna("").to_dict(orient="records")

    # Schema metadata
    schema_info = []
    for col in df.columns:
        role = "Target Variable (y)" if col == target_col else ("Input Feature (X)" if col in feature_cols else "Dropped Identifier")
        schema_info.append({
            "column": col,
            "dtype": str(df[col].dtype),
            "unique_values": int(df[col].nunique()),
            "sample_value": str(df[col].iloc[0]),
            "role": role,
        })

    # Interactive Prediction Form Schema (defaults & options for live inference simulator)
    form_fields = []
    for col in feature_cols:
        if col in encoders:
            form_fields.append({
                "name": col,
                "type": "select",
                "options": encoders[col]["classes"],
                "default": encoders[col]["classes"][0],
            })
        else:
            median_val = float(df[col].median())
            form_fields.append({
                "name": col,
                "type": "number",
                "min": round(float(df[col].min()), 2),
                "max": round(float(df[col].max()), 2),
                "default": round(median_val, 2),
            })

    return {
        "dataset_name": os.path.basename(csv_path),
        "target_col": target_col,
        "available_targets": available_targets,
        "hyperparams": {
            "test_size": float(test_size),
            "train_size": round(1.0 - float(test_size), 2),
            "n_estimators": int(n_estimators),
            "max_depth": int(max_depth),
            "random_state": int(random_state),
        },
        "preprocessing": prep_stats,
        "features": {
            "total": len(feature_cols),
            "numerical": numerical_features,
            "categorical": categorical_features,
            "all": feature_cols,
        },
        "split_counts": {
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "total_samples": int(len(df)),
        },
        "metrics": {
            "accuracy": round(acc * 100, 2),
            "precision": round(prec * 100, 2),
            "recall": round(rec * 100, 2),
            "f1_score": round(f1 * 100, 2),
            "class_names": class_names,
            "confusion_matrix": cm,
            "per_class": per_class_metrics,
        },
        "feature_importances": feat_imp,
        "target_distribution": target_dist,
        "secondary_charts": secondary_charts,
        "sample_predictions": sample_predictions,
        "dataset_preview": dataset_preview,
        "schema_info": schema_info,
        "form_fields": form_fields,
        "_model_artifacts": {
            "model": rf_model,
            "encoders": encoders,
            "target_encoder": target_encoder,
            "feature_cols": feature_cols,
            "df_test_sample": df.loc[sample_indices],
            "y_test_sample": [class_names[i] for i in y_test[:35]],
            "y_pred_sample": [class_names[i] for i in y_pred[:35]],
        },
    }


def predict_single_instance(artifacts, input_dict):
    """Runs live inference for a single patient/record entered in the UI."""
    model = artifacts["model"]
    encoders = artifacts["encoders"]
    target_encoder = artifacts["target_encoder"]
    feature_cols = artifacts["feature_cols"]

    row = {}
    for col in feature_cols:
        val = input_dict.get(col)
        if col in encoders:
            classes = encoders[col]["classes"]
            if str(val) in encoders[col]["mapping"]:
                row[col] = encoders[col]["mapping"][str(val)]
            else:
                row[col] = 0
        else:
            try:
                row[col] = float(val)
            except (ValueError, TypeError):
                row[col] = 0.0

    X_single = pd.DataFrame([row])[feature_cols]
    pred_idx = model.predict(X_single)[0]
    proba = model.predict_proba(X_single)[0]
    pred_label = target_encoder.inverse_transform([pred_idx])[0]

    probabilities = [
        {"class": cls, "probability": round(float(p) * 100, 2)}
        for cls, p in zip(target_encoder.classes_, proba)
    ]
    probabilities.sort(key=lambda x: x["probability"], reverse=True)

    return {
        "prediction": str(pred_label),
        "confidence": probabilities[0]["probability"],
        "probabilities": probabilities,
    }


def generate_excel_report(results):
    """Generates a multi-sheet styled Excel workbook (.xlsx) for downloadable reporting."""
    wb = openpyxl.Workbook()

    # Styling definitions (Nothing OS monochrome + crimson accent)
    header_fill = PatternFill(start_color="111111", end_color="111111", fill_type="solid")
    sub_fill = PatternFill(start_color="F4F4F5", end_color="F4F4F5", fill_type="solid")
    accent_fill = PatternFill(start_color="D71921", end_color="D71921", fill_type="solid")
    header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    title_font = Font(name="Calibri", size=14, bold=True, color="111111")
    bold_font = Font(name="Calibri", size=11, bold=True, color="111111")
    regular_font = Font(name="Calibri", size=11, color="222222")
    thin_border = Border(
        left=Side(style="thin", color="D4D4D8"),
        right=Side(style="thin", color="D4D4D8"),
        top=Side(style="thin", color="D4D4D8"),
        bottom=Side(style="thin", color="D4D4D8"),
    )

    # Sheet 1: Executive Summary & Metrics
    ws1 = wb.active
    ws1.title = "Model Summary"
    ws1["A1"] = "RANDOM FOREST CLASSIFICATION REPORT"
    ws1["A1"].font = title_font
    ws1["A2"] = f"Dataset: {results['dataset_name']} | Target Variable: {results['target_col']}"
    ws1["A2"].font = regular_font

    summary_rows = [
        ("Metric / Parameter", "Value"),
        ("Total Processed Records", results["split_counts"]["total_samples"]),
        ("Training Set Samples", results["split_counts"]["train_samples"]),
        ("Testing Set Samples", results["split_counts"]["test_samples"]),
        ("Number of Trees (n_estimators)", results["hyperparams"]["n_estimators"]),
        ("Max Tree Depth (max_depth)", results["hyperparams"]["max_depth"]),
        ("Overall Test Accuracy (%)", results["metrics"]["accuracy"]),
        ("Weighted Precision (%)", results["metrics"]["precision"]),
        ("Weighted Recall (%)", results["metrics"]["recall"]),
        ("Weighted F1-Score (%)", results["metrics"]["f1_score"]),
    ]

    for r_idx, (k, v) in enumerate(summary_rows, start=4):
        c1 = ws1.cell(row=r_idx, column=1, value=k)
        c2 = ws1.cell(row=r_idx, column=2, value=v)
        c1.border = thin_border
        c2.border = thin_border
        if r_idx == 4:
            c1.fill = header_fill
            c2.fill = header_fill
            c1.font = header_font
            c2.font = header_font
        else:
            c1.font = bold_font
            c2.font = regular_font

    # Per-class metrics table
    ws1["D4"] = "Class Label"
    ws1["E4"] = "Precision (%)"
    ws1["F4"] = "Recall (%)"
    ws1["G4"] = "F1-Score (%)"
    ws1["H4"] = "Support"
    for col_i in range(4, 9):
        cell = ws1.cell(row=4, column=col_i)
        cell.fill = header_fill
        cell.font = header_font
        cell.border = thin_border

    for idx, item in enumerate(results["metrics"]["per_class"], start=5):
        vals = [item["class"], item["precision"], item["recall"], item["f1_score"], item["support"]]
        for offset, val in enumerate(vals):
            cell = ws1.cell(row=idx, column=4 + offset, value=val)
            cell.font = regular_font
            cell.border = thin_border

    # Sheet 2: Confusion Matrix & Feature Importance
    ws2 = wb.create_sheet("Confusion Matrix & Features")
    ws2["A1"] = "CONFUSION MATRIX (ROWS = ACTUAL, COLS = PREDICTED)"
    ws2["A1"].font = title_font

    classes = results["metrics"]["class_names"]
    cm = results["metrics"]["confusion_matrix"]

    ws2.cell(row=3, column=1, value="Actual \ Predicted").fill = header_fill
    ws2.cell(row=3, column=1).font = header_font
    for c_i, cname in enumerate(classes, start=2):
        cell = ws2.cell(row=3, column=c_i, value=cname)
        cell.fill = header_fill
        cell.font = header_font
        cell.border = thin_border

    for r_i, cname in enumerate(classes, start=4):
        lbl_cell = ws2.cell(row=r_i, column=1, value=cname)
        lbl_cell.fill = sub_fill
        lbl_cell.font = bold_font
        lbl_cell.border = thin_border
        for c_i, val in enumerate(cm[r_i - 4], start=2):
            v_cell = ws2.cell(row=r_i, column=c_i, value=val)
            v_cell.font = regular_font
            v_cell.border = thin_border

    start_feat_row = len(classes) + 6
    ws2.cell(row=start_feat_row, column=1, value="FEATURE IMPORTANCE RANKING").font = title_font
    ws2.cell(row=start_feat_row + 1, column=1, value="Feature Name").fill = header_fill
    ws2.cell(row=start_feat_row + 1, column=1).font = header_font
    ws2.cell(row=start_feat_row + 1, column=2, value="Importance (%)").fill = header_fill
    ws2.cell(row=start_feat_row + 1, column=2).font = header_font

    for idx, f_item in enumerate(results["feature_importances"], start=start_feat_row + 2):
        c1 = ws2.cell(row=idx, column=1, value=f_item["feature"])
        c2 = ws2.cell(row=idx, column=2, value=f_item["importance"])
        c1.font = regular_font
        c2.font = regular_font
        c1.border = thin_border
        c2.border = thin_border

    # Sheet 3: Test Set Predictions
    ws3 = wb.create_sheet("Test Predictions")
    preds = results["sample_predictions"]
    if preds:
        headers = list(preds[0].keys())
        for c_i, h in enumerate(headers, start=1):
            cell = ws3.cell(row=1, column=c_i, value=h.upper())
            cell.fill = header_fill
            cell.font = header_font
            cell.border = thin_border
        for r_i, row_dict in enumerate(preds, start=2):
            for c_i, h in enumerate(headers, start=1):
                cell = ws3.cell(row=r_i, column=c_i, value=row_dict[h])
                cell.font = regular_font
                cell.border = thin_border

    for ws in [ws1, ws2, ws3]:
        for col in ws.columns:
            max_len = max((len(str(cell.value or "")) for cell in col), default=12)
            ws.column_dimensions[get_column_letter(col[0].column)].width = min(max_len + 4, 36)

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf
