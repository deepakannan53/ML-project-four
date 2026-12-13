import os
import io
import csv
from datetime import datetime
from flask import Flask, render_template, request, jsonify, send_file
from werkzeug.utils import secure_filename
from ml_engine import (
    DEFAULT_CSV,
    run_random_forest_pipeline,
    predict_single_instance,
    generate_excel_report,
)

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "data")
app.config["MAX_CONTENT_LENGTH"] = 50 * 1024 * 1024  # 50 MB max upload

# In-memory state for active dataset & trained model
STATE = {
    "csv_path": DEFAULT_CSV,
    "results": None,
}


def get_or_train_results(force=False, **kwargs):
    if STATE["results"] is None or force:
        STATE["results"] = run_random_forest_pipeline(csv_path=STATE["csv_path"], **kwargs)
    return STATE["results"]


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/state", methods=["GET"])
def api_state():
    res = get_or_train_results()
    clean_res = {k: v for k, v in res.items() if k != "_model_artifacts"}
    return jsonify(clean_res)


@app.route("/api/train", methods=["POST"])
def api_train():
    data = request.get_json(silent=True) or {}
    target_col = data.get("target_col", "Test Results")
    test_size = float(data.get("test_size", 0.2))
    n_estimators = int(data.get("n_estimators", 100))
    max_depth = int(data.get("max_depth", 12))
    random_state = int(data.get("random_state", 42))

    res = get_or_train_results(
        force=True,
        target_col=target_col,
        test_size=test_size,
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
    )
    clean_res = {k: v for k, v in res.items() if k != "_model_artifacts"}
    return jsonify(clean_res)


@app.route("/api/upload", methods=["POST"])
def api_upload():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    file = request.files["file"]
    if not file.filename or not file.filename.lower().endswith(".csv"):
        return jsonify({"error": "Please upload a valid Kaggle .csv file"}), 400

    filename = secure_filename(file.filename)
    save_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
    file.save(save_path)
    STATE["csv_path"] = save_path

    res = get_or_train_results(force=True)
    clean_res = {k: v for k, v in res.items() if k != "_model_artifacts"}
    return jsonify(clean_res)


@app.route("/api/predict", methods=["POST"])
def api_predict():
    res = get_or_train_results()
    payload = request.get_json(silent=True) or {}
    prediction_out = predict_single_instance(res["_model_artifacts"], payload)
    return jsonify(prediction_out)


@app.route("/download/excel")
def download_excel():
    res = get_or_train_results()
    buf = generate_excel_report(res)
    fname = f"RF_Classification_Report_{datetime.now().strftime('%Y%m%d_%H%M')}.xlsx"
    return send_file(
        buf,
        as_attachment=True,
        download_name=fname,
        mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    )


@app.route("/download/predictions_csv")
def download_predictions_csv():
    res = get_or_train_results()
    preds = res["sample_predictions"]
    si = io.StringIO()
    if preds:
        writer = csv.DictWriter(si, fieldnames=list(preds[0].keys()))
        writer.writeheader()
        writer.writerows(preds)
    mem = io.BytesIO(si.getvalue().encode("utf-8"))
    mem.seek(0)
    return send_file(
        mem,
        as_attachment=True,
        download_name="RF_Test_Predictions.csv",
        mimetype="text/csv",
    )


@app.route("/download/html_report")
def download_html_report():
    res = get_or_train_results()
    clean_res = {k: v for k, v in res.items() if k != "_model_artifacts"}
    html_str = render_template("report_export.html", r=clean_res, generated_at=datetime.now().strftime("%Y-%m-%d %H:%M"))
    mem = io.BytesIO(html_str.encode("utf-8"))
    mem.seek(0)
    return send_file(
        mem,
        as_attachment=True,
        download_name="RF_Executive_Report.html",
        mimetype="text/html",
    )


if __name__ == "__main__":
    print("Initializing Random Forest Classifier Engine...")
    get_or_train_results()
    app.run(host="127.0.0.1", port=5000, debug=False)
