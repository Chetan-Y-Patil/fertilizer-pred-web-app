import json
import os
from typing import Dict, Any

from flask import Flask, render_template, request, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash
import numpy as np
import pickle
try:
    import joblib  # fallback loader for sklearn artifacts
except Exception:  # pragma: no cover
    joblib = None


APP_SECRET = os.environ.get("APP_SECRET", "dev-secret-change-me")
USERS_FILE = "users.json"
MODEL_FILE = "fertilizer_model.pkl"
ENCODER_FILE = "label_encoder.pkl"


def create_app() -> Flask:
    app = Flask(__name__)
    app.secret_key = APP_SECRET

    # Preload model and encoder
    app.config["MODEL"], app.config["LABEL_ENCODER"] = _load_model_and_encoder()

    # Ensure users file exists
    _ensure_users_file()

    @app.route("/")
    def index():
        if _is_authenticated():
            return redirect(url_for("predict"))
        return redirect(url_for("login"))

    @app.route("/signup", methods=["GET", "POST"])
    def signup():
        if request.method == "POST":
            name = request.form.get("name", "").strip()
            mobile = request.form.get("mobile", "").strip()
            password = request.form.get("password", "")

            if not name or not mobile or not password:
                flash("Please fill all fields.", "danger")
                return render_template("signup.html")

            users = _read_users()
            if mobile in users:
                flash("Mobile number already registered. Please login.", "warning")
                return redirect(url_for("login"))

            users[mobile] = {
                "name": name,
                "password_hash": generate_password_hash(password),
            }
            _write_users(users)
            flash("Signup successful! Please login.", "success")
            return redirect(url_for("login"))

        return render_template("signup.html")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            mobile = request.form.get("mobile", "").strip()
            password = request.form.get("password", "")

            users = _read_users()
            user = users.get(mobile)
            if user and check_password_hash(user.get("password_hash", ""), password):
                session["mobile"] = mobile
                session["name"] = user.get("name")
                flash("Welcome back!", "success")
                return redirect(url_for("predict"))

            flash("Invalid mobile or password.", "danger")
            return render_template("login.html")

        if _is_authenticated():
            return redirect(url_for("predict"))
        return render_template("login.html")

    @app.route("/logout")
    def logout():
        session.clear()
        flash("Logged out successfully.", "info")
        return redirect(url_for("login"))

    @app.route("/predict", methods=["GET", "POST"])
    def predict():
        if not _is_authenticated():
            return redirect(url_for("login"))

        result = None
        tips: Dict[str, str] = {}
        fertilizer_image = None

        if request.method == "POST":
            try:
                soil_color = request.form.get("soil_color")
                nitrogen = float(request.form.get("nitrogen", 0))
                phosphorus = float(request.form.get("phosphorus", 0))
                potassium = float(request.form.get("potassium", 0))
                ph_value = float(request.form.get("ph", 0))
                rainfall = float(request.form.get("rainfall", 0))
                temperature = float(request.form.get("temperature", 0))
                crop = request.form.get("crop")

                if None in [soil_color, crop]:
                    raise ValueError("Missing categorical inputs")

                # Map categorical inputs to numeric codes (assumed training encodings)
                soil_color_map = {"Dark Brown": 0, "Black": 1, "Red": 2}
                crop_map = {
                    "Wheat": 0,
                    "Sugarcane": 1,
                    "Urad": 2,
                    "Jowar": 3,
                    "Groundnut": 4,
                    "Tur": 5,
                    "Cotton": 6,
                }

                soil_color_code = soil_color_map.get(soil_color)
                crop_code = crop_map.get(crop)
                if soil_color_code is None or crop_code is None:
                    raise ValueError("Invalid categorical choice")

                features = np.array([
                    soil_color_code,
                    nitrogen,
                    phosphorus,
                    potassium,
                    ph_value,
                    rainfall,
                    temperature,
                    crop_code,
                ], dtype=float).reshape(1, -1)

                model = app.config.get("MODEL")
                label_encoder = app.config.get("LABEL_ENCODER")
                if model is None or label_encoder is None:
                    raise RuntimeError("Model or label encoder not loaded.")

                y_pred_code = model.predict(features)
                # If model returns numeric codes
                try:
                    predicted_label = label_encoder.inverse_transform(y_pred_code)[0]
                except Exception:
                    # If model already returns label string
                    predicted_label = str(y_pred_code[0])

                result = predicted_label

                # Tips
                tips["soil_health"] = _soil_health_tip(ph_value)
                tips["weather_advice"] = _weather_advice(rainfall, temperature)

                # Determine image file
                fertilizer_image = _resolve_fertilizer_image(predicted_label)

            except Exception as exc:
                flash(f"Error while predicting: {exc}", "danger")

        return render_template(
            "predict.html",
            result=result,
            tips=tips,
            fertilizer_image=fertilizer_image,
            user_name=session.get("name"),
        )

    return app


def _is_authenticated() -> bool:
    return bool(session.get("mobile"))


def _ensure_users_file() -> None:
    if not os.path.exists(USERS_FILE):
        with open(USERS_FILE, "w", encoding="utf-8") as f:
            json.dump({}, f, indent=2)


def _read_users() -> Dict[str, Any]:
    try:
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            return json.load(f) or {}
    except Exception:
        return {}


def _write_users(users: Dict[str, Any]) -> None:
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2, ensure_ascii=False)


def _load_model_and_encoder():
    model = None
    label_encoder = None
    if os.path.exists(MODEL_FILE):
        try:
            with open(MODEL_FILE, "rb") as f:
                model = pickle.load(f)
        except Exception as exc:
            print(f"Failed to load model with pickle from {MODEL_FILE}: {exc}")
            if joblib is not None:
                try:
                    model = joblib.load(MODEL_FILE)
                    print("Model loaded via joblib fallback.")
                except Exception as exc2:
                    print(f"Failed to load model with joblib from {MODEL_FILE}: {exc2}")
                    model = None
            else:
                model = None
    if os.path.exists(ENCODER_FILE):
        try:
            with open(ENCODER_FILE, "rb") as f:
                label_encoder = pickle.load(f)
        except Exception as exc:
            print(f"Failed to load label encoder with pickle from {ENCODER_FILE}: {exc}")
            if joblib is not None:
                try:
                    label_encoder = joblib.load(ENCODER_FILE)
                    print("Label encoder loaded via joblib fallback.")
                except Exception as exc2:
                    print(f"Failed to load label encoder with joblib from {ENCODER_FILE}: {exc2}")
                    label_encoder = None
            else:
                label_encoder = None
    return model, label_encoder


def _soil_health_tip(ph_value: float) -> str:
    if ph_value < 6:
        return "Soil is acidic, consider lime treatment."
    if 6 <= ph_value <= 7.5:
        return "Soil is healthy for most crops."
    return "Soil is alkaline, consider gypsum treatment."


def _weather_advice(rainfall_mm: float, temperature_c: float) -> str:
    messages = []
    if rainfall_mm < 600:
        messages.append("Irrigation is recommended.")
    if temperature_c > 30:
        messages.append("Provide shade or irrigate in morning/evening.")
    return " ".join(messages) if messages else "Weather looks fine for now."


def _resolve_fertilizer_image(predicted_label: str) -> str:
    # Try to map label to image file name by slugifying
    safe_name = (
        predicted_label.lower().replace(" ", "_").replace("-", "_")
        if predicted_label
        else ""
    )
    candidates = [
        f"images/{safe_name}.png",
        f"images/{safe_name}.jpg",
        "images/fertilizer.jpg",
    ]
    for rel in candidates:
        abs_path = os.path.join("static", rel)
        if os.path.exists(abs_path):
            return rel
    return "images/fertilizer.jpg"


if __name__ == "__main__":
    app = create_app()
    app.run(host="0.0.0.0", port=5000, debug=True)


