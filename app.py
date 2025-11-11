from flask import Flask, render_template, request
import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.neural_network import MLPRegressor  # for BPN
from sklearn.metrics import mean_absolute_error
import joblib
import os

app = Flask(__name__)

# -------- Settings --------
DATA_PATH = "Dataset.txt"
MODEL_PATH = "rf_model.joblib"
SCALER_PATH = "scaler.joblib"
NUMERIC_COLS = ['cylinders','displacement','horsepower','weight','acceleration','model_year','origin']

# -------- Utility: train/load model --------
def gradient_descent_linear_regression(X, y, lr=0.01, epochs=1000):
    """Simple linear regression using gradient descent."""
    X = np.c_[np.ones(X.shape[0]), X]  # Add bias term
    m, n = X.shape
    theta = np.zeros(n)

    for _ in range(epochs):
        gradients = -(2/m) * X.T.dot(y - X.dot(theta))
        theta -= lr * gradients

    return theta

def predict_gradient_descent(X, theta):
    X = np.c_[np.ones(X.shape[0]), X]
    return X.dot(theta)

def train_and_save_model():
    df = pd.read_csv(DATA_PATH, delimiter=",")
    for c in NUMERIC_COLS + ['mpg']:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    df[NUMERIC_COLS + ['mpg']] = df[NUMERIC_COLS + ['mpg']].fillna(df[NUMERIC_COLS + ['mpg']].mean())

    X = df[NUMERIC_COLS]
    y = df['mpg']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.15, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    results = {}

    # -------- Random Forest (existing model) --------
    rf = RandomForestRegressor(n_estimators=100, random_state=42)
    rf.fit(X_train_scaled, y_train)
    rf_pred = rf.predict(X_test_scaled)
    results["Random Forest"] = mean_absolute_error(y_test, rf_pred)
    joblib.dump(rf, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)

    # -------- Gradient Descent Linear Regression --------
    theta = gradient_descent_linear_regression(X_train_scaled, y_train)
    gd_pred = predict_gradient_descent(X_test_scaled, theta)
    results["Gradient Descent"] = mean_absolute_error(y_test, gd_pred)

    # -------- Linear Regression --------
    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)
    lr_pred = lr.predict(X_test_scaled)
    results["Linear Regression"] = mean_absolute_error(y_test, lr_pred)

    # -------- Ridge Regression --------
    ridge = Ridge(alpha=1.0)
    ridge.fit(X_train_scaled, y_train)
    ridge_pred = ridge.predict(X_test_scaled)
    results["Ridge Regression"] = mean_absolute_error(y_test, ridge_pred)

    # -------- Decision Tree --------
    dt = DecisionTreeRegressor(random_state=42)
    dt.fit(X_train_scaled, y_train)
    dt_pred = dt.predict(X_test_scaled)
    results["Decision Tree"] = mean_absolute_error(y_test, dt_pred)

    # -------- AdaBoost --------
    ada = AdaBoostRegressor(n_estimators=100, random_state=42)
    ada.fit(X_train_scaled, y_train)
    ada_pred = ada.predict(X_test_scaled)
    results["AdaBoost"] = mean_absolute_error(y_test, ada_pred)

    # -------- Backpropagation Neural Network (BPN) --------
    bpn = MLPRegressor(hidden_layer_sizes=(10, 10), activation='relu', solver='adam', max_iter=1000, random_state=42)
    bpn.fit(X_train_scaled, y_train)
    bpn_pred = bpn.predict(X_test_scaled)
    results["BPN (Neural Network)"] = mean_absolute_error(y_test, bpn_pred)

    # Print model comparison
    print("\n----- Model Comparison (Mean Absolute Error) -----")
    for name, mae in results.items():
        print(f"{name}: {mae:.4f}")
    print("-------------------------------------------------\n")

    # ✅ Return comparison summary (including MAE of Random Forest)
    return {
        "comparison": results,
        "n_samples": len(df),
        "mae": results.get("Random Forest", None)
    }


def load_model_and_scaler():
    # Always retrain to show comparison summary
    stats = train_and_save_model()

    rf = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    return rf, scaler, stats


# -------- Load on startup --------
model, scaler, train_stats = load_model_and_scaler()


# -------- Flask routes --------
@app.route("/", methods=["GET"])
def index():
    # ✅ Correctly render the home page
    return render_template("index.html", stats=train_stats, result=None, input_vals=None, error=None)




@app.route("/predict", methods=["POST"])
def predict():
    try:
        vals = [float(request.form.get(col, "")) for col in NUMERIC_COLS]
    except ValueError:
        return render_template("index.html", result=None, error="Please enter valid numeric values.", input_vals=request.form)

    user_input = np.array([vals])
    user_input_scaled = scaler.transform(user_input)
    pred = model.predict(user_input_scaled)[0]
    pred_rounded = round(float(pred), 2)

    input_vals = dict(zip(NUMERIC_COLS, vals))
    return render_template("index.html", result=pred_rounded, input_vals=input_vals, stats=train_stats)

@app.route("/status")
def status():
    return {"status": "ok", "model_exists": os.path.exists(MODEL_PATH)}

if __name__ == "__main__":
    app.run(debug=True)
