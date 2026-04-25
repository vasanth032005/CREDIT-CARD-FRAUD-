from flask import Flask, render_template, request
import sys
import os


# Fix import path
sys.path.append(os.path.abspath("../src"))

from predict import predict_fraud

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    amount = float(request.form["amount"])
    time = request.form["time"]
    location = request.form["location"]

    pred, prob = predict_fraud(amount, time, location)

    if pred == 1:
        result = "🚨 Fraud Detected"
        status = "fraud"
    else:
        result = "✅ Safe Transaction"
        status = "safe"

    return render_template(
        "index.html",
        prediction_text=result,
        probability=round(prob, 4),
        status=status
    )
if __name__ == "__main__":
    print("Starting Flask app...")   # debug line
    app.run(debug=True)