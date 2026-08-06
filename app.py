from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

try:
    model = joblib.load("models/loan_model.pkl")
except FileNotFoundError:
    model = None

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return render_template("index.html", prediction="Please train the model first by running python train_model.py")

    income = float(request.form["income"])
    loanamount = float(request.form["loanamount"])

    data = np.array([[1, 1, 0, 0, 0, income, 0, loanamount, 360, 1, 2]])

    prediction = model.predict(data)

    if prediction[0] == 1:
        result = "Loan Approved"
    else:
        result = "Loan Rejected"

    return render_template("index.html", prediction=result)

if __name__ == "__main__":
    app.run(debug=True)