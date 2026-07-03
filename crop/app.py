from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

# Load trained model
model = joblib.load("prakash.pkl")


@app.route("/", methods=["GET", "POST"])
def predict():
    predicted_price = None

    if request.method == "POST":
        try:
            N = float(request.form["N"])
            P = float(request.form["P"])
            K = float(request.form["K"])
            temperature = float(request.form["temperature"])
            humidity = float(request.form["humidity"])
            ph = float(request.form["ph"])
            rainfall = float(request.form["rainfall"])

            features = np.array([[N, P, K, temperature, humidity, ph, rainfall]])

            predicted_price = model.predict(features)[0]

        except Exception as e:
            predicted_price = f"Error: {e}"

    return render_template("forms.html", predicted_price=predicted_price)


if __name__ == "__main__":
    app.run(debug=True)