from flask import Flask, render_template, request
import pandas as pd
import pickle
import json

app = Flask(__name__)

# Load trained model
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

# Load input schema
with open("schema.json", "r") as f:
    schema = json.load(f)


@app.route("/")
def home():
    return render_template("index.html", schema=schema)


@app.route("/predict", methods=["POST"])
def predict():
    input_data = {}

    for field in schema:
        name = field["name"]
        value = request.form.get(name, "").strip()

        if value == "":
            value = field["default"]

        if field["type"] == "number":
            input_data[name] = float(value)
        else:
            input_data[name] = str(value)

    input_df = pd.DataFrame(
        [input_data],
        columns=[field["name"] for field in schema]
    )

    prediction = model.predict(input_df)[0]

    if int(prediction) == 1:
        result = "Booking is likely to be CANCELLED"
        status = "cancelled"
    else:
        result = "Booking is likely to be NOT CANCELLED"
        status = "confirmed"

    probability = None
    if hasattr(model, "predict_proba"):
        probability = round(
            float(model.predict_proba(input_df)[0][1]) * 100, 2
        )

    return render_template(
        "index.html",
        schema=schema,
        prediction=result,
        status=status,
        probability=probability,
        submitted=input_data
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)