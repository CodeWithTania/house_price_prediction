from flask import Flask, request
import numpy as np
import pandas as pd

from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVR

app = Flask(__name__)

# ---------------- DATASET ----------------
data = {
    "location": ["DHA", "Gulshan", "Bahria", "Johar", "ModelTown",
                 "DHA", "Gulshan", "Bahria", "Johar", "ModelTown"],
    "latitude": [24.8607, 24.9200, 33.5500, 24.9050, 31.5204,
                 24.8700, 24.9100, 33.5600, 24.9000, 31.5300],
    "longitude": [67.0011, 67.1000, 73.1200, 67.0800, 74.3587,
                  67.0100, 67.0900, 73.1300, 67.0700, 74.3600],
    "area": [1250, 900, 1800, 1200, 1600,
             1500, 1000, 2000, 1300, 1700],
    "bedrooms": [3, 2, 4, 3, 4,
                 3, 2, 5, 3, 4],
    "bathrooms": [3, 2, 4, 2, 3,
                  3, 2, 5, 3, 4],
    "price": [18500000, 9500000, 26000000, 14000000, 22000000,
              21000000, 11000000, 30000000, 16000000, 25000000]
}

df = pd.DataFrame(data)

# ---------------- ENCODE LOCATION ----------------
le = LabelEncoder()
df["location"] = le.fit_transform(df["location"])

# ---------------- FEATURES & TARGET ----------------
X = df[["location", "latitude", "longitude", "area", "bedrooms", "bathrooms"]]
y = df["price"]

# ---------------- SCALING ----------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ---------------- MODELS ----------------
lr = LinearRegression()
nb = GaussianNB()
svm = SVR(kernel="rbf")

lr.fit(X_scaled, y)
nb.fit(X_scaled, y)
svm.fit(X_scaled, y)

# ---------------- ROUTE ----------------
@app.route("/", methods=["GET", "POST"])
def home():
    lr_price = nb_price = svm_price = None

    if request.method == "POST":
        location = request.form["location"]
        latitude = float(request.form["latitude"])
        longitude = float(request.form["longitude"])
        area = int(request.form["area"])
        bedrooms = int(request.form["bedrooms"])
        bathrooms = int(request.form["bathrooms"])

        loc_encoded = le.transform([location])[0]

        house = np.array([[loc_encoded, latitude, longitude, area, bedrooms, bathrooms]])
        house_scaled = scaler.transform(house)

        lr_price = int(lr.predict(house_scaled)[0])
        nb_price = int(nb.predict(house_scaled)[0])
        svm_price = int(svm.predict(house_scaled)[0])

    return f"""
<!DOCTYPE html>
<html>
<head>
<title>House Price Prediction</title>
<style>
body {{
    font-family: Arial;
    background: linear-gradient(to right, #667eea, #764ba2);
}}
.container {{
    width: 430px;
    margin: 50px auto;
    background: white;
    padding: 20px;
    border-radius: 12px;
}}
input, select, button {{
    width: 100%;
    padding: 9px;
    margin-top: 8px;
}}
button {{
    background: #667eea;
    color: white;
    border: none;
    font-size: 16px;
}}
.result {{
    margin-top: 15px;
    background: #f2f2f2;
    padding: 10px;
    border-radius: 8px;
}}
</style>
</head>

<body>
<div class="container">
<h2>Pakistan House Price Prediction</h2>

<form method="POST">
<select name="location">
<option>DHA</option>
<option>Gulshan</option>
<option>Bahria</option>
<option>Johar</option>
<option>ModelTown</option>
</select>

<input type="number" step="any" name="latitude" placeholder="Latitude" required>
<input type="number" step="any" name="longitude" placeholder="Longitude" required>
<input type="number" name="area" placeholder="Area (sqft)" required>
<input type="number" name="bedrooms" placeholder="Bedrooms" required>
<input type="number" name="bathrooms" placeholder="Bathrooms" required>

<button type="submit">Predict Price</button>
</form>

{f"""
<div class='result'>
<b>Linear Regression:</b> PKR {lr_price}<br>
<b>Naive Bayes:</b> PKR {nb_price}<br>
<b>SVM:</b> PKR {svm_price}
</div>
""" if lr_price else ""}
</div>
</body>
</html>
"""

# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)
