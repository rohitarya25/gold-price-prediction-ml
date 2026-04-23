# 🟡 Gold Price Prediction using Machine Learning

This project predicts gold prices using historical data and a **Random Forest Regressor**.
It demonstrates a complete machine learning workflow including **data analysis, visualization, time-based splitting, model training, and evaluation**.

---

## 📌 Project Overview

* 📊 Perform exploratory data analysis (EDA)
* 🔍 Analyze feature correlations
* ⏳ Apply **time-based train-test split** (important for time series data)
* 🤖 Train a **Random Forest Regression model**
* 📈 Evaluate model performance using R² score
* 📷 Generate and save visualizations

---

## 🧠 Why Time-Based Splitting?

Unlike random splitting, this project uses **chronological splitting** to simulate real-world prediction:

* Past data → training
* Future data → testing

This avoids **data leakage** and improves model reliability.

---

## 📂 Project Structure

```
gold_price/
│── data/
│   └── gld_price_data.csv
│── outputs/
│   ├── correlation_heatmap.png
│   ├── gld_distribution.png
│   └── actual_vs_predicted.png
│── gold_price_prediction.py
│── gold_price_prediction.ipynb
│── requirements.txt
│── .gitignore
│── README.md
```

---

## 📊 Visualizations

### 🔹 Correlation Heatmap

Shows relationships between features and gold price.

![Correlation Heatmap](outputs/correlation_heatmap.png)

---

### 🔹 GLD Price Distribution

Displays how gold prices are distributed.

![GLD Distribution](outputs/gld_distribution.png)

---

### 🔹 Actual vs Predicted Prices

Compares model predictions with real values.

![Prediction](outputs/actual_vs_predicted.png)

---

## ⚙️ Model Details

* **Algorithm:** Random Forest Regressor
* **Library:** `scikit-learn`
* **Train/Test Split:** 80% / 20% (time-based)

---

## 📈 Evaluation Metric

* **R² Score (Coefficient of Determination)**
  Measures how well predictions match actual values.

---

## 🚀 How to Run

### 1. Clone the repository

```
git clone <your-repo-link>
cd gold_price
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

### 3. Run the script

```
python gold_price_prediction.py
```

---

## 📦 Requirements

```
pandas
numpy
matplotlib
seaborn
scikit-learn
```

---

## 💡 Key Highlights

* ✔️ Proper handling of time-series data
* ✔️ Clean and modular Python script
* ✔️ Visual outputs saved automatically
* ✔️ Beginner-friendly and reproducible

---

## 📌 Future Improvements

* Hyperparameter tuning
* Use advanced models (XGBoost, LSTM)
* Add feature engineering
* Deploy as a web app

---

## 👨‍💻 Author

**Rohit Arya**
Machine Learning Enthusiast 

---

## ⭐ If you found this useful

Give this repo a ⭐ on GitHub!
