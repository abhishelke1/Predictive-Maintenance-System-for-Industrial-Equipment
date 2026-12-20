# 🏭 Real-Time Predictive Maintenance System (IIoT)

![Python](https://img.shields.io/badge/Python-3.9%2B-blue)
![Machine Learning](https://img.shields.io/badge/XGBoost-Regression-orange)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-green)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red)

> **An End-to-End Industrial IoT solution that predicts equipment failure before it happens.**

---

## 📖 Project Overview
In industrial manufacturing, unexpected equipment failure costs millions in downtime. This project simulates a **Smart Factory** environment where sensor data is analyzed in real-time to predict the **Remaining Useful Life (RUL)** of jet engines.

Using the **NASA CMAPSS Turbofan Dataset**, I built a full-stack AI application that:
1.  **Streams** live sensor data (Temperature, Pressure, Vibration).
2.  **Processes** it using an **XGBoost** regression model.
3.  **Serves** predictions via a **FastAPI** microservice.
4.  **Visualizes** asset health on a live **Streamlit Dashboard**.

### 🎯 Key Features
* **Predictive Analytics:** Accurately forecasts engine failure (RUL) using historical sensor patterns.
* **Real-Time Simulation:** Mimics live IoT data streaming row-by-row.
* **Microservice Architecture:** Decoupled Model API (FastAPI) from the User Interface (Streamlit).
* **Condition Monitoring:** Visual alerts when assets cross critical safety thresholds (RUL < 30 cycles).

---

## 📸 Dashboard Preview
![Dashboard Screenshot](dashboard_screenshot.png)

---

## 🛠️ Tech Stack
* **Language:** Python
* **Machine Learning:** XGBoost, Scikit-Learn, Pandas, NumPy
* **Backend API:** FastAPI, Uvicorn, Pydantic
* **Frontend Dashboard:** Streamlit, Plotly (Interactive Charts)
* **Data Source:** NASA CMAPSS Jet Engine Data Set

---

## 📂 Project Structure
```bash
├── 1_data_prep.py          # Cleans raw NASA data & calculates RUL targets
├── 2_train_model.py        # Trains XGBoost model & handles Feature Engineering
├── 3_api.py                # FastAPI backend (The "Brain")
├── 4_dashboard.py          # Streamlit frontend (The "Control Center")
├── rul_model.pkl           # Saved AI Model (Artifact)
├── processed_train_data.csv # Cleaned dataset used for simulation
├── train_FD001.txt         # Raw NASA dataset
└── requirements.txt        # Dependencies

```

---

## 🚀 How to Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/abhishelke1/Predictive-Maintenance-System-for-Industrial-Equipment.git
cd Predictive-Maintenance-System-for-Industrial-Equipment
```

### 2. Install the dependencies

Run the commands from the repository root in a Python virtual environment. The data preparation script imports Matplotlib. The training script and dashboard use the pandas 2.x `fillna(method=...)` API.

```bash
python -m pip install -r requirements.txt matplotlib "pandas>=2,<3"
```

### 3. Build the local model

These commands read the included `train_FD001.txt` dataset and replace `processed_train_data.csv` and `rul_model.pkl`. Training locally creates a model with your installed XGBoost version.

```bash
python 1_data_prep.py
python 2_train_model.py
```

### 4. Start the API

```bash
python -m uvicorn 3_api:app --host 127.0.0.1 --port 8000
```

Open [the API home page](http://127.0.0.1:8000/). Look for `Predictive Maintenance API is Online!` and leave this terminal running.

### 5. Run the simulation

Open a second terminal in the same directory and activate the same virtual environment.

```bash
python -m streamlit run 4_dashboard.py
```

Open the URL printed by Streamlit and select **Start Live Simulation** in the sidebar. The dashboard replays engine 2 and sends sensor readings to `http://127.0.0.1:8000/predict`. If the chart stays empty, confirm that the API is running on port 8000.

---

## 🧠 Model Performance

* **Algorithm:** XGBoost Regressor
* **Feature Engineering:** Rolling Means (Window=5), Standard Deviation smoothing.
* **Evaluation Metric:** RMSE (Root Mean Squared Error).
* **Result:** The model successfully identifies degradation trends ~50 cycles before critical failure.

---

## 👨‍💻 Author

**Abhishek Shelke**

* **Role:** Information Technology Student 
* **Focus:** AI, Data Science, and IoT Automation
* **LinkedIn:** [Abhishek Shelke](https://linkedin.com/in/abhishek-shelke-7b2830287)
* **Portfolio:** [Abhishek Shelke Portfolio](https://abhishelke1.github.io/Portfolio-BY-Abhishek-Shelke)

---
