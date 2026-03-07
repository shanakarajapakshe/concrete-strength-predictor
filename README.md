<<<<<<< HEAD
# 🏗️ Concrete Compressive Strength Predictor

A Machine Learning web application built for Civil Engineering that predicts the **Compressive Strength (MPa)** of concrete based on mix proportions.

---

## 📌 Project Overview

This project uses a **Random Forest Regressor** to predict concrete compressive strength from 8 input features. The model achieves **~97% accuracy (R²)** on the test dataset.

| Item | Detail |
|------|--------|
| Domain | Civil Engineering / Machine Learning |
| Model | Random Forest Regressor |
| Dataset | 2060 samples (merged from 2 sources) |
| Accuracy | ~96.92% R² Score |
| RMSE | ~2.91 MPa |
| Framework | Python, Scikit-learn, Streamlit |

---

## 📁 Project Structure

```
ConcreteML/
├── app.py                        # Streamlit web application
├── concrete_strength_predictor.py # CLI-based predictor script
├── concrete_data.csv             # Dataset (2060 samples)
├── requirements.txt              # Python dependencies
└── README.md                     # This file
```

---

## 📊 Dataset Features

| Feature | Unit | Description |
|---------|------|-------------|
| Cement | kg/m³ | Main binding material |
| Blast Furnace Slag | kg/m³ | Industrial byproduct additive |
| Fly Ash | kg/m³ | Ash from coal combustion |
| Water | kg/m³ | Water content |
| Superplasticizer | kg/m³ | Chemical admixture |
| Coarse Aggregate | kg/m³ | Gravel / crushed stone |
| Fine Aggregate | kg/m³ | Sand (වැලි) |
| Age | days | Curing age (e.g. 7, 14, 28) |
| **Strength** | **MPa** | **Target variable (output)** |

---

## ⚙️ Installation

### Prerequisites
- Python 3.10 or higher
- pip

### Step 1 — Clone or Download the project

Place all files in one folder:
```
ConcreteML/
├── app.py
├── concrete_data.csv
└── requirements.txt
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

Or manually:
```bash
pip install pandas numpy scikit-learn matplotlib streamlit
```

---

## 🚀 Running the App

### Option 1 — Streamlit Web App (Recommended)

```bash
streamlit run app.py
```

Then open your browser at: `http://localhost:8501`

### Option 2 — Command Line Script

```bash
python concrete_strength_predictor.py
```

Follow the prompts to enter mix proportions and get predictions.

---

## 🧪 Sample Mix Inputs

| Mix | Cement | Slag | Fly Ash | Water | SP | CA | FA | Age | Expected Grade |
|-----|--------|------|---------|-------|----|-----|-----|-----|----------------|
| Normal | 350 | 0 | 0 | 175 | 0 | 1050 | 800 | 28 | M25 |
| High Strength | 500 | 100 | 50 | 160 | 8 | 1000 | 750 | 90 | M40+ |
| Low Strength | 200 | 0 | 100 | 210 | 0 | 950 | 850 | 7 | M15 |

> SP = Superplasticizer, CA = Coarse Aggregate, FA = Fine Aggregate

---

## 📈 Model Performance

| Metric | Value |
|--------|-------|
| R² Score | 0.9692 (96.92%) |
| MSE | 8.47 |
| RMSE | 2.91 MPa |
| Train / Test Split | 80% / 20% |
| Number of Trees | 200 |

---

## 🏷️ Concrete Grade Classification

| Predicted Strength | Grade | Classification |
|--------------------|-------|----------------|
| < 20 MPa | M15 or below | Low Strength |
| 20 – 30 MPa | M20 – M25 | Normal Strength |
| 30 – 40 MPa | M30 – M35 | Medium Strength |
| 40 – 60 MPa | M40 – M55 | High Strength |
| > 60 MPa | M60+ | Very High Strength |

---

## 🌐 Deployment (Streamlit Cloud)

1. Push all files to a **public GitHub repository**
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Sign in with GitHub
4. Select your repository and set **Main file** to `app.py`
5. Click **Deploy**

Your app will be live at:
```
https://<your-app-name>.streamlit.app
```

---

## 🛠️ Tech Stack

| Library | Version | Purpose |
|---------|---------|---------|
| Python | 3.12 | Programming language |
| pandas | 2.x | Data manipulation |
| numpy | 2.x | Numerical computing |
| scikit-learn | 1.8 | Machine learning |
| matplotlib | 3.x | Data visualization |
| streamlit | latest | Web application framework |

---

## 📝 License

This project is for educational and research purposes in Civil Engineering.

---

*Built with ❤️ for Civil Engineering ML Research*
=======
# concrete-strength-predictor
🏗️ ML-powered web app to predict Concrete Compressive Strength using Random Forest Regressor | 96.92% R² accuracy | Built with Python, Scikit-learn &amp; Streamlit
>>>>>>> ad2e5b05b527f25cdc3687e870722d81f333d9db
