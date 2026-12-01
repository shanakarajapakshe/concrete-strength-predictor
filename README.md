# 🏗️ Concrete Compressive Strength Predictor

A Machine Learning web application built for Civil Engineering that predicts the **Compressive Strength (MPa)** of concrete based on mix proportions.

---

## 📌 Project Overview

This project uses a **Random Forest Regressor** to predict concrete compressive strength from 8 input features. Evaluation holds out entire mix recipes across all curing ages.

| Item | Detail |
|------|--------|
| Domain | Civil Engineering / Machine Learning |
| Model | Random Forest Regressor |
| Dataset | 1,030 original lab records, 1,005 after removing exact duplicates |
| Held-out R² | 0.887 |
| Held-out RMSE | 6.00 MPa |
| Framework | Python, Scikit-learn, Streamlit |

---

## 📁 Project Structure

```
ConcreteML/
├── app.py                        # Streamlit web application
├── concrete_strength_predictor.py # CLI-based predictor script
├── validation.py                  # Shared mix-recipe train/test split
├── local_strength.py              # Local model and grouped evaluation
├── local_mix_data.csv             # Local mix designs and reported strength
├── rda_local_reference.csv        # Sri Lankan RDA w/c-strength reference
├── office_cube_data.csv           # Clean batch means from office cube tests
├── prepare_office_data.py         # Reproducible office-workbook extractor
├── concrete_data.csv             # Original lab dataset (1,030 records)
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
├── validation.py
├── local_strength.py
├── local_mix_data.csv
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
| R² Score | 0.8866 |
| RMSE | 6.00 MPa |
| Train / Test Split | 80% / 20% of mix recipes |
| Training / Test Rows | 800 / 205 |
| Number of Trees | 200 |

The bundled CSV contains the original lab records documented in `dataset/Sample/Concrete_Readme.txt`. The previous CSV also included a second set of rows with small changes to the original ingredient and strength values. Exact duplicate rows are removed before splitting. All rows with the same seven ingredient quantities are assigned together, regardless of curing age. These scores describe the bundled lab data. Performance on local mixes requires a separate test with measured strengths.

### Local mix model

The default **CSEC site-cube model** is fitted to an office dataset provided by
**Civil and Structural Engineering Consultancy (CSEC)**: 194 batch/age records
representing 574 individual cube measurements. It uses
design grade, actual age, cement content and water/cement ratio. Five-fold DTF
group holdout gives 5.50 MPa MAE overall (C40 4.73, C60 3.31, C70 6.76 MPa).
Run `python prepare_office_data.py` to rebuild the clean CSV without modifying
the source workbook.

In Streamlit, select **Sri Lanka local model** and enter the specified design grade, cement type, silica fume, mix quantities, and test age. The available design grades are C30, C35, C40, C50, and C70, with 7-day and 28-day results. The model combines a regularized local mix fit with a conservative grade-and-age estimate. The blend reduces overfitting to individual projects while still using the mix quantities, the international baseline, and the RDA local water/cement reference.

`local_mix_data.csv` contains 70 reported strengths for 35 recipes from `dataset/concretedatasets/Concrete mix design summary.pdf`. Each entry records its PDF page and recipe row, counted from the first row below the headers. Repeated entries were removed using the recipe quantities, cement type, admixture names, age, and strength. The source's total admixture mass is used as the Superplasticizer input. Unlisted slag and blank fly ash or silica fume quantities are entered as zero. Binder-to-water ratio uses the listed cement, slag, fly ash, silica fume, and water masses. The cube-testing workbook lacks complete recipe quantities that can be linked to its test results.

| Held-out evaluation | International model MAE | Sri Lanka local model MAE |
|---|---:|---:|
| All grades - one full recipe at a time | 11.24 MPa | 5.46 MPa |
| All grades - one full project at a time | 11.24 MPa | 6.29 MPa |
| C70 - one full recipe at a time | 31.33 MPa | 7.83 MPa |
| C70 - one full project at a time | 31.33 MPa | 10.05 MPa |

Both curing ages stay in the held-out group. Ridge regularization is selected using grouped validation within each training fold. The deployed prediction is 25% detailed local mix fit and 75% grade-and-age estimate, selected to reduce project-specific overfitting. These tests use the same small local dataset that informed model development. The app fits on all available local records, and independent local batches are needed to establish performance on future mixes.

The local model also uses the Sri Lankan Road Development Authority's published
7-day and 28-day water/cement-strength curves as a calibration feature. The 22
published table points are retained in `rda_local_reference.csv`. They are not
treated as complete mix-design rows because the publication does not provide all
eight ingredient quantities required by the base model.

Run `python local_strength.py` from the project directory to reproduce the comparison.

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
