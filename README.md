# Machine Learning lifecycle Project
## Wine Quality Prediction

## Team
- **Markus Tiedemann**
- **Gloria Attiye**
- **Edobor Yemi Aisosa**

---

## Project Description
This project demonstrates the **complete machine learning lifecycle**, from **data exploration**
to **deployment**, applied to the **[Wine Quality Dataset](https://archive.ics.uci.edu/dataset/186/wine+quality)**.

The goal is to **predict the quality of wine** (on a scale from 3 to 9) based on its **physicochemical properties**
using data preprocessing, feature engineering and model evaluation techniques.

The complete workflow is organized into **four main notebooks** and an **API deployment script**,
each focusing on a specific stage of the lifecycle.

---

## Problem Definition
The problem addressed is a **supervised regression task:**
> Given the physicochemical characteristics of wine (e.g., acidity, alcohol, pH), 
predict its sensory quality score assigned by experts.

### Challenges:
- Handling **missing values** and **imbalanced quality distribution**.
- Identifying and mitigating **multicollinearity**.
- Designing a **robust preprocessing pipeline**.
- Selecting the **most effective model** through systematic comparison.

---

## Notebooks 

### 1-DataExploration.ipynb
This notebook focuses on **understanding the dataset** and building an analytical
foundation.
- Loaded and inspected **6,497 wine samples** (4,898 white and 1,599 red)
- Analyzed **missing values** (2,492 handled via median imputation)
- Explored **feature distributions**, correlations, and quality balance 
- Conducted **multicollinearity analysis** using VIF (all < 2.0)
- Identified **key features** affecting wine quality (e.g., volatile acidity, citric acid, alcohol)

### 2-ImplementationPipeline.ipynb
This notebook turns the EDA insights into a reproducible and automated ML pipeline.
- Built preprocessing steps:
  - Handling missing data and scaling
  - Encoding categorical variable (“type”: red/white)
  - Custom **feature engineering** (ratios and logarithmic transformations)
- Implemented a **sklearn pipeline** to prevent data leakage
- Validated pipeline structure using **train-test** splits

### 3-ModelSelection.ipynb
This notebook compares different regression models and tunes hyperparameters 
to find the best performer.
- Evaluated models:
  - **Ridge Regression** 
  - **Decision Tree**
  - **Random Forest**
  - **Gradient Boosting Regressor**
- Applied **GridSearchCV** for hyperparameter optimization
- Compared models using cross-validated **RMSE**, **MAE**, and **R²**
- Selected **Random Forest Regressor** as the final model

### 4-EvaluationAnalysis.ipynb
Here the chosen model is evaluated, interpreted, and validated in depth.
- Visualized **prediction accuracy** and **error distributions**
- Interpreted **feature importance** to understand drivers of wine quality 
- Reflected on **model strengths** and **weaknesses**
  - Strong predictive stability
  - Limited ability to capture extreme quality scores (data imbalance)

---

## Deployment
The trained model is deployed using **FastAPI** as a web-based prediction service.
- Accepts JSON input containing wine properties
- Applies identical feature engineering steps as in training
- Returns both the predicted quality score and a readable interpretation (“Low”, “Average”, “High” quality)

### Usage
```bash
  python -m uvicorn app:app --reload
```
Then navigate to: **http://127.0.0.1:8000/docs**
    
Example input for testing.
```json
{
  "fixed_acidity": 6.1,
  "volatile_acidity": 0.10,
  "citric_acid": 0.58,
  "residual_sugar": 0.9,
  "chlorides": 0.020,
  "free_sulfur_dioxide": 52.0,
  "total_sulfur_dioxide": 120.0,
  "density": 0.9880,
  "pH": 3.24,
  "sulphates": 1.20,
  "alcohol": 14.8,
  "type": "white"
}
```
Example Output
```json
{
  "predicted_quality": 6.8,
  "interpretation": "High quality wine"
}
```

---

## Project Structure
```
├── 1-DataExploration.ipynb
├── 2-ImplementationPipeline.ipynb
├── 3-ModelSelection.ipynb
├── 4-EvaluationAnalysis.ipynb
├── app.py
├── data
│   ├── artifacts
│   │   ├── baseline_best_model.joblib
│   │   ├── final_best_model.joblib
│   │   └── preprocessor.joblib
│   │
│   ├── derived
│   │    ├── cleaned_winequality.csv
│   │    ├── derived_winequality.csv
│   │    └── feature_engineered_winequality.csv
│   │
│   ├── raw
│   │    ├── winequality.names
│   │    ├── winequality-red.csv
│   │    └── winequality-white.csv
│   │
│   └── results
│       ├── baseline_results.json
│       └── tuned_results.json
│
├── README.md
└── requirements.txt
```

---