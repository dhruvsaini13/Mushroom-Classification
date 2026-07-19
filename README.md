# CODTECH INTERNSHIP 2026
# Mushroom Classification

**Internship Project**  
**Intern ID:** CITS2751

## 📌 Overview
A binary classification project that predicts whether a mushroom is **edible** or **poisonous** based on its physical characteristics, using the UCI Mushroom Classification dataset.

## 📊 Dataset
- Source: [Mushroom Classification Dataset (Kaggle)](https://www.kaggle.com/datasets/uciml/mushroom-classification)
- 8,124 mushroom samples, 22 categorical features (odor, cap-color, gill-size, spore-print-color, etc.)
- Target: `class` — edible (`e`) or poisonous (`p`)

## 🛠️ Tech Stack
- Python, Pandas, NumPy
- Scikit-learn (Label Encoding, Logistic Regression, Decision Tree)
- Matplotlib, Seaborn (visualizations)

## 🔍 Approach
1. Loaded and inspected the dataset for missing/unknown values
2. Explored class balance and key features (e.g. `odor`) visually
3. Label-encoded all categorical features
4. Split data into train/test sets (80/20, stratified)
5. Trained two models for comparison: **Logistic Regression** and **Decision Tree**
6. Evaluated using Accuracy, Precision, Recall, and F1 Score
7. Analyzed feature importance from both models to identify which characteristics most strongly indicate a poisonous mushroom

## 📈 Results

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---|---|---|---|
| Logistic Regression | _add value_ | _add value_ | _add value_ | _add value_ |
| Decision Tree | _add value_ | _add value_ | _add value_ | _add value_ |

**Note:** In a real-world safety context, **recall on the "poisonous" class** matters most — a false negative (predicting an actually poisonous mushroom as edible) is far more dangerous than a false positive.

(See notebook for full classification reports and confusion matrices.)

## 🔑 Key Insight
Feature importance analysis showed that **odor** is by far the strongest predictor of edibility — mushrooms with certain odors (e.g. foul, fishy) are almost always poisonous, while odorless mushrooms are far more likely to be edible.

## 🚀 How to Run
1. Open `Mushroom_Classification.ipynb` in Google Colab
2. Upload your `kaggle.json` API key when prompted
3. Run all cells sequentially

## 📷 Visualizations Included
- Class distribution (edible vs poisonous)
- Odor vs edibility breakdown
- Confusion matrices for both models
- Feature importance (Decision Tree) and coefficient magnitudes (Logistic Regression)
- Decision tree structure (first 3 levels)

## 🙌 Acknowledgements
Dataset originally from the UCI Machine Learning Repository, sourced via Kaggle.
