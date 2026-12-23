# Breast Cancer Prediction

## Overview

Breast Cancer Prediction is a Machine Learning web application developed using Python and Streamlit. The application allows users to upload a breast cancer dataset, perform Exploratory Data Analysis (EDA), train and compare multiple machine learning models, and predict whether a tumor is Benign or Malignant.

The project uses the Wisconsin Diagnostic Breast Cancer dataset (569 records) with 8 mean-value tumor measurements as input features.

## Features

- Upload breast cancer dataset in CSV format
- Perform Exploratory Data Analysis (EDA)
- Correlation Heatmap Visualization
- Pair Plot Analysis
- Distribution Analysis
- Train a selected model and view accuracy, precision, recall, F1 and a confusion matrix
- Compare all six models side by side, sorted by recall
- Single Patient Prediction
- Batch Prediction for Entire Dataset
- Download Prediction Results as CSV

## Dataset and Method

- **Data:** 569 records, 8 input features (`radius_mean`, `texture_mean`, `perimeter_mean`, `area_mean`, `smoothness_mean`, `compactness_mean`, `concavity_mean`, `concave points_mean`) and the `diagnosis` label (Benign or Malignant)
- **Train/test split:** stratified 80/20 (455 training and 114 test cases), `random_state=42`
- **Preprocessing:** label encoding of the diagnosis, and `StandardScaler` fitted on the training data only, to prevent data leakage
- **Evaluation:** accuracy, precision, recall, F1 and confusion matrix on the 114 held-out test cases

## Results

Results on the 114-case test set (72 benign, 42 malignant):

| Model | Accuracy | Precision | Recall | F1 | Missed malignant |
|---|---|---|---|---|---|
| SVM | 0.9649 | 0.9524 | 0.9524 | 0.9524 | 2 |
| XGBoost | 0.9474 | 0.9286 | 0.9286 | 0.9286 | 3 |
| Logistic Regression | 0.9386 | 0.9070 | 0.9286 | 0.9176 | 3 |
| KNN | 0.9386 | 0.9268 | 0.9048 | 0.9157 | 4 |
| Decision Tree | 0.9035 | 0.8605 | 0.8810 | 0.8706 | 5 |
| Random Forest | 0.9123 | 0.9000 | 0.8571 | 0.8780 | 6 |

"Missed malignant" is the number of malignant tumors predicted as benign (false negatives), the costliest error in this setting. The table is sorted by recall.

**Best model:** SVM, with 96.49% accuracy and 95.24% recall. It found 40 of 42 malignant tumors.

**Limitations:** these figures come from a single train/test split with default hyperparameters, so differences of one or two cases between models are within noise. Cross-validation would give a more reliable ranking. This is a learning project, not a clinical tool.

![Model comparison](screenshots/comparison.png.png)

![SVM confusion matrix](screenshots/confusion_matrix.png.png)

## Technologies Used

### Programming Language
- Python

### Machine Learning
- Scikit-learn
- XGBoost

### Data Analysis
- Pandas
- NumPy

### Data Visualization
- Matplotlib
- Seaborn

### Web Framework
- Streamlit

## Machine Learning Models Used

- Support Vector Machine (SVM)
- Random Forest Classifier
- Logistic Regression
- K-Nearest Neighbors (KNN)
- XGBoost Classifier
- Decision Tree Classifier

## Project Structure

```text
Breast-Cancer-Prediction/
│
├── app.py
├── requirements.txt
├── README.md
├── batch_predictions.csv
│
└── screenshots/
    ├── home.png
    ├── upload.png
    ├── eda.png
    ├── comparison.png
    ├── confusion_matrix.png
    └── prediction.png
```

## Installation

Clone the repository:

```bash
git clone https://github.com/lakshmansundarm/breast-cancer-prediction.git
```

Navigate to project folder:

```bash
cd breast-cancer-prediction
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

## How to Use

1. Open the **Upload & EDA** tab, upload the CSV and click **View EDA**.
2. Open the **Train Model** tab, choose a model and click **Train Model**, or click **Compare all models**.
3. Use **Single Prediction** to enter measurements for one patient.
4. Use **Batch Prediction** to predict for the whole dataset and download the results.

## Screenshots

### Home Page

![Home Page](screenshots/home.png)

### Upload and Dataset Preview

![Upload](screenshots/upload.png.png)

### Exploratory Data Analysis (EDA)

![EDA](screenshots/eda.png)

### Prediction Result

![Prediction](screenshots/prediction.png)

## Learning Outcomes

- Machine Learning Classification
- Data Preprocessing and Data Leakage Prevention
- Exploratory Data Analysis
- Model Evaluation (precision, recall, F1, confusion matrix)
- Streamlit Web Application Development
- Data Visualization
- Python Programming

## Future Enhancements

- Add 5-fold cross-validation and hyperparameter tuning
- Add ROC Curve Analysis
- Use all 30 dataset features and compare with the 8-feature model
- Deploy application on Streamlit Cloud
- Support additional datasets

## Author

**Lakshmi Narayana M**

- GitHub: https://github.com/lakshmansundarm
- Email: lakshmansundarm@gmail.com

---
⭐ If you found this project useful, please consider giving it a star.
