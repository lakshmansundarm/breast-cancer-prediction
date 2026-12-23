import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix)
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from xgboost import XGBClassifier
from sklearn.tree import DecisionTreeClassifier


def load_data(file_path):
    data = pd.read_csv(file_path)
    data = data.drop(columns=['Unnamed: 32'], errors='ignore')
    columns_to_use = [
        'diagnosis', 'radius_mean', 'texture_mean', 'perimeter_mean',
        'area_mean', 'smoothness_mean', 'compactness_mean',
        'concavity_mean', 'concave points_mean'
    ]
    return data[columns_to_use]


def correlation_heatmap(data):
    numeric_data = data.select_dtypes(include=[np.number])
    corr = numeric_data.corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap='coolwarm', ax=ax)
    ax.set_title("Correlation Heatmap")
    return fig


def eda(data):
    st.subheader("Exploratory Data Analysis (EDA)")
    st.write("### Summary Statistics")
    st.write(data.describe())
    st.write("### Correlation Heatmap")
    st.pyplot(correlation_heatmap(data))

    st.write("### Pair Plot")
    pair_plot = sns.pairplot(data, hue='diagnosis', diag_kind='kde')
    st.pyplot(pair_plot)

    st.write("### Distribution Plots")
    for column in data.columns:
        if column != 'diagnosis':
            fig, ax = plt.subplots()
            sns.histplot(data[column], kde=True, ax=ax)
            ax.set_title(f"Distribution of {column}")
            st.pyplot(fig)


def get_models():
    return {
        "SVM": SVC(probability=True, random_state=42),
        "Random Forest": RandomForestClassifier(random_state=42),
        "Logistic Regression": LogisticRegression(),
        "KNN": KNeighborsClassifier(),
        "XGBoost": XGBClassifier(eval_metric='logloss', random_state=42),
        "Decision Tree": DecisionTreeClassifier(random_state=42),
    }


def split_and_scale(data):
    X = data.drop(columns=['diagnosis'])
    y = LabelEncoder().fit_transform(data['diagnosis'])  # B=0, M=1
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)   # fit on training data only
    X_test = scaler.transform(X_test)
    return scaler, X_train, X_test, y_train, y_test


def evaluate(y_test, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
    return {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1": f1_score(y_test, y_pred),
        "tn": tn, "fp": fp, "fn": fn, "tp": tp,
    }


def train_models(data, selected_model):
    scaler, X_train, X_test, y_train, y_test = split_and_scale(data)
    model = get_models()[selected_model]
    model.fit(X_train, y_train)
    metrics = evaluate(y_test, model.predict(X_test))
    return scaler, model, metrics, X_train, y_train


def compare_models(data):
    scaler, X_train, X_test, y_train, y_test = split_and_scale(data)
    rows = []
    for name, model in get_models().items():
        model.fit(X_train, y_train)
        m = evaluate(y_test, model.predict(X_test))
        rows.append({
            "Model": name,
            "Accuracy": m["Accuracy"],
            "Precision": m["Precision"],
            "Recall": m["Recall"],
            "F1": m["F1"],
            "Missed malignant": m["fn"],
        })
    return (pd.DataFrame(rows).round(4)
              .sort_values(["Recall", "Accuracy"], ascending=False)
              .reset_index(drop=True))


st.title("🔬 Breast Cancer Diagnosis & Prediction")
st.markdown("Upload your breast cancer report in CSV format or enter data manually to predict the diagnosis.")

tab1, tab2, tab3, tab4 = st.tabs(["Upload & EDA", "Train Model", "Single Prediction", "Batch Prediction"])

with tab1:
    uploaded_file = st.file_uploader("Upload CSV File", type=["csv"])
    data_loaded = False
    if uploaded_file:
        data = load_data(uploaded_file)
        st.write("Uploaded Dataset Preview:")
        st.write(data.head())
        st.write(f"Rows: {data.shape[0]}, Columns: {data.shape[1]}")
        data_loaded = True
        if st.button("View EDA"):
            eda(data)

with tab2:
    if data_loaded:
        selected_model = st.selectbox(
            "Select Model for Training",
            ["SVM", "Random Forest", "Logistic Regression", "KNN", "XGBoost", "Decision Tree"])

        if st.button("Train Model"):
            scaler, best_model, m, X_train, y_train = train_models(data, selected_model)
            st.session_state.best_model = best_model
            st.session_state.scaler = scaler
            st.session_state.X_train = X_train
            st.session_state.y_train = y_train
            st.success(
                f"Model {selected_model} trained with accuracy {m['Accuracy'] * 100:.2f}%, "
                f"recall {m['Recall'] * 100:.2f}%")

            st.write("### Test-set results (20% hold-out)")
            st.write(f"Precision: {m['Precision'] * 100:.2f}%   |   F1: {m['F1'] * 100:.2f}%")
            cm = pd.DataFrame(
                [[m["tn"], m["fp"]], [m["fn"], m["tp"]]],
                index=["Actual Benign", "Actual Malignant"],
                columns=["Predicted Benign", "Predicted Malignant"])
            st.write(cm)
            st.caption(f"Missed malignant tumors (false negatives): {m['fn']}")

        st.markdown("---")
        if st.button("Compare all models"):
            st.write("### Model comparison (sorted by recall)")
            st.dataframe(compare_models(data))
            st.caption("Recall = share of malignant tumors correctly found. "
                       "'Missed malignant' = false negatives on the test set.")

with tab3:
    if 'best_model' in st.session_state:
        st.subheader("Single Entry Prediction")
        feature_columns = [
            'radius_mean', 'texture_mean', 'perimeter_mean',
            'area_mean', 'smoothness_mean', 'compactness_mean',
            'concavity_mean', 'concave points_mean'
        ]
        input_features = []
        with st.form("manual_input_form"):
            for feature in feature_columns:
                value = st.number_input(f"{feature}", value=0.0)
                input_features.append(value)
            predict_button = st.form_submit_button("Predict Diagnosis")

        if predict_button:
            scaled_input = st.session_state.scaler.transform([input_features])
            prediction = st.session_state.best_model.predict(scaled_input)
            diagnosis = "Malignant" if prediction[0] == 1 else "Benign"
            st.success(f"Predicted Diagnosis: {diagnosis}")

with tab4:
    if 'best_model' in st.session_state:
        st.subheader("Batch Prediction")
        if st.button("Predict for Full Dataset"):
            predict_data = st.session_state.scaler.transform(data.drop(columns=['diagnosis']))
            batch_predictions = st.session_state.best_model.predict(predict_data)
            data['Prediction'] = ['Malignant' if p == 1 else 'Benign' for p in batch_predictions]
            st.write("### Predictions for Full Dataset")
            st.write(data)
            csv = data.to_csv(index=False).encode('utf-8')
            st.download_button("Download Predictions", data=csv,
                               file_name="batch_predictions.csv", mime='text/csv')
