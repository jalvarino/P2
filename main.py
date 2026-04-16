import pandas as pd
import numpy as np
import time

from sklearn.model_selection import train_test_split, GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


RANDOM_STATE = 42


# -------------------------------------------------
# Paso 6 – Función de carga y preparación
# -------------------------------------------------
def load_and_prepare_data(train_path, test_path):
    cols_to_drop = [
        "LONGITUDE", "LATITUDE", "SPACEID",
        "RELATIVEPOSITION", "USERID", "PHONEID", "TIMESTAMP"
    ]

    train_df = pd.read_csv(train_path).drop(columns=cols_to_drop)
    test_df = pd.read_csv(test_path).drop(columns=cols_to_drop)

    X_train = train_df.filter(regex="^WAP")
    y_train = train_df["FLOOR"]

    X_test = test_df.filter(regex="^WAP")
    y_test = test_df["FLOOR"]

    X_train[X_train == 100] = -100
    X_test[X_test == 100] = -100

    return X_train, X_test, y_train, y_test


# -------------------------------------------------
# Paso 4 – Optimización de modelos
# -------------------------------------------------
def train_and_optimize_models(X, y):
    models = {}

    # ----- KNN -----
    knn = KNeighborsClassifier()
    knn_params = {
        "n_neighbors": [3, 5, 7],
        "weights": ["uniform", "distance"],
        "metric": ["euclidean", "manhattan"]
    }
    models["KNN"] = GridSearchCV(knn, knn_params, cv=5, scoring="f1_macro")
    models["KNN"].fit(X, y)

    # ----- Gaussian NB -----
    models["GaussianNB"] = GaussianNB()

    # ----- Logistic Regression -----
    logreg_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000))
    ])
    logreg_params = {"clf__C": [0.1, 1, 10]}
    models["LogisticRegression"] = GridSearchCV(
        logreg_pipeline, logreg_params, cv=5, scoring="f1_macro"
    )
    models["LogisticRegression"].fit(X, y)

    # ----- Decision Tree -----
    dt = DecisionTreeClassifier(random_state=RANDOM_STATE)
    dt_params = {"max_depth": [None, 10, 20], "criterion": ["gini", "entropy"]}
    models["DecisionTree"] = GridSearchCV(dt, dt_params, cv=5, scoring="f1_macro")
    models["DecisionTree"].fit(X, y)

    # ----- SVM -----
    svm_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(probability=True))
    ])
    svm_params = {
        "clf__C": np.logspace(-2, 2, 5),
        "clf__kernel": ["rbf"],
        "clf__gamma": ["scale", "auto"]
    }
    models["SVM"] = RandomizedSearchCV(
        svm_pipeline, svm_params, n_iter=10, cv=5,
        scoring="f1_macro", random_state=RANDOM_STATE
    )
    models["SVM"].fit(X, y)

    # ----- Random Forest -----
    rf = RandomForestClassifier(random_state=RANDOM_STATE)
    rf_params = {
        "n_estimators": [100, 200],
        "max_depth": [None, 20],
        "max_features": ["sqrt"]
    }
    models["RandomForest"] = GridSearchCV(rf, rf_params, cv=5, scoring="f1_macro")
    models["RandomForest"].fit(X, y)

    return models


# -------------------------------------------------
# Paso 7 – Evaluación final
# -------------------------------------------------
def evaluate_models(models, X_train, y_train, X_test, y_test):
    results = []

    for name, model in models.items():
        clf = model.best_estimator_ if hasattr(model, "best_estimator_") else model

        start = time.time()
        clf.fit(X_train, y_train)
        train_time = time.time() - start

        start = time.time()
        preds = clf.predict(X_test)
        probs = clf.predict_proba(X_test) if hasattr(clf, "predict_proba") else None
        test_time = time.time() - start

        auc = roc_auc_score(
            y_test, probs, multi_class="ovr", average="macro"
        ) if probs is not None else np.nan

        results.append({
            "Modelo": name,
            "Accuracy": accuracy_score(y_test, preds),
            "Precision_macro": precision_score(y_test, preds, average="macro"),
            "Recall_macro": recall_score(y_test, preds, average="macro"),
            "F1_macro": f1_score(y_test, preds, average="macro"),
            "AUC_macro": auc,
            "Train_time_s": train_time,
            "Test_time_s": test_time
        })

    return pd.DataFrame(results)


# -------------------------------------------------
# MAIN
# -------------------------------------------------
if __name__ == "__main__":
    print("Cargando datos...")
    X_train, X_test, y_train, y_test = load_and_prepare_data(
        "datasets/UJIIndoorLoc/trainingData.csv",
        "datasets/UJIIndoorLoc/validationData.csv"
    )

    print("Entrenando y optimizando modelos...")
    models = train_and_optimize_models(X_train, y_train)

    print("Evaluación final en conjunto de prueba...")
    results_df = evaluate_models(models, X_train, y_train, X_test, y_test)

    print("\nResultados finales:\n")
    print(results_df)

    results_df.to_csv("outputs/results_final.csv", index=False)
    print("\nResultados guardados en outputs/results_final.csv")