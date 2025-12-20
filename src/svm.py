import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


def load_data():
    df = pd.read_csv("./data/processed/clean_data.csv")
    print("missing text: ", df[df['text'].isna()])
    df = df.dropna(subset=['text'])
    df['text'] = df['text'].fillna("").astype(str)

    X = df["text"]
    y = df["label"]
    return X, y


def main():
    print("Loading data...")
    X_text, y = load_data()

    print("Loading TF-IDF vectorizer...")
    tfidf = joblib.load("./models/tfidf_vectorizer.pkl")

    print("Transforming text...")
    X = tfidf.transform(X_text)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.3,
        stratify=y,
        random_state=42
    )

    # Hyperparameter tuning
    param_grid = {
    "C": [0.1, 1, 10],          
    "loss": ["squared_hinge"],  
    "class_weight": ["balanced"],
    "max_iter": [5000]
}

    svm = LinearSVC(dual=False)

    grid = GridSearchCV(
        svm,
        param_grid,
        scoring="f1",
        cv=5,
        n_jobs=1,
        verbose=2
    )

    mlflow.set_experiment("Linear SVM")

    with mlflow.start_run(run_name="conf_mat"):
        print("Training Linear SVM...")
        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_

        y_pred = best_model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Purples",
            xticklabels=["Negative", "Positive"],
            yticklabels=["Negative", "Positive"]
        )
        plt.title("Linear SVM Confusion Matrix (TF-IDF)")
        plt.xlabel("Predicted")
        plt.ylabel("True")

        cm_path = "confusion_matrix_linear_svm.png"
        plt.savefig(cm_path, bbox_inches="tight")
        plt.show()

        # MLflow logging
        mlflow.log_params(grid.best_params_)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1", f1)

        # Log confusion matrix image
        mlflow.log_artifact(cm_path)

        # Log model
        mlflow.sklearn.log_model(
            best_model,
            name="linear_svm_model",
            input_example=X_test[:1]
        )

        print("Best params:", grid.best_params_)
        print("Accuracy:", acc)
        print("F1:", f1)
        print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()
