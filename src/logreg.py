import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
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

    mlflow.set_experiment("Logistic Regression")

    with mlflow.start_run(run_name="confusion_mat"):

        print("Loading data...")
        X_text, y = load_data()

        print("Loading TF-IDF vectorizer...")
        tfidf = joblib.load("./models/tfidf_vectorizer.pkl")

        print("Transforming text...")
        X = tfidf.transform(X_text)

        print("Splitting dataset...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.3,
            stratify=y,
            random_state=42
        )

        # Hyperparameter tuning
        param_grid = {
            "solver": ["saga"],
            "penalty": ["elasticnet"],
            "C": [0.1, 1, 10],
            "l1_ratio": [0.1, 0.5, 0.9],
            "class_weight": ["balanced"],
            "max_iter": [3000]
        }

        log_reg = LogisticRegression()

        print("Running GridSearchCV...")
        grid = GridSearchCV(
            estimator=log_reg,
            param_grid=param_grid,
            scoring="f1",
            cv=5,
            n_jobs=-1,
            verbose=2
        )

        grid.fit(X_train, y_train)

        print("Best parameters:", grid.best_params_)
        best_model = grid.best_estimator_

        # Evaluation
        y_pred = best_model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)

        print("Accuracy:", acc)
        print("F1 Score:", f1)
        print(report)

        # Confusion Matrix
        cm = confusion_matrix(y_test, y_pred)

        plt.figure(figsize=(6, 5))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Reds",
            xticklabels=["Negative", "Positive"],
            yticklabels=["Negative", "Positive"]
        )
        plt.title("Logistic Regression Confusion Matrix (TF-IDF)")
        plt.xlabel("Predicted")
        plt.ylabel("True")

        cm_path = "confusion_matrix_logreg.png"
        plt.savefig(cm_path, bbox_inches="tight")
        plt.show()

        # MLflow tracking
        mlflow.log_params(grid.best_params_)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1_score", f1)

        # Log confusion matrix image
        mlflow.log_artifact(cm_path)

        # Log model
        mlflow.sklearn.log_model(
            best_model,
            name="logreg_model",
            input_example=X_test[:1]
        )

        print("Model saved in MLflow.")

        # Save model locally
        joblib.dump(best_model, "./models/logistic_regression.pkl")
        print("Saved → models/logistic_regression.pkl")


if __name__ == "__main__":
    main()
