import pandas as pd
import joblib
import mlflow
import mlflow.sklearn
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)


def load_data():
    df = pd.read_csv("./data/processed/clean_data.csv")
    df = df.dropna(subset=["text"])
    df["text"] = df["text"].astype(str)

    X = df["text"]
    y = df["label"]
    return X, y


def main():
    print("Loading data...")
    X, y = load_data()

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    # CountVectorizer
    vectorizer = CountVectorizer(
        max_features=3000,
        ngram_range=(1, 2),
        min_df=2
    )

    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)

    # Save vectorizer
    joblib.dump(vectorizer, "./models/count_vectorizer_nb.pkl")

    param_grid = {
        "alpha": [0.01, 0.1, 0.5, 1.0, 2.0]
    }

    nb = ComplementNB()

    grid = GridSearchCV(
        nb,
        param_grid,
        scoring="f1",
        cv=5,
        n_jobs=1
    )

    mlflow.set_experiment("Naive Bayes")

    with mlflow.start_run(run_name="CountVectorizer_ComplementNB_2"):
        print("Training Naive Bayes...")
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
            cmap="Greys",
            xticklabels=["Negative", "Positive"],
            yticklabels=["Negative", "Positive"]
        )
        plt.title("Complement Naive Bayes Confusion Matrix")
        plt.xlabel("Predicted")
        plt.ylabel("True")

        cm_path = "confusion_matrix_nb.png"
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
            name="naive_bayes_model",
            input_example=X_test[:1]
        )

        print("Best alpha:", grid.best_params_)
        print("Accuracy:", acc)
        print("F1:", f1)
        print(classification_report(y_test, y_pred))


if __name__ == "__main__":
    main()
