import pandas as pd
import joblib
import mlflow
import mlflow.sklearn

from sklearn.svm import LinearSVC
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import accuracy_score, f1_score, classification_report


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
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    #hyperparameter tuning
    param_grid = {
        "C": [0.01, 0.1, 0.5, 1, 3, 10, 20, 30],
        "class_weight": ["balanced"],
        "loss": ["hinge", "squared_hinge"],
        "max_iter": [3000, 5000]
    }

    svm = LinearSVC(dual=False)

    grid = GridSearchCV(
        svm,
        param_grid,
        scoring="f1",
        cv=10,
        n_jobs=1,
        verbose=2
    )

    mlflow.set_experiment("Linear SVM")

    with mlflow.start_run(run_name="run2"):
        print("Training Linear SVM...")
        grid.fit(X_train, y_train)

        best_model = grid.best_estimator_

        y_pred = best_model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)

        mlflow.log_params(grid.best_params_)
        mlflow.log_metric("accuracy", acc)
        mlflow.log_metric("f1", f1)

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
