"""
Example Training Script with MLflow Tracking

This script demonstrates how to train models with MLflow experiment tracking.
Use this as a template for your training pipeline.
"""

from src.model import OffensiveLanguageDetector
from src.mlflow_tracker import setup_mlflow_tracking
from src.utils import load_dataset, split_data, print_metrics
import numpy as np


def train_and_track_model(
    model_type: str,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    run_name: str
) -> None:
    """
    Train a model and track results with MLflow.
    
    Args:
        model_type: Type of model to train
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
        run_name: Name for the MLflow run
    """
    
    # Create detector with MLflow tracking enabled
    detector = OffensiveLanguageDetector(model_type=model_type, use_mlflow=True)
    
    # Train with MLflow tracking
    train_metrics = detector.train(
        X_train, y_train,
        run_name=run_name,
        log_model=True
    )
    
    print(f"\nTraining Metrics for {model_type}:")
    print_metrics(train_metrics)
    
    # Evaluate on test set
    eval_metrics = detector.evaluate(X_test, y_test)
    
    print(f"\nEvaluation Metrics for {model_type}:")
    print_metrics(eval_metrics)
    
    # End MLflow run
    detector.end_mlflow_run()
    
    # Save model
    model_path = f'models/detector_{model_type}.pkl'
    detector.save(model_path)
    print(f"\nModel saved to: {model_path}")


def compare_models_with_tracking(
    models_to_train: list,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray
) -> None:
    """
    Train and compare multiple models with MLflow tracking.
    
    Args:
        models_to_train: List of model types to compare
        X_train: Training features
        y_train: Training labels
        X_test: Test features
        y_test: Test labels
    """
    
    print(f"Training {len(models_to_train)} models with MLflow tracking...\n")
    
    for model_type in models_to_train:
        try:
            run_name = f'{model_type}_comparison'
            print(f"\n{'='*50}")
            print(f"Training: {model_type}")
            print(f"{'='*50}")
            
            train_and_track_model(
                model_type,
                X_train, y_train,
                X_test, y_test,
                run_name
            )
        except Exception as e:
            print(f"Error training {model_type}: {e}")
            continue


if __name__ == '__main__':
    """
    Example usage:
    
    1. Load your data:
    X_train, X_test, y_train, y_test = load_and_prepare_data()
    
    2. Train single model with tracking:
    train_and_track_model(
        'naive_bayes',
        X_train, y_train,
        X_test, y_test,
        'naive_bayes_baseline'
    )
    
    3. Compare multiple models:
    models = ['naive_bayes', 'svm', 'logistic_regression', 'random_forest']
    compare_models_with_tracking(
        models,
        X_train, y_train,
        X_test, y_test
    )
    
    4. View results in MLflow UI:
    - Start MLflow server: mlflow server
    - Open http://localhost:5000
    """
    
    print("This is an example training script.")
    print("See docstrings for usage instructions.")
    print("\nTo use MLflow UI:")
    print("1. Run in terminal: mlflow server")
    print("2. Open http://localhost:5000 in your browser")
