# MLflow Setup Guide

This guide explains how to use MLflow for experiment tracking in the Urdu Offensive Language Detector project.

### 1. Start MLflow Server (Recommended for UI)

```bash
# Start MLflow tracking server (runs on http://localhost:5000)
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns

# In another terminal, navigate to http://localhost:5000 to view the UI
```

### 2. Track Your First Experiment

```python
from src.model import OffensiveLanguageDetector
from src.data_preprocessing import TextPreprocessor
from src.feature_engineering import FeatureExtractor

# Create model with MLflow tracking enabled
detector = OffensiveLanguageDetector(model_type='naive_bayes', use_mlflow=True)

# Train model (automatically logs to MLflow)
metrics = detector.train(
    X_train, y_train,
    run_name='naive_bayes_baseline',
    log_model=True
)

# Evaluate model
eval_metrics = detector.evaluate(X_test, y_test)

# End the MLflow run
detector.end_mlflow_run()
```

## Advanced Usage

### Log Custom Parameters

```python
from src.mlflow_tracker import MLflowTracker

tracker = MLflowTracker()
tracker.start_run(run_name='custom_experiment')

# Log parameters
tracker.log_params({
    'model_type': 'svm',
    'kernel': 'rbf',
    'C': 1.0,
    'max_features': 5000
})

# Log metrics
tracker.log_metrics({
    'accuracy': 0.92,
    'precision': 0.89,
    'recall': 0.94,
    'f1_score': 0.91
})

# Log artifacts (files, plots, etc.)
tracker.log_artifact('path/to/model.pkl')
tracker.log_artifact('path/to/confusion_matrix.png')

tracker.end_run()
```

### Log Multiple Models

```python
models = ['naive_bayes', 'svm', 'random_forest']

for model_type in models:
    detector = OffensiveLanguageDetector(model_type=model_type)
    
    metrics = detector.train(
        X_train, y_train,
        run_name=f'{model_type}_comparison'
    )
    
    detector.evaluate(X_test, y_test)
    detector.end_mlflow_run()
```

## Configuration

Edit `config/config.py` to customize MLflow behavior:

```python
# Enable/disable MLflow
MLFLOW_ENABLED = True

# MLflow tracking server URI
MLFLOW_TRACKING_URI = 'http://localhost:5000'
# For local file-based tracking, use:
# MLFLOW_TRACKING_URI = 'file:./mlruns'

# Experiment name
MLFLOW_EXPERIMENT_NAME = 'urdu-offensive-language-detection'

# Run name prefix
MLFLOW_RUN_NAME_PREFIX = 'run'
```

## MLflow UI Features

Once the MLflow server is running at `http://localhost:5000`, you can:

1. **View Experiments**: See all experiment runs
2. **Compare Runs**: Side-by-side comparison of different model runs
3. **View Metrics**: Track metrics over time
4. **Download Artifacts**: Access logged files and models
5. **Search Runs**: Filter runs by parameters or metrics

## Environment Variables

You can override MLflow settings using environment variables:

```bash
# Set custom MLflow URI
export MLFLOW_TRACKING_URI=http://your-mlflow-server:5000

# Run your training script
python notebooks/03_model_training.ipynb
```

## Best Practices

1. **Organize by Experiment**: Use meaningful experiment names
2. **Tag Runs**: Add tags to identify run characteristics
3. **Document Changes**: Use run names to document modifications
4. **Version Models**: Save best models for later comparison
5. **Log Everything**: Include hyperparameters, data info, and system details

## Troubleshooting

### MLflow Server Won't Start
```bash
# Check if port 5000 is in use
netstat -an | grep 5000

# Use a different port
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns -p 5001
```

### Connection Refused
```bash
# Make sure MLflow server is running in another terminal
mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlruns

# Check if MLFLOW_TRACKING_URI is correct in config.py
```

### Models Not Logged
```python
# Make sure use_mlflow=True when creating detector
detector = OffensiveLanguageDetector(use_mlflow=True)

# Make sure log_model=True when training
detector.train(X_train, y_train, log_model=True)
```

## Useful Commands

```bash
# View experiments
mlflow experiments list

# View runs for an experiment
mlflow runs list --experiment-name 'urdu-offensive-language-detection'

# Export run data
mlflow runs export --run-id <run-id> --output-dir ./run_exports

# Delete experiment
mlflow experiments delete --experiment-name 'old-experiment'
```

## Resources

- [MLflow Official Documentation](https://mlflow.org/docs/latest/)
- [MLflow GitHub Repository](https://github.com/mlflow/mlflow)
- [MLflow Best Practices](https://mlflow.org/docs/latest/best-practices.html)
