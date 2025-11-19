## Setup (One-time)

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Start MLflow server
mlflow server

# 3. Open browser to http://localhost:5000
```

## Basic Usage Pattern

```python
from src.model import OffensiveLanguageDetector

# Create model with MLflow enabled
detector = OffensiveLanguageDetector(use_mlflow=True)

# Train (automatically logs to MLflow)
detector.train(X_train, y_train, run_name='experiment_name')

# Evaluate (logs eval metrics)
detector.evaluate(X_test, y_test)

# Save model
detector.save('models/detector.pkl')

# End run
detector.end_mlflow_run()
```

## Advanced: Custom Logging

```python
from src.mlflow_tracker import MLflowTracker

tracker = MLflowTracker()
tracker.start_run(run_name='my_experiment')

# Log parameters
tracker.log_params({
    'param1': value1,
    'param2': value2
})

# Log metrics
tracker.log_metrics({
    'accuracy': 0.92,
    'f1': 0.89
})

# Log files
tracker.log_artifact('path/to/file.txt')

tracker.end_run()
```

## Compare Models

```python
from src.example_training import compare_models_with_tracking

models = ['naive_bayes', 'svm', 'logistic_regression']
compare_models_with_tracking(models, X_train, y_train, X_test, y_test)
```

## MLflow UI Features

- **Experiments**: View all experiment runs
- **Compare**: Side-by-side run comparison
- **Charts**: Visualize metrics over time
- **Artifacts**: Download logged files and models
- **Search**: Filter runs by parameters/metrics

## Configuration

Edit `config/config.py`:

```python
MLFLOW_ENABLED = True                  # Enable/disable MLflow
MLFLOW_TRACKING_URI = 'http://localhost:5000'  # Server address
MLFLOW_EXPERIMENT_NAME = 'my-experiment'  # Experiment name
```

## Common Commands

```bash
# List experiments
mlflow experiments list

# List runs for experiment
mlflow runs list --experiment-name 'urdu-offensive-language-detection'

# View specific run
mlflow runs show --run-id <run-id>

# Delete experiment
mlflow experiments delete --experiment-name 'old-experiment'
```

## Troubleshooting

| Problem | Solution |
|---------|----------|
| Port 5000 in use | `mlflow server -p 5001` |
| Connection refused | Ensure MLflow server is running |
| Models not logging | Add `log_model=True` to train() |
| MLflow disabled | Set `MLFLOW_ENABLED = True` in config.py |

## File Locations

- **Config**: `config/config.py`
- **Tracker**: `src/mlflow_tracker.py`
- **Model**: `src/model.py`
- **Examples**: `src/example_training.py`
- **Setup Guide**: `MLFLOW_SETUP.md`
- **Full Documentation**: `MLFLOW_SETUP.md`

## Environment Variables

```bash
export MLFLOW_TRACKING_URI=http://your-server:5000
export DEBUG=True
```

## API Reference

### MLflowTracker Methods

```python
tracker = MLflowTracker()

# Run management
tracker.start_run(run_name, tags)
tracker.end_run()

# Logging
tracker.log_params(dict)          # Log parameters
tracker.log_metrics(dict, step)   # Log metrics
tracker.log_artifact(path)        # Log file
tracker.log_model(model, name)    # Log scikit-learn model

# Info
tracker.get_experiment_info()     # Get experiment details
```

### OffensiveLanguageDetector with MLflow

```python
detector = OffensiveLanguageDetector(
    model_type='naive_bayes',  # Model type
    use_mlflow=True            # Enable MLflow
)

detector.train(
    X_train, y_train,
    run_name='name',           # MLflow run name
    log_model=True             # Save model
)

detector.evaluate(X_test, y_test)  # Log eval metrics
detector.end_mlflow_run()          # End run
```



# MLflow Integration Summary


### Train with Tracking
```python
from src.model import OffensiveLanguageDetector

detector = OffensiveLanguageDetector(use_mlflow=True)
detector.train(X_train, y_train, run_name='my_first_experiment')
detector.evaluate(X_test, y_test)
detector.end_mlflow_run()
```

### View Results
- Go to http://localhost:5000
- See all your experiments and runs
- Compare model performance
- Download models and artifacts

## Common Tasks

### Log Custom Metrics
```python
tracker = MLflowTracker()
tracker.start_run()
tracker.log_metrics({'custom_metric': 0.95})
tracker.end_run()
```

### Compare Models
See `src/example_training.py` for `compare_models_with_tracking()`

### Export Results
```bash
mlflow runs list --experiment-name 'urdu-offensive-language-detection'
mlflow runs export --run-id <run-id> --output-dir ./run_exports
```

## Environment Variables

```bash
# Override tracking URI
export MLFLOW_TRACKING_URI=http://your-server:5000

# Run training
python your_script.py
```