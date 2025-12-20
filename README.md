# Urdu Offensive Language Detector

A machine learning project to detect offensive language in Roman Urdu text.

## Project Structure

```
urdu_offensive_language_detector/
├── data/                          # Dataset storage
│   ├── raw/                       # Original, unprocessed data
│   ├── processed/                 # Cleaned and preprocessed data
├── src/                           # Source code
├── models/                        # Trained model artifacts
├── notebooks/                     # Jupyter notebooks
├── config/                        # Configuration files
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
└── README.md                      # This file
```


### Installation

1. Clone the repository:
```bash
git clone https://github.com/ammara-asif/urdu_offensive_language_detector.git
cd urdu_offensive_language_detector
```

2. Create a virtual environment:
```bash
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Data

- Raw Urdu text data in `data/raw/`
- Processed datasets will be saved in `data/processed/`

## Experiment Tracking with MLflow

Track experiments, compare models, and manage artifacts using MLflow:

```bash
# Start MLflow server
mlflow server

# Then open http://localhost:5000 in your browser
```

Train with automatic MLflow tracking:
```python
from src.model import OffensiveLanguageDetector

detector = OffensiveLanguageDetector(use_mlflow=True)
detector.train(X_train, y_train, run_name='my_experiment')
detector.evaluate(X_test, y_test)
detector.end_mlflow_run()
```

### Training a Model with MLflow

```python
from src.model import OffensiveLanguageDetector

# Create detector with MLflow tracking enabled
detector = OffensiveLanguageDetector(model_type='naive_bayes', use_mlflow=True)

# Train model (automatically logs metrics to MLflow)
metrics = detector.train(
    X_train, y_train,
    run_name='baseline_model',
    log_model=True
)

# Evaluate on test set
eval_metrics = detector.evaluate(X_test, y_test)

# Save model
detector.save('models/detector_v1.pkl')

# End MLflow run
detector.end_mlflow_run()
```

## Testing

Run tests:
```bash
pytest tests/
```

## Configuration

Edit `config/config.py` to adjust:
- Model hyperparameters
- Data paths
- Feature extraction settings
- Training parameters
- MLflow settings

Example MLflow configuration:
```python
# Enable MLflow tracking
MLFLOW_ENABLED = True

# MLflow tracking server
MLFLOW_TRACKING_URI = 'http://localhost:5000'

# Experiment name
MLFLOW_EXPERIMENT_NAME = 'urdu-offensive-language-detection'
```

## Contributors

- Ammara Asif
- Talha Mudassar
