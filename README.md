# Urdu Offensive Language Detector

A machine learning project to detect offensive language in Urdu text.

## Project Structure

```
urdu_offensive_language_detector/
├── data/                          # Dataset storage
│   ├── raw/                       # Original, unprocessed data
│   ├── processed/                 # Cleaned and preprocessed data
│   └── README.md                  # Data documentation
├── src/                           # Source code
│   ├── __init__.py
│   ├── data_preprocessing.py      # Text cleaning and preprocessing
│   ├── feature_engineering.py     # Feature extraction and vectorization
│   ├── model.py                   # Model training and evaluation
│   ├── utils.py                   # Helper functions
│   ├── mlflow_tracker.py          # MLflow experiment tracking
│   └── example_training.py        # Example training script
├── models/                        # Trained model artifacts
│   └── README.md                  # Model versioning information
├── notebooks/                     # Jupyter notebooks
│   ├── 01_exploratory_analysis.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_model_training.ipynb
│   └── README.md
├── tests/                         # Unit tests
│   ├── __init__.py
│   └── test_preprocessing.py
├── config/                        # Configuration files
│   └── config.py
├── requirements.txt               # Python dependencies
├── .gitignore                     # Git ignore rules
├── MLFLOW_SETUP.md                # MLflow setup and usage guide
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

## Notebooks

Use Jupyter notebooks in the `notebooks/` folder to explore data and develop models:
- `01_exploratory_analysis.ipynb` - Dataset exploration and statistics
- `02_data_preprocessing.ipynb` - Text cleaning and feature engineering
- `03_model_training.ipynb` - Model training and evaluation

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

See `MLFLOW_SETUP.md` for detailed MLflow setup and usage instructions.

## Usage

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

### Making Predictions

```python
from src.model import OffensiveLanguageDetector

detector = OffensiveLanguageDetector()
detector.load('models/detector_v1.pkl')
prediction = detector.predict("Urdu text here")
print(prediction)  # Returns: {'label': 'offensive/non-offensive', 'confidence': score}
```

### Comparing Multiple Models

```python
from src.example_training import compare_models_with_tracking

models = ['naive_bayes', 'svm', 'logistic_regression', 'random_forest']
compare_models_with_tracking(models, X_train, y_train, X_test, y_test)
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

## Documentation

- `MLFLOW_SETUP.md` - Complete MLflow setup and usage guide
- `data/README.md` - Data format and preparation
- `models/README.md` - Model versioning and management
- `notebooks/README.md` - Notebook guidelines

## Contributors

- Ammara Asif
- Talha Mudassar
