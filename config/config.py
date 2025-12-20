import os
from pathlib import Path

# ==================== Paths ====================
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
MODELS_DIR = PROJECT_ROOT / 'models'
NOTEBOOKS_DIR = PROJECT_ROOT / 'notebooks'

# Create directories if they don't exist
for dir_path in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# ==================== Data Configuration ====================
# Data loading and preprocessing parameters
TRAIN_TEST_SPLIT = 0.8  # 80% training, 20% testing
RANDOM_STATE = 42
MIN_TEXT_LENGTH = 3  # Minimum characters in a text sample

# ==================== Feature Engineering ====================
# Feature extraction parameters
FEATURE_METHOD = 'tfidf'  # Options: 'tfidf', 'count', 'embedding'
MAX_FEATURES = 5000  # Maximum number of features for vectorization
NGRAM_RANGE = (1, 2)  # Unigrams and bigrams
MIN_DF = 2  # Minimum document frequency
MAX_DF = 0.95  # Maximum document frequency


# ==================== Training Configuration ====================
# Training parameters
BATCH_SIZE = 32
EPOCHS = 10
LEARNING_RATE = 0.001
VALIDATION_SPLIT = 0.2

# ==================== Evaluation Configuration ====================
# Evaluation metrics and thresholds
CONFIDENCE_THRESHOLD = 0.5  # Threshold for classification decision
EVAL_METRICS = ['accuracy', 'precision', 'recall', 'f1_score']

# ==================== Logging ====================
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# ==================== MLflow Configuration ====================
# MLflow experiment tracking
MLFLOW_ENABLED = True
MLFLOW_TRACKING_URI = os.getenv('MLFLOW_TRACKING_URI', 'http://localhost:5000')
MLFLOW_EXPERIMENT_NAME = 'urdu-offensive-language-detection'
MLFLOW_RUN_NAME_PREFIX = 'run'

# MLflow directory (for local file-based tracking)
MLFLOW_DIR = PROJECT_ROOT / 'mlruns'
MLFLOW_DIR.mkdir(parents=True, exist_ok=True)

# ==================== Environment ====================
DEBUG = os.getenv('DEBUG', 'False').lower() == 'true'
