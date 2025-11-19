"""
Utilities Module

Helper functions for:
- File I/O
- Data validation
- Logging
- Common utility functions
"""

import pandas as pd
from typing import Tuple, List
import logging


# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def load_dataset(csv_path: str) -> Tuple[List[str], List[int]]:
    """
    Load dataset from CSV file.
    
    Args:
        csv_path: Path to CSV file with columns: text, label
                 (0 for non-offensive, 1 for offensive)
        
    Returns:
        Tuple of (texts, labels)
    """
    try:
        df = pd.read_csv(csv_path)
        texts = df['text'].tolist()
        labels = df['label'].tolist()
        logger.info(f"Loaded {len(texts)} samples from {csv_path}")
        return texts, labels
    except FileNotFoundError:
        logger.error(f"File not found: {csv_path}")
        raise
    except KeyError as e:
        logger.error(f"Required column missing: {e}")
        raise


def save_dataset(texts: List[str], labels: List[int], csv_path: str) -> None:
    """
    Save dataset to CSV file.
    
    Args:
        texts: List of text samples
        labels: List of labels
        csv_path: Path to save CSV
    """
    df = pd.DataFrame({'text': texts, 'label': labels})
    df.to_csv(csv_path, index=False)
    logger.info(f"Saved {len(texts)} samples to {csv_path}")


def split_data(texts: List[str], labels: List[int], 
               train_ratio: float = 0.8) -> Tuple[List[str], List[str], List[int], List[int]]:
    """
    Split data into train and test sets.
    
    Args:
        texts: List of text samples
        labels: List of labels
        train_ratio: Proportion for training set
        
    Returns:
        Tuple of (X_train, X_test, y_train, y_test)
    """
    from sklearn.model_selection import train_test_split
    
    X_train, X_test, y_train, y_test = train_test_split(
        texts, labels, test_size=1-train_ratio, random_state=42, stratify=labels
    )
    logger.info(f"Split data: {len(X_train)} train, {len(X_test)} test")
    return X_train, X_test, y_train, y_test


def print_metrics(metrics: dict) -> None:
    """
    Print evaluation metrics in a formatted way.
    
    Args:
        metrics: Dictionary of metric names and values
    """
    print("\n" + "="*40)
    print("Model Metrics")
    print("="*40)
    for metric, value in metrics.items():
        print(f"{metric:.<20} {value:.4f}")
    print("="*40 + "\n")


def validate_data(texts: List[str], labels: List[int]) -> bool:
    """
    Validate that texts and labels are consistent.
    
    Args:
        texts: List of text samples
        labels: List of labels
        
    Returns:
        True if valid, raises ValueError otherwise
    """
    if len(texts) != len(labels):
        raise ValueError(f"Length mismatch: {len(texts)} texts vs {len(labels)} labels")
    
    if len(texts) == 0:
        raise ValueError("Empty dataset")
    
    # Check label values
    unique_labels = set(labels)
    if not unique_labels.issubset({0, 1}):
        raise ValueError(f"Invalid labels: {unique_labels}. Should be {{0, 1}}")
    
    logger.info(f"Data validation passed: {len(texts)} samples")
    return True
