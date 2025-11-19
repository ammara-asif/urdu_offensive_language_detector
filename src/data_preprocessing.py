"""
Data Preprocessing Module

Handles text cleaning, normalization, and preparation for model training.
Tasks include:
- Removing special characters and numbers
- Lowercasing text
- Removing stopwords
- Tokenization
- Lemmatization/Stemming (if applicable for Urdu)
"""

import re
from typing import List, Tuple


class TextPreprocessor:
    """Handles text preprocessing for Urdu text."""
    
    def __init__(self):
        """Initialize the preprocessor."""
        # Add stopwords, language-specific rules, etc.
        pass
    
    def clean_text(self, text: str) -> str:
        """
        Clean and normalize text.
        
        Args:
            text: Raw text string
            
        Returns:
            Cleaned text string
        """
        # TODO: Implement text cleaning
        # - Remove URLs
        # - Remove special characters
        # - Remove extra whitespace
        # - Handle Urdu-specific characters
        return text.strip()
    
    def tokenize(self, text: str) -> List[str]:
        """
        Tokenize text into words.
        
        Args:
            text: Text string to tokenize
            
        Returns:
            List of tokens
        """
        # TODO: Implement tokenization
        # Consider Urdu-specific tokenization if needed
        tokens = text.split()
        return tokens
    
    def preprocess(self, text: str) -> str:
        """
        Full preprocessing pipeline.
        
        Args:
            text: Raw text input
            
        Returns:
            Preprocessed text
        """
        text = self.clean_text(text)
        # Additional preprocessing steps can be added
        return text


def load_and_preprocess_data(data_path: str) -> Tuple[List[str], List[int]]:
    """
    Load and preprocess data from CSV.
    
    Args:
        data_path: Path to CSV file with columns: text, label
        
    Returns:
        Tuple of (texts, labels)
    """
    # TODO: Load data using pandas
    # TODO: Apply preprocessing
    # TODO: Return preprocessed texts and labels
    pass
