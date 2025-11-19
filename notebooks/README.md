# Notebooks Directory

This directory contains Jupyter notebooks for exploration, development, and experimentation.

## Notebooks Overview

### 1. **01_exploratory_analysis.ipynb**
**Purpose:** Data exploration and understanding

**Tasks:**
- Load and inspect the raw dataset
- Visualize data distribution
- Analyze text statistics:
  - Text length distribution
  - Word frequency
  - Label distribution (offensive vs. non-offensive)
- Identify patterns and anomalies
- Document initial observations

**Output:** Summary of dataset characteristics

---

### 2. **02_data_preprocessing.ipynb**
**Purpose:** Clean and prepare data

**Tasks:**
- Apply text preprocessing:
  - Remove special characters and URLs
  - Handle Urdu-specific text issues
  - Lowercase text
  - Remove stopwords
  - Tokenization
- Analyze preprocessed text
- Create train/test splits
- Save processed datasets

**Output:** `data/processed/train.csv`, `data/processed/test.csv`

---

### 3. **03_model_training.ipynb**
**Purpose:** Train and evaluate models

**Tasks:**
- Feature extraction (TF-IDF, embeddings, etc.)
- Train multiple models:
  - Naive Bayes
  - SVM
  - Logistic Regression
  - Random Forest
- Evaluate using metrics:
  - Accuracy, Precision, Recall, F1-Score
  - Confusion Matrix
  - ROC Curve
- Compare model performance
- Save best model

**Output:** Trained models and evaluation reports

---

## Running Notebooks

### Setup
```bash
# Activate virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # macOS/Linux

# Install dependencies
pip install -r requirements.txt
```

### Launch Jupyter
```bash
jupyter notebook
# or
jupyter lab
```

### Navigation
Open your browser and navigate to `http://localhost:8888`

## Notebook Conventions

- **Cell 1:** Import libraries and configurations
- **Cell 2:** Load data and utilities
- **Sequential cells:** Step-by-step analysis
- **Final cells:** Summary and conclusions
- **Markdown cells:** Explain reasoning and findings

## Best Practices

1. **Clear sections:** Use markdown cells to organize
2. **Comments:** Explain non-obvious code
3. **Reproducibility:** Set random seeds
4. **Outputs:** Keep visualizations and results
5. **Version control:** Save progress regularly
6. **Cleanup:** Remove debugging cells before final version

## Sharing Results

After analysis, document key findings:
- Important insights
- Model performance metrics
- Recommendations for next steps
- Any issues encountered
