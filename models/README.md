# Models Directory

This directory stores trained model artifacts and model versioning information.

## Model Storage

Trained models are saved here with naming convention:
```
detector_v{version}_{model_type}_{date}.pkl
```

Example:
- `detector_v1_naive_bayes_2024_01_15.pkl`
- `detector_v2_svm_2024_01_20.pkl`

## Model Versioning

Keep track of your models:

| Version | Type | Date | Accuracy | Precision | Recall | F1-Score | Notes |
|---------|------|------|----------|-----------|--------|----------|-------|
| v1 | Naive Bayes | 2024-01-15 | 0.85 | 0.83 | 0.87 | 0.85 | Initial baseline model |
| v2 | SVM | 2024-01-20 | 0.88 | 0.86 | 0.89 | 0.87 | Improved features |
| v3 | Random Forest | 2024-01-25 | 0.90 | 0.89 | 0.91 | 0.90 | Best performing |

## Usage

### Save a Model
```python
from src.model import OffensiveLanguageDetector

detector = OffensiveLanguageDetector(model_type='naive_bayes')
detector.train(X_train, y_train)
detector.save('models/detector_v1_naive_bayes_2024_01_15.pkl')
```

### Load a Model
```python
from src.model import OffensiveLanguageDetector

detector = OffensiveLanguageDetector()
detector.load('models/detector_v1_naive_bayes_2024_01_15.pkl')
predictions = detector.predict_batch(test_texts)
```

## Best Practices

1. **Versioning**: Always version your models
2. **Metadata**: Document model parameters and training conditions
3. **Performance**: Record evaluation metrics
4. **Data Info**: Note which dataset version was used
5. **Git**: Don't commit large model files (update .gitignore)

## Model Comparison

Compare models to identify the best performer:
- Accuracy: Overall correctness
- Precision: How many predicted offensive are actually offensive
- Recall: How many actual offensive are caught
- F1-Score: Harmonic mean of precision and recall

## Notes

- Keep only production-ready models in this directory
- Archive old models if storage is limited
- Document any custom modifications to models
