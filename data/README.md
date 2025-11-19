# Data Directory

This directory contains datasets for the Urdu Offensive Language Detector project.

## Structure

```
data/
├── raw/                     # Original, unprocessed data
│   └── .gitkeep            # Placeholder to track empty directory
├── processed/              # Cleaned and preprocessed data
│   └── .gitkeep           # Placeholder to track empty directory
└── README.md              # This file
```

## Data Format

### Raw Data (`raw/`)
- Place your original datasets here
- Recommended format: CSV files with columns:
  - `text` (string): Urdu text content
  - `label` (integer): 0 for non-offensive, 1 for offensive
  - Optional: `id` (identifier), `source` (data source), etc.

Example CSV structure:
```
text,label
یہ ایک معمول کا لمحہ ہے,0
آپ کو معافی چاہے,1
خوبصورت دن ہے آج,0
```

### Processed Data (`processed/`)
- Cleaned and preprocessed datasets go here
- Generated automatically by preprocessing scripts
- Contains:
  - `train.csv` - Training set
  - `test.csv` - Test set
  - `val.csv` - Validation set (optional)
  - Feature matrices (if using numerical representations)

## Usage

1. **Add your raw data:**
   ```bash
   cp your_dataset.csv data/raw/
   ```

2. **Preprocess the data:**
   ```bash
   python src/data_preprocessing.py
   ```

3. **Output files will be in `data/processed/`**

## Data Considerations

- **Privacy**: Ensure all data is anonymized and follows ethical guidelines
- **Imbalance**: Monitor class distribution (offensive vs. non-offensive)
- **Quality**: Remove duplicates and validate labels
- **Language**: Ensure proper Urdu text encoding (UTF-8)

## Dataset Statistics

After preprocessing, document:
- Total samples
- Number of offensive vs. non-offensive samples
- Average text length
- Vocabulary size
- Any notable patterns or edge cases

## Notes

- Keep raw data unchanged for reproducibility
- Never commit large data files to git (use .gitignore)
- Document data sources and preprocessing steps
