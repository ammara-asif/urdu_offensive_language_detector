import pandas as pd
import re
from sklearn.feature_extraction.text import TfidfVectorizer
import joblib
from scipy import sparse
import os


#text cleaning
def clean_text(text):
    if not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r'[^a-z0-9\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

#load normalization dictionary
def load_normalization_dict(path):
    df = pd.read_csv(path)

    norm_dict = {}
    variant_cols = ["var-1", "var-2", "var-3", "var-4", "var-5"]

    for _, row in df.iterrows():
        common = str(row["Common"]).strip().lower()

        for col in variant_cols:
            if pd.notna(row[col]):
                variant = str(row[col]).strip().lower()
                norm_dict[variant] = common

    return norm_dict


# normalisation
def normalize_sentence(sentence, norm_dict):
    words = sentence.split()
    return " ".join([norm_dict.get(w, w) for w in words])


def get_vocab_size(texts):
    vec = TfidfVectorizer(
        strip_accents='unicode',
        max_features=None, 
        ngram_range=(1, 1)
    )
    vec.fit(texts)
    return len(vec.vocabulary_)

def main():
    # Paths
    RAW_DATA_PATH = "./data/raw/Roman Urdu DataSet.csv"
    NORM_DICT_PATH = "./data/raw/normalise urdu.csv"
    CLEAN_DATA_PATH = "./data/processed/clean_data.csv"

    VECTORIZER_PATH = "./models/tfidf_vectorizer.pkl"
    X_PATH = "./data/processed/X_tfidf.npz"
    Y_PATH = "./data/processed/y_labels.pkl"

    os.makedirs("./data/processed", exist_ok=True)
    os.makedirs("./models", exist_ok=True)

    # Load data
    df = pd.read_csv(RAW_DATA_PATH)
    df = df.drop(columns=['nan'], errors='ignore')

    df['label'] = df['sentiment'].apply(lambda x: 1 if x == "Negative" else 0)

    # Clean text
    df['text'] = df['Comment'].apply(clean_text)

    # Normalization
    vocab_before = get_vocab_size(df['text'])
    norm_dict = load_normalization_dict(NORM_DICT_PATH)
    df['text'] = df['text'].apply(lambda x: normalize_sentence(x, norm_dict))
    vocab_after = get_vocab_size(df['text'])
   
    # Save data
    df.to_csv(CLEAN_DATA_PATH, index=False)
    print("Saved cleaned data →", CLEAN_DATA_PATH)

    print("Vocabulary size BEFORE normalization:", vocab_before)
    print("Vocabulary size AFTER normalization:", vocab_after)
    print("Reduction:", vocab_before - vocab_after)

    # TF-IDF
    tfidf = TfidfVectorizer(
        strip_accents='unicode',
        max_features=5000,
        ngram_range=(1, 2)
    )

    X = tfidf.fit_transform(df['text'])
    y = df['label']

    #Save outputs
    joblib.dump(tfidf, VECTORIZER_PATH)
    sparse.save_npz(X_PATH, X)
    joblib.dump(y, Y_PATH)

    print("Saved vectorizer →", VECTORIZER_PATH)
    print("Saved X and y → data/processed/")


if __name__ == "__main__":
    main()
