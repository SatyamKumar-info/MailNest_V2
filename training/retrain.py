"""
MailNest reusable retraining pipeline.

Merges the original spam dataset with feedback corrections, cleans the combined
data, retrains the spam classifier with the same feature pipeline, and updates
model.pkl plus vectorizer.pkl.
"""

import os
import pickle
import re
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, '..'))

ORIGINAL_DATASET_PATH = os.path.join(ROOT_DIR, 'dataset', 'spam.csv')
ORIGINAL_DATASET_FALLBACK = os.path.join(ROOT_DIR, 'spam.csv')
FEEDBACK_DATASET_PATH = os.path.join(ROOT_DIR, 'feedback', 'corrections.csv')

ROOT_MODEL_PATH = os.path.join(ROOT_DIR, 'model.pkl')
ROOT_VECTORIZER_PATH = os.path.join(ROOT_DIR, 'vectorizer.pkl')
TRAINING_MODEL_PATH = os.path.join(SCRIPT_DIR, 'model.pkl')
TRAINING_VECTORIZER_PATH = os.path.join(SCRIPT_DIR, 'vectorizer.pkl')
MERGED_CLEAN_PATH = os.path.join(SCRIPT_DIR, 'retrain_merged_cleaned.csv')

LABEL_MAP = {
    '1': 1,
    'spam': 1,
    'positive': 1,
    '0': 0,
    'ham': 0,
    'negative': 0,
}

HANDCRAFTED_FEATURES = [
    'url_count',
    'uppercase_ratio',
    'exclamation_count',
    'text_length',
    'word_count',
]

TFIDF_SETTINGS = {
    'max_features': 5000,
    'ngram_range': (1, 2),
}


def resolve_original_dataset_path():
    """Returns dataset/spam.csv, falling back to the legacy root spam.csv."""
    if os.path.exists(ORIGINAL_DATASET_PATH):
        return ORIGINAL_DATASET_PATH
    if os.path.exists(ORIGINAL_DATASET_FALLBACK):
        print(f"[!] {ORIGINAL_DATASET_PATH} not found. Using fallback: {ORIGINAL_DATASET_FALLBACK}")
        return ORIGINAL_DATASET_FALLBACK
    raise FileNotFoundError(f"Original dataset not found at {ORIGINAL_DATASET_PATH}")


def load_original_dataset(path):
    """Loads and standardizes the original spam dataset to label/text columns."""
    df = pd.read_csv(path, encoding='latin-1')
    df.columns = [str(col).lower().strip() for col in df.columns]

    if 'label' not in df.columns or 'text' not in df.columns:
        if len(df.columns) < 2:
            raise ValueError("Original dataset must contain label and text columns.")
        df = df.rename(columns={df.columns[0]: 'label', df.columns[1]: 'text'})

    return df[['label', 'text']]


def load_feedback_dataset(path):
    """Loads feedback corrections as label/text rows."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        print(f"[*] Feedback dataset not found or empty: {path}")
        return pd.DataFrame(columns=['label', 'text'])

    df = pd.read_csv(path)
    required = {'corrected_label', 'email_text'}
    if not required.issubset(df.columns):
        raise ValueError("Feedback dataset must contain corrected_label and email_text columns.")

    df = df.rename(columns={'corrected_label': 'label', 'email_text': 'text'})
    return df[['label', 'text']]


def merge_datasets(original_df, feedback_df):
    """Merges original and feedback rows, normalizes labels, and removes duplicates."""
    merged = pd.concat([original_df, feedback_df], ignore_index=True)
    merged = merged.dropna(subset=['label', 'text'])
    merged['label'] = merged['label'].astype(str).str.strip().str.lower().map(LABEL_MAP)
    merged['text'] = merged['text'].astype(str)
    merged = merged.dropna(subset=['label'])
    merged = merged[merged['text'].str.strip() != '']
    merged['label'] = merged['label'].astype(int)
    merged = merged.drop_duplicates(subset=['label', 'text']).reset_index(drop=True)
    return merged


def get_nlp_tools():
    """Initializes NLP tools for the cleaning step."""
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    return lemmatizer, stop_words


def clean_text_nlp(text, lemmatizer, stop_words):
    """Matches the existing training cleaner: lowercase, tokenize, remove stopwords, lemmatize."""
    if not isinstance(text, str):
        return ''

    text_clean = text.lower()
    text_clean = re.sub(r'[^a-z\s]', ' ', text_clean)
    text_clean = re.sub(r'\s+', ' ', text_clean).strip()

    try:
        tokens = word_tokenize(text_clean)
    except Exception:
        tokens = text_clean.split()

    processed = [
        lemmatizer.lemmatize(token)
        for token in tokens
        if token not in stop_words and len(token) > 1
    ]
    return ' '.join(processed)


def clean_dataset(df):
    """Cleans text and extracts the same handcrafted features used by train.py."""
    cleaned = df.copy()
    lemmatizer, stop_words = get_nlp_tools()

    url_regex = r'(https?://\S+|www\.\S+|\b\S+\.(?:com|net|org)\b|click\s+here|click\s+below|visit\s+link|link\s+below)'
    cleaned['exclamation_count'] = cleaned['text'].apply(lambda value: value.count('!'))
    cleaned['uppercase_ratio'] = cleaned['text'].apply(
        lambda value: sum(1 for char in value if char.isupper()) / (len(value) + 1)
    )
    cleaned['url_count'] = cleaned['text'].apply(lambda value: len(re.findall(url_regex, value.lower())))
    cleaned['text_length'] = cleaned['text'].apply(len)
    cleaned['word_count'] = cleaned['text'].apply(lambda value: len(value.split()))
    cleaned['cleaned_text'] = cleaned['text'].apply(lambda value: clean_text_nlp(value, lemmatizer, stop_words))

    return cleaned[
        ['label', 'text', 'cleaned_text', 'text_length', 'word_count',
         'url_count', 'uppercase_ratio', 'exclamation_count']
    ]


def extract_combined_features(df, vectorizer, is_training):
    """Builds TF-IDF plus handcrafted sparse features with the existing column order."""
    if is_training:
        x_tfidf = vectorizer.fit_transform(df['cleaned_text'].fillna(''))
    else:
        x_tfidf = vectorizer.transform(df['cleaned_text'].fillna(''))

    x_handcrafted = sp.csr_matrix(df[HANDCRAFTED_FEATURES].values)
    return sp.hstack([x_tfidf, x_handcrafted], format='csr')


def transform_with_existing_model_features(df, vectorizer, model):
    """Transforms test data for the old model, preserving its expected feature shape."""
    expected_features = getattr(model, 'n_features_in_', 0)
    x_tfidf = vectorizer.transform(df['cleaned_text'].fillna(''))

    if expected_features > x_tfidf.shape[1]:
        x_handcrafted = sp.csr_matrix(df[HANDCRAFTED_FEATURES].values)
        return sp.hstack([x_tfidf, x_handcrafted], format='csr')

    return x_tfidf


def split_dataset(df):
    """Creates a reusable deterministic train/test split."""
    stratify = df['label'] if df['label'].nunique() == 2 else None
    return train_test_split(df, test_size=0.2, random_state=42, stratify=stratify)


def evaluate_old_accuracy(df_test):
    """Evaluates the currently deployed model/vectorizer on the retrain test split."""
    if not os.path.exists(ROOT_MODEL_PATH) or not os.path.exists(ROOT_VECTORIZER_PATH):
        print("[!] Existing model/vectorizer not found. Old accuracy will be 0.00%.")
        return 0.0

    with open(ROOT_MODEL_PATH, 'rb') as model_file:
        old_model = pickle.load(model_file)
    with open(ROOT_VECTORIZER_PATH, 'rb') as vectorizer_file:
        old_vectorizer = pickle.load(vectorizer_file)

    x_test = transform_with_existing_model_features(df_test, old_vectorizer, old_model)
    y_test = df_test['label']
    y_pred = old_model.predict(x_test)
    return accuracy_score(y_test, y_pred)


def train_new_model(df_train, df_test):
    """Retrains MultinomialNB with the preserved feature extraction pipeline."""
    vectorizer = TfidfVectorizer(**TFIDF_SETTINGS)
    model = MultinomialNB()

    x_train = extract_combined_features(df_train, vectorizer, is_training=True)
    x_test = extract_combined_features(df_test, vectorizer, is_training=False)
    y_train = df_train['label']
    y_test = df_test['label']

    model.fit(x_train, y_train)
    y_pred = model.predict(x_test)
    accuracy = accuracy_score(y_test, y_pred)
    return model, vectorizer, accuracy


def save_artifacts(model, vectorizer):
    """Updates root and training model/vectorizer artifacts."""
    for model_path, vectorizer_path in [
        (ROOT_MODEL_PATH, ROOT_VECTORIZER_PATH),
        (TRAINING_MODEL_PATH, TRAINING_VECTORIZER_PATH),
    ]:
        with open(model_path, 'wb') as model_file:
            pickle.dump(model, model_file)
        with open(vectorizer_path, 'wb') as vectorizer_file:
            pickle.dump(vectorizer, vectorizer_file)
        print(f"[+] Updated artifacts in: {os.path.dirname(model_path)}")


def calculate_improvement(old_accuracy, new_accuracy):
    """Calculates relative improvement percentage."""
    if old_accuracy == 0:
        return 100.0 if new_accuracy > 0 else 0.0
    return ((new_accuracy - old_accuracy) / old_accuracy) * 100


def retrain():
    """Runs the complete retraining workflow."""
    original_path = resolve_original_dataset_path()
    print(f"[*] Loading original dataset: {original_path}")
    original_df = load_original_dataset(original_path)

    print(f"[*] Loading feedback dataset: {FEEDBACK_DATASET_PATH}")
    feedback_df = load_feedback_dataset(FEEDBACK_DATASET_PATH)

    print("[*] Merging original and feedback datasets...")
    merged_df = merge_datasets(original_df, feedback_df)
    if merged_df.empty:
        raise ValueError("Merged dataset is empty. Cannot retrain.")

    print("[*] Cleaning merged data and extracting features...")
    cleaned_df = clean_dataset(merged_df)
    cleaned_df.to_csv(MERGED_CLEAN_PATH, index=False)
    print(f"[+] Saved cleaned merged dataset: {MERGED_CLEAN_PATH}")

    df_train, df_test = split_dataset(cleaned_df)

    print("[*] Evaluating existing classifier...")
    old_accuracy = evaluate_old_accuracy(df_test)

    print("[*] Retraining classifier...")
    model, vectorizer, new_accuracy = train_new_model(df_train, df_test)

    print("[*] Saving updated model and vectorizer...")
    save_artifacts(model, vectorizer)

    improvement = calculate_improvement(old_accuracy, new_accuracy)

    print("\n" + "=" * 50)
    print(" MailNest Retraining Summary ")
    print("=" * 50)
    print(f"Original rows       : {len(original_df):,}")
    print(f"Feedback rows       : {len(feedback_df):,}")
    print(f"Merged clean rows   : {len(cleaned_df):,}")
    print(f"Old accuracy        : {old_accuracy * 100:.2f}%")
    print(f"New accuracy        : {new_accuracy * 100:.2f}%")
    print(f"Improvement percent : {improvement:.2f}%")
    print("=" * 50)

    return {
        'old_accuracy': old_accuracy,
        'new_accuracy': new_accuracy,
        'improvement_percentage': improvement,
        'rows': len(cleaned_df),
    }


def main():
    try:
        retrain()
    except Exception as exc:
        print(f"[!] Retraining failed: {exc}")
        sys.exit(1)


if __name__ == '__main__':
    main()
