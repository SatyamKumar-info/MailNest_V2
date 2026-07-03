"""
MailNest - AI Spam Email Classifier
Dataset Cleaning & NLP Preprocessing Pipeline

This script cleans and preprocesses the raw spam dataset (spam.csv). It extracts 
statistical features (uppercase ratio, url counts, exclamation counts) from the 
raw text before executing lowercasing, punctuation/number removal, NLTK tokenization, 
stopword removal, and WordNet lemmatization.

Output is saved to 'cleaned_spam.csv'.
"""

import os
import re
import sys
import pandas as pd
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# Setup NLTK resource requirements
def setup_nltk():
    """Safely downloads necessary NLTK resource packages."""
    print("[*] Checking NLTK resource packages...")
    resources = ['punkt', 'stopwords', 'wordnet', 'omw-1.4']
    for res in resources:
        try:
            nltk.download(res, quiet=True)
        except Exception as e:
            print(f"[!] Warning: Failed to download or verify NLTK resource '{res}': {e}")
    print("[+] NLTK resources setup complete.")

def find_dataset():
    """Searches for spam.csv in common relative locations."""
    possible_paths = [
        'spam.csv',
        '../spam.csv',
        os.path.join(os.path.dirname(__file__), 'spam.csv') if '__file__' in globals() else '',
        os.path.join(os.path.dirname(__file__), '../spam.csv') if '__file__' in globals() else ''
    ]
    
    for path in possible_paths:
        if path and os.path.exists(path):
            return path
            
    return 'spam.csv'

def clean_text_nlp(text, lemmatizer, stop_words):
    """
    Cleans, tokenizes, removes stopwords, and lemmatizes a single string of text.
    
    Args:
        text (str): Raw input email content.
        lemmatizer (WordNetLemmatizer): NLTK WordNet lemmatizer instance.
        stop_words (set): Set of NLTK english stopwords.
        
    Returns:
        str: Preprocessed and cleaned text.
    """
    if not isinstance(text, str):
        return ""
        
    # 1. Lowercase conversion
    text_clean = text.lower()
    
    # 2. Keep only letters and spaces (removes punctuation, numbers, and special characters)
    text_clean = re.sub(r'[^a-z\s]', ' ', text_clean)
    
    # 3. Remove extra spaces
    text_clean = re.sub(r'\s+', ' ', text_clean).strip()
    
    # 4. Tokenization using NLTK
    try:
        tokens = word_tokenize(text_clean)
    except Exception:
        # Fallback to simple split if NLTK tokenization encounters issues
        tokens = text_clean.split()
        
    # 5. Stopword removal & Lemmatization
    processed_tokens = []
    for token in tokens:
        if token not in stop_words and len(token) > 1:
            # Lemmatize each word to its root form (e.g. running -> run)
            lemma = lemmatizer.lemmatize(token)
            processed_tokens.append(lemma)
            
    # 6. Recombine tokens into a single clean string
    return " ".join(processed_tokens)

def run_cleaning_pipeline(input_path, output_path):
    """
    Executes the full cleaning, feature extraction, and preprocessing pipeline.
    
    Args:
        input_path (str): Path to raw spam.csv file.
        output_path (str): Path to write cleaned_spam.csv file.
    """
    print(f"\n[*] Starting data cleaning pipeline on: {input_path}")
    
    # Check if dataset exists
    if not os.path.exists(input_path):
        print(f"[!] Error: Raw dataset not found at {input_path}")
        sys.exit(1)
        
    # Load dataset
    try:
        df = pd.read_csv(input_path, encoding='latin-1')
    except Exception as e:
        print(f"[!] Error loading dataset: {e}")
        sys.exit(1)
        
    # Standardize column naming
    df.columns = [col.lower().strip() for col in df.columns]
    
    # Map columns to target names if they are named differently
    if 'label' not in df.columns or 'text' not in df.columns:
        print("[!] Standard columns 'label' and 'text' not found. Mapping first two columns...")
        if len(df.columns) >= 2:
            df = df.rename(columns={df.columns[0]: 'label', df.columns[1]: 'text'})
        else:
            print("[!] Dataset contains less than 2 columns. Cannot proceed.")
            sys.exit(1)
            
    initial_rows = len(df)
    
    # 1. Handle Null Values
    # Count nulls per column
    nulls_per_col = df.isnull().sum()
    total_nulls = nulls_per_col.sum()
    df = df.dropna(subset=['label', 'text'])
    post_null_rows = len(df)
    null_rows_removed = initial_rows - post_null_rows
    
    # Convert text column to string explicitly
    df['text'] = df['text'].astype(str)
    
    # 2. Remove Empty Text rows (whitespace only)
    df = df[df['text'].str.strip() != '']
    post_empty_rows = len(df)
    empty_rows_removed = post_null_rows - post_empty_rows
    
    # 3. Remove Duplicate Rows
    df_deduplicated = df.drop_duplicates(subset=['label', 'text'])
    duplicates_removed = post_empty_rows - len(df_deduplicated)
    df = df_deduplicated
    
    # Total removed rows during filtration
    total_filtration_removed = initial_rows - len(df)
    
    # 4. Normalize labels (spam -> 1, ham -> 0)
    df['label'] = df['label'].astype(str).str.strip().str.lower()
    label_map = {
        '1': 1, 'spam': 1, 'positive': 1,
        '0': 0, 'ham': 0, 'negative': 0
    }
    df['label'] = df['label'].map(label_map).fillna(0).astype(int)
    
    print("[*] Extracting warning and spam signals from raw text...")
    
    # 5. Extract spam indicators from raw text BEFORE cleaning
    # A. Exclamation marks count
    df['exclamation_count'] = df['text'].apply(lambda x: x.count('!'))
    
    # B. Uppercase letters ratio (Shouting tone indicator)
    df['uppercase_ratio'] = df['text'].apply(lambda x: sum(1 for c in x if c.isupper()) / (len(x) + 1))
    
    # C. URL links frequency count
    url_regex = r'(https?://\S+|www\.\S+|\b\S+\.(?:com|net|org)\b|click\s+here|click\s+below|visit\s+link|link\s+below)'
    df['url_count'] = df['text'].apply(lambda x: len(re.findall(url_regex, x.lower())))
    
    # D. Statistics helpers (Text character length and Word count)
    df['text_length'] = df['text'].apply(len)
    df['word_count'] = df['text'].apply(lambda x: len(x.split()))
    
    print("[*] Performing NLP cleaning, tokenization, stopword filtering, and lemmatization...")
    
    # Setup NLP tools
    setup_nltk()
    lemmatizer = WordNetLemmatizer()
    stop_words = set(stopwords.words('english'))
    
    # 6. Apply NLP clean function
    df['cleaned_text'] = df['text'].apply(lambda x: clean_text_nlp(x, lemmatizer, stop_words))
    
    # Re-order columns for clarity
    output_columns = [
        'label', 'text', 'cleaned_text', 'text_length', 'word_count', 
        'url_count', 'uppercase_ratio', 'exclamation_count'
    ]
    df = df[output_columns]
    
    # 7. Save cleaned dataset
    print(f"[*] Saving cleaned dataset to: {output_path}")
    try:
        df.to_csv(output_path, index=False)
        print("[+] Preprocessed dataset saved successfully.")
    except Exception as e:
        print(f"[!] Error saving cleaned CSV file: {e}")
        sys.exit(1)
        
    # 8. Print execution analytics
    print("\n" + "="*50)
    print(" PIPELINE CLEANING SUMMARY ")
    print("="*50)
    print(f" - Raw Rows Checked          : {initial_rows:,}")
    print(f" - Null Rows Removed         : {null_rows_removed:,}")
    print(f" - Empty Text Rows Removed   : {empty_rows_removed:,}")
    print(f" - Duplicate Rows Removed    : {duplicates_removed:,}")
    print(f" - Total Rows Dropped        : {total_filtration_removed:,}")
    print(f" - Final Preprocessed Shape  : {df.shape[0]:,} rows, {df.shape[1]:,} columns")
    print("="*50)

def main():
    # Define relative paths
    input_file = find_dataset()
    
    # Save the output file in the same directory as input_file, or root
    input_dir = os.path.dirname(os.path.abspath(input_file))
    output_file = os.path.join(input_dir, 'cleaned_spam.csv')
    
    run_cleaning_pipeline(input_file, output_file)

if __name__ == '__main__':
    main()
