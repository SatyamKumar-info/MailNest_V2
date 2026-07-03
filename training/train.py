"""
MailNest - AI Spam Email Classifier
Model Training & Evaluation Pipeline

This script loads the preprocessed dataset (cleaned_spam.csv), splits it into 
train and test sets, applies TF-IDF vectorization on the cleaned text, combines 
it with handcrafted features (url count, uppercase ratio, exclamation count, 
text length, word count), trains a Multinomial Naive Bayes model, and performs 
comprehensive evaluation saving the results to 'test_results.txt'.

Output cached models:
- model.pkl
- vectorizer.pkl
"""

import os
import sys
import pickle
import pandas as pd
import numpy as np
import scipy.sparse as sp
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, 
    precision_score, 
    recall_score, 
    f1_score, 
    confusion_matrix, 
    classification_report
)

def find_cleaned_dataset():
    """Searches for cleaned_spam.csv in common relative locations."""
    possible_paths = [
        'cleaned_spam.csv',
        '../cleaned_spam.csv',
        os.path.join(os.path.dirname(__file__), 'cleaned_spam.csv') if '__file__' in globals() else '',
        os.path.join(os.path.dirname(__file__), '../cleaned_spam.csv') if '__file__' in globals() else ''
    ]
    
    for path in possible_paths:
        if path and os.path.exists(path):
            return path
            
    return 'cleaned_spam.csv'

def load_data(filepath):
    """Loads the preprocessed cleaned dataset."""
    print(f"[*] Loading preprocessed dataset from: {os.path.abspath(filepath)}")
    if not os.path.exists(filepath):
        print(f"[!] Error: Preprocessed dataset not found at {filepath}")
        print("[!] Please run the cleaning script (clean.py) first.")
        sys.exit(1)
        
    try:
        df = pd.read_csv(filepath)
        # Ensure cleaned_text has no NaN values
        df['cleaned_text'] = df['cleaned_text'].fillna('')
        return df
    except Exception as e:
        print(f"[!] Error reading preprocessed CSV: {e}")
        sys.exit(1)

def extract_combined_features(df, vectorizer, is_training=True):
    """
    Fits/Transforms text using TF-IDF and combines it with handcrafted features.
    
    Args:
        df (DataFrame): Input dataset.
        vectorizer (TfidfVectorizer): Text vectorizer.
        is_training (bool): If True, fits the vectorizer. Otherwise, transforms only.
        
    Returns:
        scipy.sparse.csr_matrix: Combined sparse feature matrix.
    """
    print("[*] Vectorizing text content...")
    if is_training:
        X_tfidf = vectorizer.fit_transform(df['cleaned_text'])
    else:
        X_tfidf = vectorizer.transform(df['cleaned_text'])
        
    print("[*] Combining TF-IDF matrix with handcrafted features...")
    # Select handcrafted features
    handcrafted_cols = [
        'url_count', 
        'uppercase_ratio', 
        'exclamation_count', 
        'text_length', 
        'word_count'
    ]
    
    # Extract as numpy array and convert to sparse format
    X_handcrafted = df[handcrafted_cols].values
    X_handcrafted_sparse = sp.csr_matrix(X_handcrafted)
    
    # Horizontally stack sparse TF-IDF matrix with sparse handcrafted features
    X_combined = sp.hstack([X_tfidf, X_handcrafted_sparse], format='csr')
    return X_combined

def display_misclassifications(y_test, y_pred, df_test, num_samples=5):
    """
    Identifies and prints sample False Positives and False Negatives.
    """
    # Reset indices to align arrays
    df_test_reset = df_test.reset_index(drop=True)
    y_test_arr = np.array(y_test)
    y_pred_arr = np.array(y_pred)
    
    false_positives_idx = np.where((y_test_arr == 0) & (y_pred_arr == 1))[0]
    false_negatives_idx = np.where((y_test_arr == 1) & (y_pred_arr == 0))[0]
    
    print(f"\n[+] Total False Positives: {len(false_positives_idx)}")
    print(f"[+] Total False Negatives: {len(false_negatives_idx)}")
    
    report_lines = []
    report_lines.append(f"Total False Positives: {len(false_positives_idx)}")
    report_lines.append(f"Total False Negatives: {len(false_negatives_idx)}\n")
    
    # 1. Display False Positives
    print("\n--- SAMPLE FALSE POSITIVES (Ham classified as Spam) ---")
    report_lines.append("--- SAMPLE FALSE POSITIVES ---")
    for i, idx in enumerate(false_positives_idx[:num_samples], 1):
        raw_text = df_test_reset.loc[idx, 'text']
        # Truncate for readable console output
        preview = raw_text[:120].replace('\n', ' ') + "..."
        print(f" {i}. Index: {idx} | Preview: {preview}")
        report_lines.append(f" {i}. Index: {idx} | Full Text: {raw_text[:500]}...\n")
        
    # 2. Display False Negatives
    print("\n--- SAMPLE FALSE NEGATIVES (Spam classified as Ham) ---")
    report_lines.append("--- SAMPLE FALSE NEGATIVES ---")
    for i, idx in enumerate(false_negatives_idx[:num_samples], 1):
        raw_text = df_test_reset.loc[idx, 'text']
        preview = raw_text[:120].replace('\n', ' ') + "..."
        print(f" {i}. Index: {idx} | Preview: {preview}")
        report_lines.append(f" {i}. Index: {idx} | Full Text: {raw_text[:500]}...\n")
        
    return "\n".join(report_lines)

def save_report(report_path, accuracy, precision, recall, f1, conf_matrix, class_report, misclass_txt):
    """Saves the comprehensive evaluation report to a text file."""
    report_content = f"""==================================================
 MailNest Spam Classifier Model Evaluation Report
==================================================

Metrics Summary:
 - Accuracy  : {accuracy:.4f}
 - Precision : {precision:.4f}
 - Recall    : {recall:.4f}
 - F1-score  : {f1:.4f}

Confusion Matrix:
{conf_matrix}
(Format: [[True Negative, False Positive],
         [False Negative, True Positive]])

Classification Report:
{class_report}

==================================================
 Misclassified Samples Analysis
==================================================
{misclass_txt}
"""
    try:
        with open(report_path, 'w') as f:
            f.write(report_content)
        print(f"[+] Saved evaluation report to: {report_path}")
    except Exception as e:
        print(f"[!] Error writing evaluation report: {e}")

def main():
    print("="*50)
    print(" Starting MailNest Model Training Pipeline ")
    print("="*50)
    
    # 1. Load preprocessed data
    dataset_path = find_cleaned_dataset()
    df = load_data(dataset_path)
    
    # 2. Split dataset: 80% train, 20% test
    print("[*] Splitting dataset into 80% train and 20% test splits...")
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    
    y_train = df_train['label']
    y_test = df_test['label']
    
    # 3. Vectorization setup
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    
    # 4. Extract and combine train/test features
    X_train = extract_combined_features(df_train, vectorizer, is_training=True)
    X_test = extract_combined_features(df_test, vectorizer, is_training=False)
    
    # 5. Train Multinomial Naive Bayes model
    print("[*] Training Multinomial Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train, y_train)
    print("[+] Model training complete.")
    
    # 6. Make predictions on test set
    print("[*] Evaluating model performance...")
    y_pred = model.predict(X_test)
    
    # 7. Compute evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    class_report = classification_report(y_test, y_pred)
    
    # Print metrics to stdout
    print("\n" + "="*50)
    print(" MODEL PERFORMANCE ")
    print("="*50)
    print(f" Accuracy  : {accuracy * 100:.2f}%")
    print(f" Precision : {precision * 100:.2f}%")
    print(f" Recall    : {recall * 100:.2f}%")
    print(f" F1-Score  : {f1 * 100:.2f}%")
    print("\nConfusion Matrix:")
    print(conf_matrix)
    print("\nClassification Report:")
    print(class_report)
    print("="*50)
    
    # 8. Analyze and display misclassifications
    misclass_txt = display_misclassifications(y_test, y_pred, df_test)
    
    # Define save paths relative to script
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '.'
    root_dir = os.path.join(script_dir, '..')
    
    # Report output path
    report_path = os.path.join(script_dir, 'test_results.txt')
    save_report(report_path, accuracy, precision, recall, f1, conf_matrix, class_report, misclass_txt)
    
    # 9. Save cached models
    # Save inside training folder
    local_model_path = os.path.join(script_dir, 'model.pkl')
    local_vectorizer_path = os.path.join(script_dir, 'vectorizer.pkl')
    
    # Save inside workspace root directory (overwrite for Web App)
    root_model_path = os.path.join(root_dir, 'model.pkl')
    root_vectorizer_path = os.path.join(root_dir, 'vectorizer.pkl')
    
    print(f"\n[*] Caching model files...")
    for model_path, vec_path in [(local_model_path, local_vectorizer_path), (root_model_path, root_vectorizer_path)]:
        try:
            with open(model_path, 'wb') as f:
                pickle.dump(model, f)
            with open(vec_path, 'wb') as f:
                pickle.dump(vectorizer, f)
            print(f"[+] Saved model files to: {os.path.abspath(os.path.dirname(model_path))}")
        except Exception as e:
            print(f"[!] Error saving to path: {model_path}. Error: {e}")
            
    print("\n" + "="*50)
    print(" Model Training Pipeline Execution Complete ")
    print("="*50)

if __name__ == '__main__':
    main()
