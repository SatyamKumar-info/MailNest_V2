"""
MailNest - AI Spam Email Classifier
Model Comparison & Evaluation Pipeline

This script loads the preprocessed dataset (cleaned_spam.csv), splits it into
train and test sets, and vectorizes text using TF-IDF combined with handcrafted 
warning statistics. It then trains and compares five classification models:
1. Multinomial Naive Bayes
2. Logistic Regression
3. Support Vector Machine (LinearSVC)
4. Random Forest Classifier
5. XGBoost (if available)

It evaluates all models on Accuracy, Precision, Recall, F1-Score, and execution 
time, recommends the best model, and prints a final comparison analysis.
"""

import os
import sys
import time
import pandas as pd
import numpy as np
import scipy.sparse as sp
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)

# Optional XGBoost import
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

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
        df['cleaned_text'] = df['cleaned_text'].fillna('')
        return df
    except Exception as e:
        print(f"[!] Error reading preprocessed CSV: {e}")
        sys.exit(1)

def extract_combined_features(df_train, df_test):
    """
    Fits and transforms the text using TF-IDF and stacks it with 
    additional statistical handcrafted columns.
    """
    print("[*] Vectorizing text content using TF-IDF (max_features=5000, n-grams=(1,2))...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    
    # Fit and transform
    X_train_tfidf = vectorizer.fit_transform(df_train['cleaned_text'])
    X_test_tfidf = vectorizer.transform(df_test['cleaned_text'])
    
    handcrafted_cols = [
        'url_count', 
        'uppercase_ratio', 
        'exclamation_count', 
        'text_length', 
        'word_count'
    ]
    
    print("[*] Stacking sparse TF-IDF with dense statistical indicators...")
    # Convert handcrafted features into sparse matrices
    X_train_handcrafted = sp.csr_matrix(df_train[handcrafted_cols].values)
    X_test_handcrafted = sp.csr_matrix(df_test[handcrafted_cols].values)
    
    # Combine TF-IDF and handcrafted columns
    X_train_combined = sp.hstack([X_train_tfidf, X_train_handcrafted], format='csr')
    X_test_combined = sp.hstack([X_test_tfidf, X_test_handcrafted], format='csr')
    
    return X_train_combined, X_test_combined

def run_model_comparison(X_train, X_test, y_train, y_test):
    """Trains and compares performance metrics across multiple estimators."""
    
    # Define models dictionary
    models = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Support Vector Machine (Linear)": LinearSVC(dual='auto', random_state=42),
        # Restrict Random Forest parameters to ensure reasonable execution time on 83k rows
        "Random Forest": RandomForestClassifier(n_estimators=50, max_depth=15, random_state=42, n_jobs=-1)
    }
    
    # Add XGBoost if installed
    if XGBOOST_AVAILABLE:
        print("[+] XGBoost detected. Including it in comparison.")
        models["XGBoost"] = XGBClassifier(n_estimators=100, max_depth=6, random_state=42, n_jobs=-1, eval_metric='logloss')
    else:
        print("[-] XGBoost is not available in the current environment. Skipping XGBoost.")
        
    results = []
    trained_models = {}
    
    print("\n" + "="*50)
    print(" MODEL TRAINING AND COMPARISON STARTED ")
    print("="*50)
    
    for name, clf in models.items():
        print(f"[*] Training {name}...")
        start_time = time.time()
        
        # Train model
        clf.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # Test model
        start_pred = time.time()
        y_pred = clf.predict(X_test)
        inference_time = time.time() - start_pred
        
        # Calculate metrics
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        conf = confusion_matrix(y_test, y_pred)
        
        print(f"    [Completed in {training_time:.2f}s] Accuracy: {acc*100:.2f}% | F1: {f1*100:.2f}%")
        
        results.append({
            "Model Name": name,
            "Accuracy": acc,
            "Precision": prec,
            "Recall": rec,
            "F1-Score": f1,
            "Train Time (s)": training_time,
            "Inference Time (s)": inference_time,
            "Confusion Matrix": conf
        })
        
        trained_models[name] = clf
        
    return results

def display_results_dashboard(results):
    """Generates comparison tables and prints recommendation rationale."""
    df_results = pd.DataFrame(results)
    
    # Sort by F1-Score (standard metric for classification on potentially unbalanced/warning datasets)
    df_sorted = df_results.sort_values(by="F1-Score", ascending=False).reset_index(drop=True)
    best_model_name = df_sorted.loc[0, "Model Name"]
    
    print("\n" + "="*80)
    print(" PERFORMANCE COMPARISON TABLE ")
    print("="*80)
    # Format to percentage for printing
    print(f"{'Model Name':<32} | {'Accuracy':<10} | {'Precision':<10} | {'Recall':<10} | {'F1-Score':<10} | {'Fit Time':<10}")
    print("-" * 88)
    for index, row in df_sorted.iterrows():
        print(
            f"{row['Model Name']:<32} | "
            f"{row['Accuracy']*100:>8.2f}% | "
            f"{row['Precision']*100:>8.2f}% | "
            f"{row['Recall']*100:>8.2f}% | "
            f"{row['F1-Score']*100:>8.2f}% | "
            f"{row['Train Time (s)']:>8.2f}s"
        )
    print("="*80)
    
    # Recommendations
    print("\n" + "="*80)
    print(" BEST MODEL RECOMMENDATION & RATIONALE ")
    print("="*80)
    print(f" Recommended Model: {best_model_name}")
    print("-" * 80)
    
    # Rationale generator
    best_row = df_sorted.iloc[0]
    rationale = (
        f"The {best_model_name} model was selected as the best choice because it achieved the highest F1-Score "
        f"({best_row['F1-Score']*100:.2f}%) on the evaluation dataset.\n\n"
        f"Key details behind this decision:\n"
        f" 1. F1-Score Balance: It successfully balances Precision ({best_row['Precision']*100:.2f}%) and "
        f"Recall ({best_row['Recall']*100:.2f}%), minimizing both false alerts (False Positives) and missed "
        f"detections (False Negatives).\n"
        f" 2. Training Efficiency: It required only {best_row['Train Time (s)']:.3f} seconds to fit on "
        f"over 66k training rows, ensuring retraining pipelines remain responsive and resource-light.\n"
        f" 3. Inference Speed: It scored test predictions in {best_row['Inference Time (s)']:.4f} seconds, "
        f"making it ideal for production-level real-time email analysis."
    )
    print(rationale)
    print("="*80)
    
    # Show Best Model Confusion Matrix
    print("\n" + "="*50)
    print(f" CONFUSION MATRIX FOR {best_model_name.upper()} ")
    print("="*50)
    conf = best_row["Confusion Matrix"]
    print(f" True Negative (Ham correctly classified) : {conf[0][0]:,}")
    print(f" False Positive (Ham marked as Spam)      : {conf[0][1]:,}")
    print(f" False Negative (Spam marked as Ham)      : {conf[1][0]:,}")
    print(f" True Positive (Spam correctly classified) : {conf[1][1]:,}")
    print("="*50)

def main():
    print("="*50)
    print(" Starting MailNest Classifier Selection Pipeline ")
    print("="*50)
    
    # 1. Find and load dataset
    dataset_path = find_cleaned_dataset()
    df = load_data(dataset_path)
    
    # 2. Train-test split
    print("[*] Dividing dataset: 80% train, 20% test...")
    df_train, df_test = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    
    y_train = df_train['label']
    y_test = df_test['label']
    
    # 3. Feature combinations
    X_train, X_test = extract_combined_features(df_train, df_test)
    
    # 4. Compare models
    results = run_model_comparison(X_train, X_test, y_train, y_test)
    
    # 5. Display comparison report and recommendations
    display_results_dashboard(results)

if __name__ == '__main__':
    main()
