"""
MailNest - AI Spam Email Classifier
Exploratory Data Analysis (EDA) Script

This script performs deep exploratory data analysis on the email spam dataset (spam.csv).
It extracts statistical text insights, generates visualizations matching MailNest's botanical color palette,
and analyzes spam threat indicators such as urgency words, links, and shouting tone.
"""

import os
import re
import sys
import csv
from collections import Counter

# Set matplotlib backend to Agg to allow headless execution (running in terminal without GUI display)
import matplotlib
matplotlib.use('Agg')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

# Adjust CSV field size limit to handle large email texts
csv.field_size_limit(sys.maxsize)

# Custom color palette matching the MailNest botanical theme
BOTANICAL_PALETTE = {
    'bg': '#F7F2EA',         # Warm Beige
    'card': '#FFFDF9',       # Card White
    'spam': '#DCA86A',       # Soft Amber
    'ham': '#6B8F71',        # Forest Green
    'sage': '#BFD3C1',       # Sage Green
    'danger': '#C76A5B',     # Terracotta Danger
    'text': '#2D2A26'        # Dark Brown Text
}

def apply_custom_style():
    """Applies custom matplotlib styles matching the MailNest brand identity."""
    sns.set_theme(style="whitegrid")
    plt.rcParams['figure.facecolor'] = BOTANICAL_PALETTE['bg']
    plt.rcParams['axes.facecolor'] = BOTANICAL_PALETTE['card']
    plt.rcParams['text.color'] = BOTANICAL_PALETTE['text']
    plt.rcParams['axes.labelcolor'] = BOTANICAL_PALETTE['text']
    plt.rcParams['xtick.color'] = BOTANICAL_PALETTE['text']
    plt.rcParams['ytick.color'] = BOTANICAL_PALETTE['text']
    plt.rcParams['axes.edgecolor'] = BOTANICAL_PALETTE['sage']
    plt.rcParams['grid.color'] = BOTANICAL_PALETTE['bg']
    plt.rcParams['font.family'] = 'sans-serif'

def find_dataset():
    """Searches for spam.csv in common relative directory locations."""
    possible_paths = [
        'spam.csv',
        '../spam.csv',
        os.path.join(os.path.dirname(__file__), 'spam.csv') if '__file__' in globals() else '',
        os.path.join(os.path.dirname(__file__), '../spam.csv') if '__file__' in globals() else ''
    ]
    
    for path in possible_paths:
        if path and os.path.exists(path):
            return path
            
    # Default fallback path
    return 'spam.csv'

def load_dataset(filepath):
    """
    Safely loads the CSV dataset, handles column mappings, and ensures labels
    are standardized to 'spam' and 'ham'.
    """
    print(f"[*] Loading dataset from: {os.path.abspath(filepath)}")
    
    if not os.path.exists(filepath):
        print(f"[!] Error: Dataset file not found at {filepath}")
        sys.exit(1)
        
    try:
        # Load with latin-1 encoding to prevent encoding issues with raw email text
        df = pd.read_csv(filepath, encoding='latin-1')
    except Exception as e:
        print(f"[!] Error reading CSV file: {e}")
        sys.exit(1)
        
    # Standardize column names (lowercase & stripped)
    df.columns = [col.lower().strip() for col in df.columns]
    
    # Check if required columns exist, mapping them if names vary
    required_cols = {'label', 'text'}
    current_cols = set(df.columns)
    
    if not required_cols.issubset(current_cols):
        # Let's try to map the first two columns if names differ
        print("[!] Columns 'label' or 'text' not found. Mapping first two columns...")
        if len(df.columns) >= 2:
            df = df.rename(columns={df.columns[0]: 'label', df.columns[1]: 'text'})
        else:
            print("[!] Dataset does not contain at least 2 columns. Aborting.")
            sys.exit(1)
            
    # Clean labels and convert to string
    df['label'] = df['label'].astype(str).str.strip().str.lower()
    
    # Map possible label formats (e.g. '1' -> 'spam', '0' -> 'ham')
    label_map = {
        '1': 'spam',
        '0': 'ham',
        'spam': 'spam',
        'ham': 'ham',
        'positive': 'spam',
        'negative': 'ham'
    }
    df['label'] = df['label'].map(label_map).fillna(df['label'])
    
    # Convert text column to string to prevent float conversion on empty/nan rows
    df['text'] = df['text'].astype(str)
    
    print(f"[+] Loaded successfully! Total rows: {len(df)}")
    return df

def display_basic_info(df):
    """Prints the basic dimensions, columns, and head/tail of the dataset."""
    print("\n" + "="*50)
    print(" 1. DATASET PROPERTIES & SAMPLES ")
    print("="*50)
    
    print(f"Shape of Dataset: {df.shape[0]} rows, {df.shape[1]} columns\n")
    
    print("Column Information:")
    for col in df.columns:
        print(f" - {col}: {df[col].dtype} type")
    
    print("\nDataset Info Summary:")
    df.info()
    
    print("\nFirst 10 Rows:")
    print(df.head(10))
    
    print("\nLast 10 Rows:")
    print(df.tail(10))

def check_anomalies(df):
    """Identifies missing values, duplicate entries, and blank text rows."""
    print("\n" + "="*50)
    print(" 2. ANOMALY DETECTION ")
    print("="*50)
    
    # Check for missing values
    missing_vals = df.isnull().sum()
    print("Missing Values per column:")
    for col, count in missing_vals.items():
        print(f" - {col}: {count} missing")
        
    # Check for duplicates
    dup_count = df.duplicated().sum()
    print(f"Duplicate Rows Count: {dup_count} ({dup_count / len(df) * 100:.2f}%)")
    
    # Check for empty text rows (nan or whitespace only)
    empty_text_count = (df['text'].str.strip() == '').sum()
    print(f"Empty/Blank Text Rows: {empty_text_count}")

def analyze_label_distribution(df):
    """Calculates distribution statistics of classes."""
    print("\n" + "="*50)
    print(" 3. LABEL DISTRIBUTION ")
    print("="*50)
    
    counts = df['label'].value_counts()
    percentages = df['label'].value_counts(normalize=True) * 100
    
    for label in counts.index:
        count = counts[label]
        pct = percentages[label]
        print(f"Class '{label}': {count} instances ({pct:.2f}%)")

def visualize_label_distribution(df, output_dir):
    """Plots and saves visual representations of label distribution."""
    apply_custom_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # 1. Count plot
    sns.countplot(
        x='label', 
        data=df, 
        ax=axes[0], 
        palette=[BOTANICAL_PALETTE['spam'], BOTANICAL_PALETTE['ham']],
        hue='label',
        legend=False
    )
    axes[0].set_title("Spam vs Ham Frequency", fontsize=14, pad=15)
    axes[0].set_xlabel("Email Label", fontsize=12)
    axes[0].set_ylabel("Count", fontsize=12)
    
    # 2. Pie chart
    label_counts = df['label'].value_counts()
    axes[1].pie(
        label_counts, 
        labels=label_counts.index, 
        autopct='%1.1f%%', 
        startangle=140, 
        colors=[BOTANICAL_PALETTE['spam'], BOTANICAL_PALETTE['ham']],
        textprops={'fontsize': 12, 'color': BOTANICAL_PALETTE['text']},
        wedgeprops={'edgecolor': BOTANICAL_PALETTE['bg'], 'linewidth': 2}
    )
    axes[1].set_title("Proportion of Spam vs Ham", fontsize=14, pad=15)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'label_distribution.png')
    plt.savefig(plot_path, dpi=300, facecolor=BOTANICAL_PALETTE['bg'])
    plt.close()
    print(f"[+] Saved distribution plot to: {plot_path}")

def analyze_text_lengths(df):
    """Computes basic length analytics for the email content."""
    print("\n" + "="*50)
    print(" 4. TEXT LENGTH METRICS ")
    print("="*50)
    
    # Add length helper columns
    df['char_len'] = df['text'].apply(len)
    df['word_cnt'] = df['text'].apply(lambda x: len(x.split()))
    
    print("Overall Length Summary:")
    print(f" - Average Character Length: {df['char_len'].mean():.1f}")
    print(f" - Average Word Count: {df['word_cnt'].mean():.1f}")
    
    # Find extreme lengths
    idx_max = df['char_len'].idxmax()
    idx_min = df[df['char_len'] > 0]['char_len'].idxmin() # ignore empty text
    
    print(f" - Longest Email (Index {idx_max}): {df['char_len'].max()} characters ({df['word_cnt'].iloc[idx_max]} words)")
    print(f" - Shortest Email (Index {idx_min}): {df['char_len'].min()} characters ({df['word_cnt'].iloc[idx_min]} words)")
    
    # Class split
    spam_df = df[df['label'] == 'spam']
    ham_df = df[df['label'] == 'ham']
    
    print("\nLength Breakdown by Class:")
    print(f" - Average Spam Email Length: {spam_df['char_len'].mean():.1f} chars ({spam_df['word_cnt'].mean():.1f} words)")
    print(f" - Average Ham Email Length:  {ham_df['char_len'].mean():.1f} chars ({ham_df['word_cnt'].mean():.1f} words)")

def visualize_text_lengths(df, output_dir):
    """Generates distribution plots for characters length."""
    apply_custom_style()
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Since text length can have massive outliers, we clip the visualization to 95th percentile for clarity
    len_limit = int(df['char_len'].quantile(0.95))
    filtered_df = df[df['char_len'] <= len_limit]
    
    # 1. Histogram (KDE overlay)
    sns.histplot(
        data=filtered_df, 
        x='char_len', 
        hue='label', 
        kde=True, 
        ax=axes[0], 
        palette=[BOTANICAL_PALETTE['spam'], BOTANICAL_PALETTE['ham']],
        bins=30,
        multiple='stack'
    )
    axes[0].set_title(f"Character Length Distribution (up to {len_limit} chars)", fontsize=14, pad=15)
    axes[0].set_xlabel("Character Count", fontsize=12)
    axes[0].set_ylabel("Frequency", fontsize=12)
    
    # 2. Boxplot
    sns.boxplot(
        data=df, 
        y='char_len', 
        x='label', 
        ax=axes[1], 
        palette=[BOTANICAL_PALETTE['spam'], BOTANICAL_PALETTE['ham']],
        hue='label',
        legend=False
    )
    axes[1].set_yscale('log') # Log scale because of extreme outliers
    axes[1].set_title("Email Length Boxplot (Log Scale)", fontsize=14, pad=15)
    axes[1].set_xlabel("Label", fontsize=12)
    axes[1].set_ylabel("Character Length (Log)", fontsize=12)
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'text_length_distribution.png')
    plt.savefig(plot_path, dpi=300, facecolor=BOTANICAL_PALETTE['bg'])
    plt.close()
    print(f"[+] Saved text length plots to: {plot_path}")

def extract_top_words(df, n=20):
    """Extracts top words using sklearn's list of stop words."""
    spam_texts = df[df['label'] == 'spam']['text']
    ham_texts = df[df['label'] == 'ham']['text']
    
    def get_word_freq(texts):
        words = []
        for text in texts:
            # Match alphabetic words of length >= 2
            tokens = re.findall(r'\b[a-zA-Z]{2,}\b', text.lower())
            # Clean tokens using scikit-learn standard stop words
            tokens_clean = [w for w in tokens if w not in ENGLISH_STOP_WORDS]
            words.extend(tokens_clean)
        return Counter(words).most_common(n)
        
    print("\n" + "="*50)
    print(" 5. TOP WORD FREQUENCY ANALYSIS ")
    print("="*50)
    
    top_spam = get_word_freq(spam_texts)
    top_ham = get_word_freq(ham_texts)
    
    print(f"Top {n} words in SPAM emails:")
    for rank, (word, count) in enumerate(top_spam, 1):
        print(f" {rank:2d}. {word:<15} : {count} occurrences")
        
    print(f"\nTop {n} words in HAM emails:")
    for rank, (word, count) in enumerate(top_ham, 1):
        print(f" {rank:2d}. {word:<15} : {count} occurrences")
        
    return top_spam, top_ham

def generate_word_clouds(df, output_dir):
    """Generates Word Clouds for Spam and Ham using MailNest colors."""
    print("\n[*] Generating Word Clouds...")
    
    spam_text = " ".join(df[df['label'] == 'spam']['text'].astype(str))
    ham_text = " ".join(df[df['label'] == 'ham']['text'].astype(str))
    
    # Custom colors mapping matching botanical theme
    spam_wc = WordCloud(
        width=800, 
        height=400, 
        background_color=BOTANICAL_PALETTE['card'], 
        colormap='YlOrBr', # Yellow-Orange-Brown for Amber theme
        stopwords=ENGLISH_STOP_WORDS,
        max_words=100
    ).generate(spam_text)
    
    ham_wc = WordCloud(
        width=800, 
        height=400, 
        background_color=BOTANICAL_PALETTE['card'], 
        colormap='Greens', # Green theme
        stopwords=ENGLISH_STOP_WORDS,
        max_words=100
    ).generate(ham_text)
    
    fig, axes = plt.subplots(2, 1, figsize=(10, 10), facecolor=BOTANICAL_PALETTE['bg'])
    
    axes[0].imshow(spam_wc, interpolation='bilinear')
    axes[0].set_title("Spam Email Word Cloud", fontsize=16, pad=10, color=BOTANICAL_PALETTE['text'])
    axes[0].axis('off')
    
    axes[1].imshow(ham_wc, interpolation='bilinear')
    axes[1].set_title("Ham (Safe) Email Word Cloud", fontsize=16, pad=10, color=BOTANICAL_PALETTE['text'])
    axes[1].axis('off')
    
    plt.tight_layout()
    plot_path = os.path.join(output_dir, 'word_clouds.png')
    plt.savefig(plot_path, dpi=300, facecolor=BOTANICAL_PALETTE['bg'])
    plt.close()
    print(f"[+] Saved word clouds to: {plot_path}")

def detect_warning_signals(df):
    """Performs feature engineering to detect spam indicators."""
    print("\n" + "="*50)
    print(" 6. THREAT INDICATOR DETECTION ")
    print("="*50)
    
    # 1. Uppercase usage ratio
    df['upper_ratio'] = df['text'].apply(lambda x: sum(1 for c in str(x) if c.isupper()) / (len(str(x)) + 1))
    
    # 2. Links count
    link_regex = r'(https?://|www\.|click\s+here|click\s+below|visit\s+link|link\s+below|\b\S+\.(?:com|net|org)\b)'
    df['link_count'] = df['text'].apply(lambda x: len(re.findall(link_regex, str(x).lower())))
    
    # 3. Urgency word matches
    urgency_words = ['urgent', 'claim', 'click', 'free', 'win']
    df['urgency_cnt'] = df['text'].apply(lambda x: sum(str(x).lower().count(w) for w in urgency_words))
    
    spam_df = df[df['label'] == 'spam']
    ham_df = df[df['label'] == 'ham']
    
    print("Shouting Tone (Uppercase Ratio):")
    print(f" - Average Spam Uppercase Ratio: {spam_df['upper_ratio'].mean() * 100:.2f}%")
    print(f" - Average Ham Uppercase Ratio:  {ham_df['upper_ratio'].mean() * 100:.2f}%")
    
    print("\nLink Frequencies:")
    print(f" - Average Links in Spam: {spam_df['link_count'].mean():.3f} per message")
    print(f" - Average Links in Ham:  {ham_df['link_count'].mean():.3f} per message")
    print(f" - Max Links in a Single Spam: {spam_df['link_count'].max()}")
    
    print("\nUrgency Vocabulary (words: urgent, claim, click, free, win):")
    print(f" - Average Urgency Words in Spam: {spam_df['urgency_cnt'].mean():.3f} per message")
    print(f" - Average Urgency Words in Ham:  {ham_df['urgency_cnt'].mean():.3f} per message")

def print_eda_summary(df):
    """Prints a clear final summary table/dashboard of the insights."""
    print("\n" + "="*50)
    print(" FINAL EXPLORATORY DATA ANALYSIS SUMMARY ")
    print("="*50)
    
    total = len(df)
    spam_count = (df['label'] == 'spam').sum()
    ham_count = (df['label'] == 'ham').sum()
    
    summary_data = [
        ("Total Records Analyzed", f"{total:,}"),
        ("Spam Emails Count", f"{spam_count:,} ({spam_count/total*100:.2f}%)"),
        ("Ham Emails Count", f"{ham_count:,} ({ham_count/total*100:.2f}%)"),
        ("Average Text Length (chars)", f"{df['char_len'].mean():.1f}"),
        ("Average Spam Length (chars)", f"{df[df['label'] == 'spam']['char_len'].mean():.1f}"),
        ("Average Ham Length (chars)", f"{df[df['label'] == 'ham']['char_len'].mean():.1f}"),
        ("Duplication Rate", f"{df.duplicated().sum() / total * 100:.2f}%"),
        ("Average Links in Spam vs Ham", f"{df[df['label'] == 'spam']['link_count'].mean():.3f} vs {df[df['label'] == 'ham']['link_count'].mean():.3f}"),
        ("Avg Urgency Words in Spam vs Ham", f"{df[df['label'] == 'spam']['urgency_cnt'].mean():.3f} vs {df[df['label'] == 'ham']['urgency_cnt'].mean():.3f}")
    ]
    
    print(f"{'Metric':<35} | {'Value':<15}")
    print("-" * 55)
    for metric, val in summary_data:
        print(f"{metric:<35} | {val:<15}")
    print("="*50)

def main():
    print("="*50)
    print(" Starting MailNest Exploratory Data Analysis Pipeline ")
    print("="*50)
    
    # 1. Set output directories
    script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '.'
    output_plots_dir = os.path.join(script_dir, 'plots')
    os.makedirs(output_plots_dir, exist_ok=True)
    
    # 2. Find and load dataset
    dataset_path = find_dataset()
    df = load_dataset(dataset_path)
    
    # 3. Basic metrics
    display_basic_info(df)
    check_anomalies(df)
    
    # 4. Distribution details
    analyze_label_distribution(df)
    visualize_label_distribution(df, output_plots_dir)
    
    # 5. Length metrics
    analyze_text_lengths(df)
    visualize_text_lengths(df, output_plots_dir)
    
    # 6. Word counts and word clouds
    extract_top_words(df)
    generate_word_clouds(df, output_plots_dir)
    
    # 7. Threat indicators
    detect_warning_signals(df)
    
    # 8. Print final summary
    print_eda_summary(df)
    
    print("\n[+] Exploratory Data Analysis complete! Plots have been generated in: ")
    print(f"    {os.path.abspath(output_plots_dir)}")
    print("="*50)

if __name__ == '__main__':
    main()
