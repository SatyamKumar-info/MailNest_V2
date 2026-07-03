"""
MailNest - AI Spam Email Classifier
Explainable AI (XAI) Spam Prediction Script

This script provides explainable spam predictions for emails by loading the trained
classifier (model.pkl and vectorizer.pkl) and executing text analysis. It extracts
suspicious keywords, links, urgency vocabularies, uppercase ratios, exclamation
frequencies, and promotional phrases to generate highlighted text and a list of
reasons explaining the model's prediction.
"""

import os
import re
import pickle
import numpy as np
import scipy.sparse as sp
import html
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

# Paths to cached classifier files
script_dir = os.path.dirname(os.path.abspath(__file__)) if '__file__' in globals() else '.'
MODEL_PATH = os.path.join(script_dir, 'model.pkl')
VECTORIZER_PATH = os.path.join(script_dir, 'vectorizer.pkl')

def load_classifier():
    """Loads the model and vectorizer PKL files."""
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        # Fallback to parent directory if called from training/
        parent_model = os.path.join(script_dir, '..', 'model.pkl')
        parent_vec = os.path.join(script_dir, '..', 'vectorizer.pkl')
        if os.path.exists(parent_model) and os.path.exists(parent_vec):
            with open(parent_model, 'rb') as f:
                model = pickle.load(f)
            with open(parent_vec, 'rb') as f:
                vectorizer = pickle.load(f)
            return model, vectorizer
        raise FileNotFoundError("Model or Vectorizer pickle files not found. Please train the model first.")
        
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    with open(VECTORIZER_PATH, 'rb') as f:
        vectorizer = pickle.load(f)
    return model, vectorizer

def clean_text_for_inference(text):
    """Lighweight NLP preprocessor matching clean.py vocabulary logic."""
    if not isinstance(text, str):
        return ""
    text_clean = text.lower()
    text_clean = re.sub(r'[^a-z\s]', ' ', text_clean)
    text_clean = re.sub(r'\s+', ' ', text_clean).strip()
    
    try:
        from nltk.tokenize import word_tokenize
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        
        lemmatizer = WordNetLemmatizer()
        stop_words = set(stopwords.words('english'))
        
        tokens = word_tokenize(text_clean)
        processed = [lemmatizer.lemmatize(t) for t in tokens if t not in stop_words and len(t) > 1]
        return " ".join(processed)
    except Exception:
        return text_clean

def analyze_spam_indicators(text):
    """
    Extracts numerical and token indicators from the raw text body.
    """
    # 1. Suspicious keywords
    keywords_list = ['urgent', 'claim', 'free', 'winner', 'click', 'offer', 'limited', 'bonus', 'prize', 'congratulations']
    keywords_pattern = r'\b(' + '|'.join(keywords_list) + r')\b'
    suspicious_keywords = list(set(re.findall(keywords_pattern, text.lower())))
    
    # 2. Suspicious links & shortened URLs
    link_pattern = r'(https?://\S+|www\.\S+|\b\S+\.(?:com|net|org|biz|info)\b|bit\.ly/\S+|tinyurl\.com/\S+|t\.co/\S+)'
    detected_links = list(set(re.findall(link_pattern, text.lower())))
    
    # 3. Urgency words
    urgency_list = ['now', 'immediately', 'today', 'hurry', 'act fast', 'deadline', 'expires', 'instant']
    urgency_pattern = r'\b(' + '|'.join(urgency_list) + r')\b'
    detected_urgency = re.findall(urgency_pattern, text.lower())
    urgency_score = len(detected_urgency)
    
    # 4. Excessive capitalization
    uppercase_ratio = sum(1 for c in text if c.isupper()) / (len(text) + 1)
    
    # 5. Exclamation marks
    exclamation_count = text.count('!')
    
    # 6. Promotional marketing phrases
    promo_phrases = ['buy now', 'limited offer', 'free gift', 'exclusive deal', 'special discount', 'cash prize', 'earn money', 'act now']
    promotional_flags = [phrase for phrase in promo_phrases if phrase in text.lower()]
    
    return {
        "suspicious_keywords": suspicious_keywords,
        "detected_links": detected_links,
        "detected_urgency_words": list(set(detected_urgency)),
        "urgency_score": urgency_score,
        "uppercase_ratio": uppercase_ratio,
        "exclamation_count": exclamation_count,
        "promotional_flags": promotional_flags
    }

def generate_reasons(analysis, classification, confidence):
    """Compiles descriptive warning reasons explaining the classification."""
    reasons = []
    
    # Structural anomalies
    if analysis['uppercase_ratio'] > 0.25 and len(analysis['suspicious_keywords']) > 0:
        reasons.append(f"Excessive use of CAPITAL letters ({analysis['uppercase_ratio']*100:.1f}%) suggests a shouting/urgent tone.")
    
    if analysis['exclamation_count'] > 3:
        reasons.append(f"High frequency of exclamation marks ({analysis['exclamation_count']} detected) indicates artificial excitement.")
        
    # Content anomalies
    if len(analysis['detected_links']) > 0:
        reasons.append(f"Contains suspicious hyperlink(s) or domain pointers ({len(analysis['detected_links'])} unique links found).")
        
    if len(analysis['suspicious_keywords']) > 0:
        reasons.append(f"Contains classic spam warning keywords: {', '.join(analysis['suspicious_keywords'])}")
        
    if len(analysis['promotional_flags']) > 0:
        reasons.append(f"Contains promotional sales/marketing call-to-actions: {', '.join(analysis['promotional_flags'])}")
        
    if analysis['urgency_score'] > 1:
        reasons.append(f"Frequent urgency language ({analysis['urgency_score']} occurrences of urgency keywords).")
        
    # Fallback/Safe metrics
    if not reasons:
        if classification == "ham":
            reasons.append("Email displays natural capitalization patterns and lacks suspicious marketing triggers.")
        else:
            reasons.append(f"Classified as spam based on statistical vocabulary profile (Confidence: {confidence*100:.1f}%).")
            
    return reasons

def generate_highlighted_text(text, analysis):
    """
    Returns an HTML highlighted version of the text.
    Combines all detected indicator words and wraps them in <mark class="highlight-risky">...</mark> tags.
    """
    escaped_text = html.escape(text)
    
    # Collect all items to highlight (deduplicate)
    items = set()
    items.update(analysis['suspicious_keywords'])
    items.update(analysis['detected_links'])
    items.update(analysis['detected_urgency_words'])
    items.update(analysis['promotional_flags'])
    
    items_to_highlight = {str(item) for item in items if item}
    
    if not items_to_highlight:
        return escaped_text
        
    # Sort by length descending to prevent shorter substrings matching inside longer phrases
    sorted_items = sorted(list(items_to_highlight), key=len, reverse=True)
    
    # Build regex pattern
    escaped_patterns = [re.escape(item) for item in sorted_items]
    pattern_str = "|".join(escaped_patterns)
    
    try:
        def repl(match):
            return f'<mark class="highlight-risky">{match.group(0)}</mark>'
        highlighted = re.sub(f'({pattern_str})', repl, escaped_text, flags=re.IGNORECASE)
        return highlighted
    except Exception:
        return escaped_text

def explain_prediction(text, model, vectorizer):
    """
    Runs model classification and returns a comprehensive explainability dictionary.
    
    Returns:
        dict: Contains classification, confidence, reasons, indicators, and HTML highlights.
    """
    # 1. Analyze indicators
    analysis = analyze_spam_indicators(text)
    
    # 2. Match model expected features size
    expected_features = getattr(model, "n_features_in_", 0)
    
    if expected_features > 5000:
        # Preprocess text
        cleaned_text = clean_text_for_inference(text)
        X_tfidf = vectorizer.transform([cleaned_text])
        
        # Combined stats
        url_count = len(analysis['detected_links'])
        uppercase_ratio = analysis['uppercase_ratio']
        exclamation_count = analysis['exclamation_count']
        text_length = len(text)
        word_count = len(text.split())
        
        handcrafted = np.array([[url_count, uppercase_ratio, exclamation_count, text_length, word_count]])
        handcrafted_sparse = sp.csr_matrix(handcrafted)
        X_test = sp.hstack([X_tfidf, handcrafted_sparse], format='csr')
    else:
        X_test = vectorizer.transform([text])
        
    # Predict class
    pred_class_id = int(model.predict(X_test)[0])
    classification = "spam" if pred_class_id == 1 else "ham"
    
    # Calculate confidence
    probs = model.predict_proba(X_test)[0]
    confidence = float(probs[pred_class_id])
    
    # 3. Generate explanation text
    reasons = generate_reasons(analysis, classification, confidence)
    
    # 4. Generate highlighted HTML version of body
    highlighted_words = generate_highlighted_text(text, analysis)
    
    return {
        "classification": classification,
        "confidence": confidence,
        "reasons": reasons,
        "suspicious_keywords": analysis['suspicious_keywords'],
        "detected_links": analysis['detected_links'],
        "urgency_score": analysis['urgency_score'],
        "uppercase_ratio": analysis['uppercase_ratio'],
        "exclamation_count": analysis['exclamation_count'],
        "promotional_flags": analysis['promotional_flags'],
        "highlighted_words": highlighted_words
    }

def main():
    print("="*60)
    print(" MailNest Explainable AI (XAI) Diagnostics ")
    print("="*60)
    
    try:
        model, vectorizer = load_classifier()
        print("[+] Classifier model and vectorizer loaded successfully.")
    except Exception as e:
        print(f"[!] Error loading classifier: {e}")
        return
        
    # Sample Test Email
    sample_text = (
        "Subject: Urgent! Claim your free gift reward now!\n\n"
        "DEAR VALUED CUSTOMER, congratulations! You have been selected as our weekly winner "
        "of a $5,000 cash prize bonus! Click here to claim your reward immediately: http://www.freegiftspam.com/win\n"
        "Hurry, this exclusive deal expires today! Act fast!"
    )
    
    print("\n[*] Analyzing Sample Test Email...")
    explanation = explain_prediction(sample_text, model, vectorizer)
    
    print("\n" + "="*50)
    print(" DIAGNOSTIC ANALYSIS RESULTS ")
    print("="*50)
    print(f" Classification   : {explanation['classification'].upper()}")
    print(f" Confidence       : {explanation['confidence']*100:.2f}%")
    print(f" Exclamations     : {explanation['exclamation_count']}")
    print(f" Uppercase Ratio  : {explanation['uppercase_ratio']*100:.2f}%")
    print(f" Urgency Score    : {explanation['urgency_score']}")
    print(f" Detected Keywords: {explanation['suspicious_keywords']}")
    print(f" Detected Links   : {explanation['detected_links']}")
    print(f" Promo Flags      : {explanation['promotional_flags']}")
    
    print("\nWarning Reasons:")
    for i, reason in enumerate(explanation['reasons'], 1):
        print(f"  {i}. {reason}")
        
    print("\nHighlighted HTML Preview:")
    print(explanation['highlighted_words'][:450] + "...")
    print("="*50)

if __name__ == '__main__':
    main()
