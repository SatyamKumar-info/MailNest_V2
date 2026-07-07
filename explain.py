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
    raw_links = re.findall(link_pattern, text.lower())
    detected_links = []
    for link in raw_links:
        cleaned = link
        while cleaned and cleaned[-1] in '.,;:!?)"\'':
            cleaned = cleaned[:-1]
        while cleaned and cleaned[0] in '("':
            cleaned = cleaned[1:]
        if '@' not in cleaned and cleaned:
            detected_links.append(cleaned)
    detected_links = list(set(detected_links))
    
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


def get_nb_debug_info(text, model, vectorizer, sensitivity=0.5, threat_scores=None, phishing_result=None, security_report=None, sender=None, attachment_result=None):
    """
    Constructs the full developer debug details, including ML Naive Bayes contributions,
    heuristic scores, decision trace, and potential false positive flag.
    """
    expected_features = getattr(model, "n_features_in_", 0)
    if expected_features > 5000:
        cleaned_text = clean_text_for_inference(text)
        X_tfidf = vectorizer.transform([cleaned_text])
        
        analysis = analyze_spam_indicators(text)
        url_count = len(analysis['detected_links'])
        uppercase_ratio = analysis['uppercase_ratio']
        exclamation_count = analysis['exclamation_count']
        text_length = len(text)
        word_count = len(text.split())
        
        import numpy as np
        import scipy.sparse as sp
        handcrafted = np.array([[url_count, uppercase_ratio, exclamation_count, text_length, word_count]])
        handcrafted_sparse = sp.csr_matrix(handcrafted)
        X_test = sp.hstack([X_tfidf, handcrafted_sparse], format='csr')
    else:
        X_test = vectorizer.transform([text])
        
    probs = model.predict_proba(X_test)[0]
    prob_ham = float(probs[0])
    prob_spam = float(probs[1])
    
    feature_names = list(vectorizer.get_feature_names_out())
    if expected_features > len(feature_names):
        feature_names += ["url_count", "uppercase_ratio", "exclamation_count", "text_length", "word_count"]
        
    coo = X_test.tocoo()
    contributions = []
    
    for idx, val in zip(coo.col, coo.data):
        if idx >= len(feature_names):
            continue
        word = feature_names[idx]
        log_prob_spam = float(model.feature_log_prob_[1, idx])
        log_prob_ham = float(model.feature_log_prob_[0, idx])
        log_prob_contrib = float(val * log_prob_spam)
        weight = float(val * (log_prob_spam - log_prob_ham))
        
        contributions.append({
            "word": word,
            "tfidf": float(val),
            "log_prob_contrib": log_prob_contrib,
            "weight": weight
        })
        
    contributions.sort(key=lambda x: x["weight"], reverse=True)
    top_15 = contributions[:15]
    
    t_scores = threat_scores or {}
    urgency_val = float(t_scores.get('urgency', 12.0))
    promo_val = float(t_scores.get('promo', 10.0))
    domain_val = float(t_scores.get('domain', 15.0))
    
    p_result = phishing_result or {}
    url_risk = float(p_result.get('overall_risk', 0.0))
    
    sec_report = security_report or {}
    behavior_score = float(sec_report.get('risk_breakdown', {}).get('behavior', 0.0))
    
    letters = re.sub(r'[^a-zA-Z]', '', text)
    uppercase_ratio = 0.0
    if len(letters) > 15:
        uppercase = sum(1 for c in letters if c.isupper())
        uppercase_ratio = uppercase / len(letters)
    uppercase_score = min(45.0, (uppercase_ratio - 0.30) * 100) if uppercase_ratio > 0.30 else 0.0
    
    trusted_domain_status = False
    if phishing_result and phishing_result.get('reports'):
        for rep in phishing_result['reports']:
            if rep.get('trusted_domain', {}).get('trusted'):
                trusted_domain_status = True
                break
                
    no_urgency = (urgency_val <= 20)
    no_promo = (promo_val <= 15)
    no_suspicious_domain = (domain_val <= 30)
    
    is_false_positive = (
        trusted_domain_status and
        no_urgency and
        no_promo and
        no_suspicious_domain and
        (prob_spam >= 0.70)
    )
    sender_domain = ""
    trusted_sender = "No"
    if sender:
        if "@" in sender:
            sender_domain = sender.split("@")[-1].strip().lower()
        else:
            sender_domain = sender.strip().lower()
        if sender_domain:
            from sender_reputation import is_trusted_sender
            trusted_sender = "Yes" if is_trusted_sender(sender_domain) else "No"

    from entity_extractor import extract_urls, extract_emails
    clean_urls = extract_urls(text)
    extracted_urls_count = len(clean_urls)
    ignored_emails = extract_emails(text)
    threshold = float(1.0 - sensitivity)

    # Build threat_factor_trace
    urgency_words = ['urgent', 'immediate', 'act now', 'expires', 'fast', 'quick', 'hurry', 'limited time', 'now', 'instant']
    urgency_keywords_count = sum(text.lower().count(w) for w in urgency_words)
    has_urgency_modifiers = any(w in text.lower() for w in ['deadline', 'warning', 'critical'])
    urgency_source_str = f"Found {urgency_keywords_count} urgency keywords"
    if has_urgency_modifiers:
        urgency_source_str += " + urgency modifier ('deadline'/'warning'/'critical' fallback)"
    urgency_source_str += f" (mapped to {int(t_scores.get('urgency', 0))}%)"

    promo_words = ['free', 'cash', 'prize', 'win', 'promo', 'claim', 'offer', 'discount', 'reward', 'money', 'bonus', 'gift']
    found_promo_words = [w for w in promo_words if w in text.lower()]
    
    sender_trust_str = "Unknown"
    if sender:
        from sender_reputation import is_trusted_sender
        sender_clean = sender.strip().lower()
        if '@' in sender_clean:
            sender_dom = sender_clean.split('@')[-1]
        else:
            sender_dom = sender_clean
        if is_trusted_sender(sender_dom):
            sender_trust_str = f"Trusted ({sender_dom})"
        else:
            sender_trust_str = f"Untrusted ({sender_dom})"
            
    highest_url_risk = 0
    url_risk_level = "Safe"
    if p_result and p_result.get('reports'):
        highest_url_risk = p_result.get('highest_risk', 0)
        url_risk_level = p_result.get('overall_level', 'Safe')
    url_risk_str = f"Highest Risk Score: {highest_url_risk} ({url_risk_level})"
    
    attachment_risk_str = "No attachment"
    if attachment_result and attachment_result.get('filename'):
        attachment_risk_str = f"Risk Score: {attachment_result.get('risk_score', 0)} ({attachment_result.get('risk_level', 'Safe')})"
        
    threat_factor_trace = {
        "urgency_source": urgency_source_str,
        "promo_keywords": found_promo_words,
        "sender_trust": sender_trust_str,
        "url_risk": url_risk_str,
        "attachment_risk": attachment_risk_str,
        "behavior_score": behavior_score
    }

    return {
        "spam_probability": prob_spam,
        "ham_probability": prob_ham,
        "top_features": top_15,
        "heuristic_scores": {
            "url_score": url_risk,
            "uppercase_score": uppercase_score,
            "urgency_score": urgency_val,
            "promotion_score": promo_val,
            "sender_score": domain_val,
            "behavior_score": behavior_score
        },
        "threshold": threshold,
        "trusted_domain_status": "Yes" if trusted_domain_status else "No",
        "potential_false_positive": "Yes" if is_false_positive else "No",
        "sender_domain": sender_domain,
        "trusted_sender": trusted_sender,
        "extracted_urls_count": extracted_urls_count,
        "detected_urls": clean_urls,
        "ignored_emails": ignored_emails,
        "threat_factor_trace": threat_factor_trace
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
