import os
import csv
import pickle
import re
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB

MODEL_PATH = os.path.join(os.path.dirname(__file__), 'model.pkl')
VECTORIZER_PATH = os.path.join(os.path.dirname(__file__), 'vectorizer.pkl')
DATASET_PATH = os.path.join(os.path.dirname(__file__), 'spam.csv')

_model = None
_vectorizer = None
_lemmatizer = None
_stopwords = None

def init_model(force_train=False):
    """
    Initializes the classification model by loading cached pkl files 
    or training a new model if caches are missing.
    """
    global _model, _vectorizer
    
    if not force_train and os.path.exists(MODEL_PATH) and os.path.exists(VECTORIZER_PATH):
        try:
            with open(MODEL_PATH, 'rb') as f:
                _model = pickle.load(f)
            with open(VECTORIZER_PATH, 'rb') as f:
                _vectorizer = pickle.load(f)
            print("Loaded cached classifier model.")
            return
        except Exception as e:
            print(f"Error loading cached model: {e}. Retraining...")

    # Train model
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Spam dataset not found at {DATASET_PATH}. Cannot train model.")
        
    print("Training new classifier model on spam.csv dataset...")
    texts = []
    labels = []
    
    with open(DATASET_PATH, 'r', encoding='latin-1') as f:
        reader = csv.reader(f)
        # Skip header if it exists
        try:
            header = next(reader)
        except StopIteration:
            raise ValueError("Empty dataset file.")
            
        for row in reader:
            if len(row) >= 2:
                labels.append(row[0].strip().lower())
                texts.append(row[1])

    # Convert labels to binary (1 for spam, 0 for ham)
    y = [1 if label == 'spam' else 0 for label in labels]
    
    vectorizer = TfidfVectorizer(stop_words='english', max_features=3000)
    X = vectorizer.fit_transform(texts)
    
    model = MultinomialNB()
    model.fit(X, y)
    
    # Cache to disk
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)
    with open(VECTORIZER_PATH, 'wb') as f:
        pickle.dump(vectorizer, f)
        
    _model = model
    _vectorizer = vectorizer
    print("Model training complete. Cached to disk.")

def extract_indicators(text):
    """
    Analyzes the message text and extracts lists of potential warning signs.
    """
    indicators = []
    text_lower = text.lower()
    
    # 1. Suspicious Link Check
    if re.search(r'(https?://|www\.|click\s+here|click\s+below|visit\s+link|link\s+below)', text_lower):
        indicators.append("Suspicious Link")
        
    # 2. Urgent Call to Action Check
    if re.search(r'(urgent|immediate|act\s+now|action\s+required|call\s+now|hurry|last\s+chance|expires)', text_lower):
        indicators.append("Urgent Tone")
        
    # 3. Financial Hooks Check
    if re.search(r'(win|free|cash|prize|money|award|claim|dollar|\$|credit\s+card|offer|bonus|guaranteed)', text_lower):
        indicators.append("Financial Hook")
        
    # 4. Generic Salutations Check
    if re.search(r'(dear\s+customer|dear\s+friend|sir/madam|valued\s+user|dear\s+user)', text_lower):
        indicators.append("Generic Greeting")

    # 5. Overuse of capital letters
    caps_ratio = sum(1 for c in text if c.isupper()) / (len(text) + 1)
    if caps_ratio > 0.3 and len(text) > 20:
        indicators.append("SHOUTING TONE")

    if not indicators:
        indicators.append("Clean Structure")
        
    return indicators

def clean_text_for_inference(text):
    """Clean text for the new model vocabulary (removes punctuation, lowercases)."""
    if not isinstance(text, str):
        return ""
    text_clean = text.lower()
    text_clean = re.sub(r'[^a-z\s]', ' ', text_clean)
    text_clean = re.sub(r'\s+', ' ', text_clean).strip()
    
    try:
        from nltk.tokenize import word_tokenize
        from nltk.corpus import stopwords
        from nltk.stem import WordNetLemmatizer
        
        global _lemmatizer, _stopwords
        if _lemmatizer is None:
            _lemmatizer = WordNetLemmatizer()
            _stopwords = set(stopwords.words('english'))
            
        tokens = word_tokenize(text_clean)
        processed = []
        for t in tokens:
            if t not in _stopwords and len(t) > 1:
                processed.append(_lemmatizer.lemmatize(t))
        return " ".join(processed)
    except Exception:
        return text_clean

def predict_message(text):
    """
    Runs classification inference and extracts metadata.
    """
    global _model, _vectorizer
    if _model is None or _vectorizer is None:
        init_model()
        
    # Check expected features in loaded model
    expected_features = getattr(_model, "n_features_in_", 0)
    
    if expected_features > 5000:
        cleaned_text = clean_text_for_inference(text)
        X_tfidf = _vectorizer.transform([cleaned_text])
        
        # Extract features
        url_regex = r'(https?://|www\.|click\s+here|click\s+below|visit\s+link|link\s+below|\b\S+\.(?:com|net|org)\b)'
        url_count = len(re.findall(url_regex, text.lower()))
        uppercase_ratio = sum(1 for c in text if c.isupper()) / (len(text) + 1)
        exclamation_count = text.count('!')
        text_length = len(text)
        word_count = len(text.split())
        
        # Combine TF-IDF and handcrafted features
        handcrafted = np.array([[url_count, uppercase_ratio, exclamation_count, text_length, word_count]])
        handcrafted_sparse = sp.csr_matrix(handcrafted)
        X_test = sp.hstack([X_tfidf, handcrafted_sparse], format='csr')
    else:
        X_test = _vectorizer.transform([text])
        
    pred_class_id = int(_model.predict(X_test)[0])
    pred_label = "spam" if pred_class_id == 1 else "ham"
    
    # Get probabilities
    probs = _model.predict_proba(X_test)[0]
    confidence = float(probs[pred_class_id])
    
    # Extract indicators
    indicators = extract_indicators(text)
    
    return {
        "prediction": pred_label,
        "confidence": confidence,
        "indicators": indicators
    }

def predict_probability_spam(text):
    """
    Returns the raw spam probability for the input text, 
    properly handling different model shapes.
    """
    global _model, _vectorizer
    if _model is None or _vectorizer is None:
        init_model()
        
    expected_features = getattr(_model, "n_features_in_", 0)
    
    if expected_features > 5000:
        cleaned_text = clean_text_for_inference(text)
        X_tfidf = _vectorizer.transform([cleaned_text])
        
        # Extract features
        url_regex = r'(https?://|www\.|click\s+here|click\s+below|visit\s+link|link\s+below|\b\S+\.(?:com|net|org)\b)'
        url_count = len(re.findall(url_regex, text.lower()))
        uppercase_ratio = sum(1 for c in text if c.isupper()) / (len(text) + 1)
        exclamation_count = text.count('!')
        text_length = len(text)
        word_count = len(text.split())
        
        # Combine TF-IDF and handcrafted features
        handcrafted = np.array([[url_count, uppercase_ratio, exclamation_count, text_length, word_count]])
        handcrafted_sparse = sp.csr_matrix(handcrafted)
        X_test = sp.hstack([X_tfidf, handcrafted_sparse], format='csr')
    else:
        X_test = _vectorizer.transform([text])
        
    probs = _model.predict_proba(X_test)[0]
    return float(probs[1])
