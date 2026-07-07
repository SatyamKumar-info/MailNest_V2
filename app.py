"""
MailNest - AI Spam Email Classifier
Flask Web Application

This is the main entry point for the MailNest web application. It sets up 
routes for the landing page, user registration/authentication, the classification 
dashboard, scan history, security analytics, project information, and account settings.

It integrates explainable AI spam analysis from explain.py and persists user data 
and history in the SQLite database 'smc.db'.
"""

import os
import csv
import sqlite3
import json
import html
import re
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from flask import Flask, render_template, request, jsonify, session, redirect, url_for, flash
from werkzeug.security import generate_password_hash, check_password_hash

# Import model explainability functions
import explain

# --- Phishing Detection Integration ---
import phishing_detector
import security_intelligence
import entity_extractor
# --- End Phishing Detection Integration ---
import confidence_calibrator
import attachment_detector

app = Flask(__name__)
app.secret_key = 'mailnest_botanical_cozy_secret_key'
app.config['SHOW_DEBUG_PANEL'] = os.environ.get('SHOW_DEBUG_PANEL', 'True').lower() == 'true'
app.config['DEBUG_XAI'] = os.environ.get('DEBUG_XAI', 'True').lower() == 'true'
DATABASE = os.path.join(os.path.dirname(__file__), 'smc.db')
FEEDBACK_DIR = os.path.join(os.path.dirname(__file__), 'feedback')
FEEDBACK_CSV = os.path.join(FEEDBACK_DIR, 'corrections.csv')
os.makedirs(FEEDBACK_DIR, exist_ok=True)

SUSPICIOUS_KEYWORDS = (
    'urgent', 'immediate', 'click', 'claim', 'free', 'cash', 'prize', 'win',
    'winner', 'bonus', 'gift', 'offer', 'limited', 'verify', 'password',
    'account', 'suspended', 'expired', 'login', 'bank', 'refund', 'reward',
    'congratulations', 'act', 'now', 'exclusive', 'deal', 'discount'
)

# Load the trained model and vectorizer on startup
try:
    model, vectorizer = explain.load_classifier()
    print("[+] Successfully loaded classifier model and vectorizer for MailNest.")
except Exception as e:
    print(f"[!] Warning: Classifier files could not be loaded: {e}")
    model, vectorizer = None, None

def get_db():
    """Establishes connection to the SQLite database."""
    conn = sqlite3.connect(DATABASE)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the database schema for smc.db."""
    with get_db() as db:
        db.execute('''
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                fullname TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        ''')
        db.execute('''
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                message_text TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                indicators TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                feedback TEXT,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            )
        ''')
        db.execute('''
            CREATE TABLE IF NOT EXISTS history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER,
                email_text TEXT NOT NULL,
                prediction TEXT NOT NULL,
                confidence REAL NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            )
        ''')
        db.execute('''
            CREATE TABLE IF NOT EXISTS settings (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER UNIQUE NOT NULL,
                sensitivity REAL DEFAULT 0.5,
                notify INTEGER DEFAULT 1,
                FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
            )
        ''')
        db.execute('''
            CREATE TABLE IF NOT EXISTS feedback (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                prediction_id INTEGER,
                email_text TEXT NOT NULL,
                predicted_label TEXT NOT NULL,
                corrected_label TEXT NOT NULL,
                timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (prediction_id) REFERENCES predictions (id) ON DELETE SET NULL
            )
        ''')
        db.commit()

    # Safe migration: add prediction_id column to feedback table if missing
    with get_db() as db:
        cols = [r[1] for r in db.execute('PRAGMA table_info(feedback)')]
        if 'prediction_id' not in cols:
            db.execute('ALTER TABLE feedback ADD COLUMN prediction_id INTEGER REFERENCES predictions(id) ON DELETE SET NULL')
            db.commit()

    # Safe migration: add user_id column to history table if missing
    with get_db() as db:
        cols = [r[1] for r in db.execute('PRAGMA table_info(history)')]
        if 'user_id' not in cols:
            db.execute('ALTER TABLE history ADD COLUMN user_id INTEGER REFERENCES users(id) ON DELETE CASCADE')
            db.commit()


# Ensure database is initialized on startup
init_db()

@app.context_processor
def inject_user():
    """Context processor to inject current authenticated user into Jinja templates."""
    user = None
    if 'user_id' in session:
        conn = get_db()
        user = conn.execute('SELECT * FROM users WHERE id = ?', (session['user_id'],)).fetchone()
        conn.close()
    return dict(current_user=user)

def is_ajax():
    """Helper to detect AJAX requests."""
    return request.headers.get('X-Requested-With') == 'XMLHttpRequest'

def save_history_record(user_id, email_text, prediction, confidence):
    """Persists a compact prediction history record."""
    with get_db() as conn:
        conn.execute(
            '''INSERT INTO history (user_id, email_text, prediction, confidence)
               VALUES (?, ?, ?, ?)''',
            (user_id, email_text, prediction, confidence)
        )
        conn.commit()

def fetch_history_records(user_id=None, keyword='', prediction_filter='all'):
    """Fetches prediction history from SQLite with optional filters."""
    filters = []
    params = []

    if user_id is not None:
        filters.append('user_id = ?')
        params.append(user_id)
    else:
        filters.append('user_id IS NULL')

    if keyword:
        filters.append('LOWER(email_text) LIKE ?')
        params.append(f'%{keyword.lower()}%')

    if prediction_filter in ('spam', 'ham'):
        filters.append('LOWER(prediction) = ?')
        params.append(prediction_filter)

    query = '''
        SELECT id, email_text, prediction, confidence, timestamp
        FROM history
    '''
    if filters:
        query += ' WHERE ' + ' AND '.join(filters)
    query += ' ORDER BY timestamp DESC, id DESC'

    with get_db() as conn:
        return conn.execute(query, params).fetchall()

def format_history_record(record):
    """Converts a history row into template-ready display data."""
    try:
        dt = datetime.strptime(record['timestamp'], '%Y-%m-%d %H:%M:%S')
        date_str = dt.strftime('%B %d, %Y - %I:%M %p')
    except Exception:
        date_str = record['timestamp']

    confidence = float(record['confidence'])
    if confidence <= 1:
        confidence *= 100

    return {
        'id': record['id'],
        'email_text': record['email_text'],
        'prediction': record['prediction'].lower(),
        'confidence': round(confidence, 1),
        'timestamp': date_str,
    }

def fetch_all_history_records(user_id=None):
    """Fetches all prediction history rows for analytics."""
    with get_db() as conn:
        if user_id is not None:
            return conn.execute(
                '''SELECT id, email_text, prediction, confidence, timestamp
                   FROM history
                   WHERE user_id = ?
                   ORDER BY timestamp ASC, id ASC''',
                (user_id,)
            ).fetchall()
        else:
            return conn.execute(
                '''SELECT id, email_text, prediction, confidence, timestamp
                   FROM history
                   WHERE user_id IS NULL
                   ORDER BY timestamp ASC, id ASC'''
            ).fetchall()

def normalize_confidence(confidence):
    """Normalizes confidence values to a 0-100 percentage."""
    value = float(confidence or 0)
    if value <= 1:
        value *= 100
    return value

def extract_suspicious_keyword_counts(records):
    """Counts suspicious vocabulary occurrences in email history text."""
    counter = Counter()
    suspicious_set = set(SUSPICIOUS_KEYWORDS)

    for record in records:
        words = re.findall(r"[a-z0-9']+", record['email_text'].lower())
        for word in words:
            if word in suspicious_set:
                counter[word] += 1

    return [
        {'word': word, 'count': count}
        for word, count in counter.most_common(10)
    ]

def build_spam_trend(records):
    """Builds daily spam counts for the line chart."""
    spam_by_day = defaultdict(int)
    all_days = []

    for record in records:
        raw_timestamp = record['timestamp'] or ''
        day = raw_timestamp.split(' ')[0]
        try:
            parsed_day = datetime.strptime(day, '%Y-%m-%d')
        except ValueError:
            continue

        all_days.append(parsed_day)
        if record['prediction'].lower() == 'spam':
            spam_by_day[day] += 1

    if not all_days:
        return {'labels': [], 'values': []}

    start_day = min(all_days)
    end_day = max(all_days)
    labels = []
    values = []

    current_day = start_day
    while current_day <= end_day:
        key = current_day.strftime('%Y-%m-%d')
        labels.append(current_day.strftime('%b %d'))
        values.append(spam_by_day[key])
        current_day += timedelta(days=1)

    return {'labels': labels, 'values': values}

def build_analytics_summary(records):
    """Calculates dashboard metrics and Chart.js datasets from history."""
    total = len(records)
    spam_count = sum(1 for row in records if row['prediction'].lower() == 'spam')
    ham_count = sum(1 for row in records if row['prediction'].lower() == 'ham')
    spam_percentage = round((spam_count / total * 100), 1) if total else 0
    ham_percentage = round((ham_count / total * 100), 1) if total else 0
    average_confidence = round(
        sum(normalize_confidence(row['confidence']) for row in records) / total,
        1
    ) if total else 0

    suspicious_keywords = extract_suspicious_keyword_counts(records)
    spam_trend = build_spam_trend(records)

    return {
        'total': total,
        'spam_count': spam_count,
        'ham_count': ham_count,
        'average_confidence': average_confidence,
        'suspicious_keywords': suspicious_keywords,
        'spam_percentage': spam_percentage,
        'ham_percentage': ham_percentage,
        'pie_chart': {
            'labels': ['Spam', 'Ham'],
            'values': [spam_count, ham_count],
        },
        'bar_chart': {
            'labels': [item['word'] for item in suspicious_keywords],
            'values': [item['count'] for item in suspicious_keywords],
        },
        'line_chart': spam_trend,
    }

def calculate_threat_scores(sender, subject, body, phishing_result=None, attachment_result=None):
    """Computes heuristic threat percentages for UI progress indicators."""
    text = f"{sender} {subject} {body}".lower()
    
    # 1. Urgency Score
    urgency_words = ['urgent', 'immediate', 'act now', 'expires', 'fast', 'quick', 'hurry', 'limited time', 'now', 'instant']
    urgency_score = min(sum(text.count(w) for w in urgency_words) * 20, 100)
    if not urgency_score and any(w in text for w in ['deadline', 'warning', 'critical']):
        urgency_score = 40
        
    # 2. Suspicious Links Score
    links_score = 0
    # Determine URL risk using phishing_detector reports
    if phishing_result and phishing_result.get('reports'):
        all_trusted = all(rep.get('trusted_domain', {}).get('trusted') for rep in phishing_result['reports'])
        if all_trusted:
            links_score = 0
        else:
            overall_level = phishing_result.get('overall_level', 'Safe')
            if overall_level == 'Safe':
                links_score = 10
            elif overall_level == 'Low':
                links_score = 30
            elif overall_level == 'Medium':
                links_score = 50
            elif overall_level == 'High':
                links_score = 75
            elif overall_level == 'Critical':
                links_score = 100
    else:
        # Fallback if phishing_result is not passed (e.g. in legacy tests)
        extracted_urls = entity_extractor.extract_urls(text)
        if extracted_urls:
            links_score = 50
            if any(any(s in u.lower() for s in ['bit.ly', 'tinyurl', 't.co', 'freegift']) for u in extracted_urls) or 'click here' in text:
                links_score = 95
            
    # 3. Unknown Domain Score
    # Trusted sender
    from sender_reputation import is_trusted_sender
    sender_trusted = False
    sender_domain = ""
    if sender:
        parts = sender.split('@')
        if len(parts) > 1:
            sender_domain = parts[1].strip().lower()
            if is_trusted_sender(sender_domain):
                sender_trusted = True
        else:
            sender_domain = sender.strip().lower()
            if is_trusted_sender(sender_domain):
                sender_trusted = True

    # Trusted URL domain
    url_trusted = False
    if phishing_result and phishing_result.get('reports'):
        for rep in phishing_result['reports']:
            if rep.get('trusted_domain', {}).get('trusted'):
                url_trusted = True
                break

    if sender_trusted or url_trusted:
        domain_score = 0
    else:
        # Check known malicious indicators
        has_malicious_indicators = False
        if phishing_result:
            if phishing_result.get('dangerous_urls', 0) > 0:
                has_malicious_indicators = True
            if phishing_result.get('overall_level') in ['High', 'Critical']:
                has_malicious_indicators = True
        if attachment_result and attachment_result.get('risk_level') in ['High', 'Critical']:
            has_malicious_indicators = True

        if has_malicious_indicators:
            domain_score = 100
        else:
            # Check suspicious domain TLD or brand impersonation
            sender_domain_suspicious = False
            if sender_domain:
                sender_tld = sender_domain.split('.')[-1]
                from security_intelligence import SUSPICIOUS_TLDS, POPULAR_BRANDS
                from phishing_detector import check_brand_impersonation
                impersonated, _ = check_brand_impersonation(sender_domain, POPULAR_BRANDS)
                if sender_tld in SUSPICIOUS_TLDS or impersonated:
                    sender_domain_suspicious = True
            
            if sender_domain_suspicious:
                domain_score = 80
            else:
                domain_score = 50  # Unknown sender moderate value

    # 4. Promotional Wording Score
    promo_words = ['free', 'cash', 'prize', 'win', 'promo', 'claim', 'offer', 'discount', 'reward', 'money', 'bonus', 'gift']
    unique_promo_count = sum(1 for w in promo_words if w in text)
    promo_score = min(unique_promo_count * 20, 100)
    
    # 5. Behavior Score
    behavior_score = 0
    if sender_domain:
        from security_intelligence import SUSPICIOUS_TLDS, POPULAR_BRANDS
        sender_tld = sender_domain.split('.')[-1]
        if sender_tld in SUSPICIOUS_TLDS:
            behavior_score += 40
        from phishing_detector import check_brand_impersonation
        impersonated, _ = check_brand_impersonation(sender_domain, POPULAR_BRANDS)
        if impersonated:
            behavior_score += 70
        if sender:
            username = sender.split('@')[0] if '@' in sender else sender
            if any(term in username.lower() for term in ['support', 'admin', 'secure', 'update', 'service', 'verify']):
                behavior_score += 25
                
    letters = re.sub(r'[^a-zA-Z]', '', body or '')
    if len(letters) > 15:
        uppercase = sum(1 for c in letters if c.isupper())
        ratio = uppercase / len(letters)
        if ratio > 0.30:
            behavior_score += min(45, (ratio - 0.30) * 100)
            
    behavior_score = min(100, int(round(behavior_score)))

    # 6. Attachment Risk
    attachment_score = None
    if attachment_result and attachment_result.get('filename'):
        attachment_score = attachment_result.get('risk_score', 0)

    return {
        "urgency": urgency_score,
        "links": links_score,
        "domain": domain_score,
        "promo": promo_score,
        "behavior": behavior_score,
        "attachment": attachment_score
    }

# --- Core Web Page Routes ---

@app.route('/')
def landing():
    """Renders the MailNest welcome landing page."""
    return render_template('home.html')

@app.route('/signin', methods=['GET', 'POST'])
def signin():
    """Authenticates users and starts a session."""
    if 'user_id' in session:
        return redirect(url_for('classifier'))
        
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        
        if not username or not password:
            flash('Please enter both username and password.', 'error')
            return render_template('signin.html')
            
        conn = get_db()
        user = conn.execute('SELECT * FROM users WHERE username = ?', (username,)).fetchone()
        conn.close()
        
        if user and check_password_hash(user['password_hash'], password):
            session['user_id'] = user['id']
            flash(f'Welcome back, {user["fullname"]}!', 'success')
            return redirect(url_for('classifier'))
        else:
            flash('Invalid username or password.', 'error')
            
    return render_template('signin.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    """Delegates to signin without redirect to preserve credentials."""
    return signin()

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    """Registers a new user account with default settings."""
    if 'user_id' in session:
        return redirect(url_for('classifier'))
        
    if request.method == 'POST':
        fullname = request.form.get('fullname', '').strip()
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        
        if not fullname or not username or not password:
            flash('All registration fields are required.', 'error')
            return render_template('signup.html')

        if len(password) < 6:
            flash('Password must be at least 6 characters long.', 'error')
            return render_template('signup.html')
            
        conn = get_db()
        existing_user = conn.execute('SELECT id FROM users WHERE username = ?', (username,)).fetchone()
        
        if existing_user:
            conn.close()
            flash('Username is already registered.', 'error')
            return render_template('signup.html')
            
        password_hash = generate_password_hash(password)
        cursor = conn.cursor()
        cursor.execute(
            'INSERT INTO users (fullname, username, password_hash) VALUES (?, ?, ?)',
            (fullname, username, password_hash)
        )
        user_id = cursor.lastrowid
        # Create default sensitivity preferences
        cursor.execute('INSERT INTO settings (user_id) VALUES (?)', (user_id,))
        conn.commit()
        conn.close()
        
        session['user_id'] = user_id
        flash('Account successfully registered!', 'success')
        return redirect(url_for('classifier'))
        
    return render_template('signup.html')

@app.route('/logout')
def logout():
    """Clears the active session."""
    session.pop('user_id', None)
    flash('You have logged out peacefully.', 'success')
    return redirect(url_for('landing'))

@app.route('/classifier')
def classifier():
    """Renders the main email analysis form."""
    return render_template('classifier.html')

# --- Prediction & Result Processing Routes ---

@app.route('/predict', methods=['POST'])
def predict():
    """
    Handles email classification requests. Accepts manual text fields or file uploads, 
    calculates stats, adjusts prediction based on user settings, and saves history.
    """
    global model, vectorizer
    if model is None or vectorizer is None:
        try:
            model, vectorizer = explain.load_classifier()
        except Exception:
            return jsonify({"error": "Classifier model files are missing or uninitialized."}), 500
            
    # Initialize values
    sender_val = request.form.get('sender', '').strip() if request.form else ''
    subject_val = request.form.get('subject', '').strip() if request.form else ''
    
    # Identify the uploaded file
    uploaded_file = None
    if 'file_upload' in request.files and request.files['file_upload'].filename != '':
        uploaded_file = request.files['file_upload']
    elif 'attachment' in request.files and request.files['attachment'].filename != '':
        uploaded_file = request.files['attachment']
    else:
        for key, f in request.files.items():
            if f and f.filename != '':
                uploaded_file = f
                break

    processing_mode = "Attachment" # Default
    attachment_result = {
        "filename": "",
        "category": "None",
        "risk_score": 0,
        "risk_level": "Safe",
        "reasons": [],
        "recommendation": "No attachment."
    }
    message_text = ""

    if uploaded_file:
        filename = uploaded_file.filename
        ext = filename.split('.')[-1].lower() if '.' in filename else ''
        
        if ext in ['txt', 'csv']:
            # Workflow A: Email Import Mode
            processing_mode = "Email Import"
            if ext == 'txt':
                try:
                    imported_body = uploaded_file.read().decode('utf-8', errors='ignore')
                except Exception as e:
                    return jsonify({"error": f"Failed to parse text file: {str(e)}"}), 400
            else: # csv
                try:
                    content = uploaded_file.read().decode('utf-8', errors='ignore')
                    lines = content.splitlines()
                    imported_body = ""
                    if len(lines) > 1:
                        first_content = lines[1]
                        if ',' in first_content:
                            parts = first_content.split(',', 1)
                            if parts[0].strip().lower() in ['spam', 'ham', '0', '1']:
                                imported_body = parts[1].strip().strip('"')
                            else:
                                imported_body = first_content.strip().strip('"')
                        else:
                            imported_body = first_content.strip().strip('"')
                    elif len(lines) == 1:
                        imported_body = lines[0].strip()
                    else:
                        return jsonify({"error": "Uploaded CSV file contains no records."}), 400
                except Exception as e:
                    return jsonify({"error": f"Failed to parse CSV file: {str(e)}"}), 400
            
            combined_parts = []
            if sender_val:
                combined_parts.append(f"From: {sender_val}")
            if subject_val:
                combined_parts.append(f"Subject: {subject_val}")
            if imported_body:
                combined_parts.append(imported_body)
            message_text = "\n".join(combined_parts)
            
            # Do NOT run attachment detector
        else:
            # Workflow B: Attachment Mode
            processing_mode = "Attachment"
            try:
                attachment_result = attachment_detector.analyze_attachment(filename)
            except Exception as e:
                app.logger.error(f"Attachment analysis failed: {e}")
                attachment_result = {
                    "filename": filename,
                    "category": "Unknown",
                    "risk_score": 0,
                    "risk_level": "Safe",
                    "reasons": [],
                    "recommendation": "No attachment analysis available."
                }
            
            # Spam model analyzes ONLY manually entered fields
            body_val = request.form.get('message', '').strip() if request.form else ''
            combined_parts = []
            if sender_val:
                combined_parts.append(f"From: {sender_val}")
            if subject_val:
                combined_parts.append(f"Subject: {subject_val}")
            if body_val:
                combined_parts.append(body_val)
            message_text = "\n".join(combined_parts)
    else:
        # No file uploaded
        processing_mode = "Attachment"
        body_val = request.form.get('message', '').strip() if request.form else ''
        combined_parts = []
        if sender_val:
            combined_parts.append(f"From: {sender_val}")
        if subject_val:
            combined_parts.append(f"Subject: {subject_val}")
        if body_val:
            combined_parts.append(body_val)
        message_text = "\n".join(combined_parts)

    session['processing_mode'] = processing_mode

    if not message_text.strip() and not (processing_mode == 'Attachment' and uploaded_file):
        return jsonify({"error": "Please supply email text or select an upload file."}), 400
        
    # --- Phishing Detection Integration ---
    try:
        extracted_urls = entity_extractor.extract_urls(message_text)
        if extracted_urls:
            phishing_report = phishing_detector.analyze_urls(extracted_urls)
            phishing_result = {
                "overall_risk": phishing_report["overall_risk"],
                "overall_level": phishing_report["overall_level"],
                "safe_urls": len(phishing_report["safe_urls"]),
                "dangerous_urls": len(phishing_report["dangerous_urls"]),
                "highest_risk": phishing_report["highest_risk"]["risk"] if phishing_report["highest_risk"] else 0,
                "reports": phishing_report["reports"]
            }
        else:
            phishing_result = {
                "overall_risk": 0,
                "overall_level": "Safe",
                "safe_urls": 0,
                "dangerous_urls": 0,
                "highest_risk": 0,
                "reports": []
            }
    except Exception as e:
        app.logger.error(f"Phishing detection failed: {e}")
        phishing_result = {
            "overall_risk": 0,
            "overall_level": "Safe",
            "safe_urls": 0,
            "dangerous_urls": 0,
            "highest_risk": 0,
            "reports": []
        }
    # --- End Phishing Detection Integration ---
    
    # Calculate progress metrics
    threat_scores = calculate_threat_scores(
        sender_val,
        subject_val,
        message_text,
        phishing_result=phishing_result,
        attachment_result=attachment_result
    )

    # Execute Explainable AI prediction
    res = explain.explain_prediction(message_text, model, vectorizer)
    
    # Overwrite with clean actual URLs from entity_extractor
    res['detected_links'] = entity_extractor.extract_urls(message_text)
    
    # Convert explain.py output into expected UI indicators
    indicators_list = []
    if len(res['detected_links']) > 0:
        indicators_list.append("Suspicious Link")
    if res['urgency_score'] > 0:
        indicators_list.append("Urgent Tone")
    if res['uppercase_ratio'] > 0.3:
        indicators_list.append("SHOUTING TONE")
    if len(res['promotional_flags']) > 0:
        indicators_list.append("Promo Vocabulary")
    if not indicators_list:
        indicators_list.append("Clean Structure")

    # Calculate initial security report to extract behavior score
    try:
        security_report = security_intelligence.analyze_email_security(
            spam_prediction=res['classification'],
            spam_confidence=res['confidence'] * 100.0,
            threat_scores=threat_scores,
            phishing_report=phishing_result,
            indicators=indicators_list,
            sender=sender_val,
            subject=subject_val,
            email_body=message_text
        )
    except Exception as e:
        app.logger.error(f"Security Intelligence Engine failed: {e}")
        security_report = {
            "security_score": 0,
            "threat_level": "SAFE",
            "attack_type": "Normal Email",
            "summary": "Legitimate email.",
            "recommendation": "You may safely open this email.",
            "confidence": "100%",
            "priority": "Low",
            "risk_breakdown": {"spam": 0, "phishing": 0, "behavior": 0, "content": 0}
        }

    # Run Confidence Calibration Engine (post-processing confidence adjustment)
    raw_spam_prob = res['confidence'] if res['classification'] == 'spam' else (1.0 - res['confidence'])
    h_scores = {
        "urgency_score": threat_scores.get("urgency", 0),
        "promotion_score": threat_scores.get("promo", 0),
        "sender_score": threat_scores.get("domain", 0),
        "behavior_score": security_report.get("risk_breakdown", {}).get("behavior", 0)
    }
    
    calibration = confidence_calibrator.calibrate_prediction(
        raw_spam_prob,
        phishing_result=phishing_result,
        trusted_domain_result=None,
        heuristic_scores=h_scores,
        sender=sender_val,
        indicators=indicators_list
    )

    # Check custom user sensitivity if authenticated and apply to calibrated probability
    user_id = session.get('user_id')
    sensitivity = 0.5
    if user_id:
        conn = get_db()
        settings = conn.execute('SELECT sensitivity FROM settings WHERE user_id = ?', (user_id,)).fetchone()
        conn.close()
        if settings:
            sensitivity = settings['sensitivity']

    threshold = 1.0 - sensitivity
    calibrated_spam_prob = calibration["calibrated_probability"]
    
    if calibrated_spam_prob >= threshold:
        res['classification'] = 'spam'
        res['confidence'] = float(calibrated_spam_prob)
    else:
        res['classification'] = 'ham'
        res['confidence'] = float(1.0 - calibrated_spam_prob)

    # Re-calculate security report with the final calibrated values
    try:
        security_report = security_intelligence.analyze_email_security(
            spam_prediction=res['classification'],
            spam_confidence=res['confidence'] * 100.0,
            threat_scores=threat_scores,
            phishing_report=phishing_result,
            indicators=indicators_list,
            sender=sender_val,
            subject=subject_val,
            email_body=message_text
        )
    except Exception as e:
        app.logger.error(f"Security Intelligence Engine failed: {e}")

    # Calculate overall security assessment
    sec_summary = None
    try:
        import security_reasoner
        trusted_domain_status = False
        if phishing_result and phishing_result.get('reports'):
            for rep in phishing_result['reports']:
                if rep.get('trusted_domain', {}).get('trusted'):
                    trusted_domain_status = True
                    break
                    
        sec_summary = security_reasoner.generate_security_summary(
            prediction=res['classification'],
            confidence=res['confidence'] * 100.0,
            phishing_result=phishing_result,
            attachment_result=attachment_result,
            threat_scores=threat_scores,
            trusted_domain=trusted_domain_status,
            sender=sender_val,
            subject=subject_val,
            message=message_text
        )
    except Exception as e:
        app.logger.error(f"Security Reasoner Engine failed: {e}")
        
    # Persist log in SQLite smc.db
    conn = get_db()
    cursor = conn.cursor()
    cursor.execute(
        '''INSERT INTO predictions (user_id, message_text, prediction, confidence, indicators) 
           VALUES (?, ?, ?, ?, ?)''',
        (user_id, message_text, res['classification'], res['confidence'], ','.join(indicators_list))
    )
    conn.commit()
    prediction_id = cursor.lastrowid
    conn.close()
    save_history_record(user_id, message_text, res['classification'], res['confidence'])

    # Compute debug info
    debug_info = explain.get_nb_debug_info(
        message_text,
        model,
        vectorizer,
        sensitivity=sensitivity,
        threat_scores=threat_scores,
        phishing_result=phishing_result,
        security_report=security_report,
        sender=sender_val,
        attachment_result=attachment_result
    )
    debug_info['processing_mode_display'] = "Imported Email" if processing_mode == "Email Import" else "Attachment Analysis"

    # Cache full XAI payload in session so /result can render it without re-running inference
    session['last_result'] = {
        'prediction':          res['classification'],
        'confidence':          round(res['confidence'] * 100, 1),
        'reasons':             res['reasons'],
        'suspicious_keywords': res['suspicious_keywords'],
        'detected_links':      res['detected_links'],
        'urgency_score':       res['urgency_score'],
        'highlighted_body':    res['highlighted_words'],
        'indicators':          indicators_list,
        'threat_scores':       threat_scores,
        'prediction_id':       prediction_id,
        'message_text':        message_text,
        'sender':              sender_val,
        'subject':             subject_val,
        # --- Phishing Detection Integration ---
        'phishing':            phishing_result,
        # --- End Phishing Detection Integration ---
        # --- Security Intelligence Engine Integration ---
        'security':            security_report,
        # --- End Security Intelligence Engine Integration ---
        'debug_info':          debug_info,
        'calibration':         calibration,
        'attachment':          attachment_result,
        'processing_mode':     processing_mode,
        'security_summary':    sec_summary,
    }
    
    # If AJAX request, render the result card block and return JSON
    if is_ajax():
        html_content = render_template(
            'result_partial.html',
            prediction=res['classification'],
            confidence=round(res['confidence'] * 100, 1),
            reasons=res['reasons'],
            suspicious_keywords=res['suspicious_keywords'],
            detected_links=res['detected_links'],
            urgency_score=res['urgency_score'],
            indicators=indicators_list,
            message_text=message_text,
            prediction_id=prediction_id,
            threat_scores=threat_scores,
            highlighted_body=res['highlighted_words'],
            sender=sender_val,
            subject=subject_val,
            phishing=phishing_result,
            # --- Security Intelligence Engine Integration ---
            security=security_report,
            # --- End Security Intelligence Engine Integration ---
            debug_info=debug_info,
            calibration=calibration,
            attachment=attachment_result,
            security_summary=sec_summary,
        )
        return jsonify({
            "success": True,
            "prediction": res['classification'],
            "confidence": res['confidence'],
            "indicators": indicators_list,
            "prediction_id": prediction_id,
            "html": html_content,
            # --- Phishing Detection Integration ---
            "phishing": phishing_result,
            # --- End Phishing Detection Integration ---
            # --- Security Intelligence Engine Integration ---
            "security": security_report,
            # --- End Security Intelligence Engine Integration ---
            "attachment": attachment_result
        })
    else:
        # Redirect standard form submits to result route
        return redirect(url_for('result', id=prediction_id))

@app.route('/result')
def result():
    """
    Renders the full-page result view.
    Reads the XAI payload cached in session by /predict (fast path),
    or falls back to re-running explain_prediction from the DB record.
    """
    prediction_id = request.args.get('id')
    if not prediction_id:
        flash("No prediction ID was provided.", "error")
        return redirect(url_for('classifier'))

    # --- Fast path: session cache set by /predict ---
    cached = session.get('last_result', {})
    if cached and str(cached.get('prediction_id')) == str(prediction_id):
        return render_template(
            'result.html',
            prediction=cached['prediction'],
            confidence=cached['confidence'],
            reasons=cached['reasons'],
            suspicious_keywords=cached['suspicious_keywords'],
            detected_links=cached['detected_links'],
            urgency_score=cached['urgency_score'],
            indicators=cached['indicators'],
            message_text=cached['message_text'],
            prediction_id=cached['prediction_id'],
            threat_scores=cached['threat_scores'],
            highlighted_body=cached['highlighted_body'],
            sender=cached.get('sender', ''),
            subject=cached.get('subject', ''),
            # --- Phishing Detection Integration ---
            phishing=cached.get('phishing'),
            # --- End Phishing Detection Integration ---
            # --- Security Intelligence Engine Integration ---
            security=cached.get('security'),
            # --- End Security Intelligence Engine Integration ---
            debug_info=cached.get('debug_info'),
            calibration=cached.get('calibration'),
            attachment=cached.get('attachment', {
                "filename": "",
                "category": "None",
                "risk_score": 0,
                "risk_level": "Safe",
                "reasons": [],
                "recommendation": "No attachment."
            }),
            security_summary=cached.get('security_summary'),
        )

    # --- Fallback: re-run inference from DB record (e.g. direct URL access) ---
    conn = get_db()
    record = conn.execute('SELECT * FROM predictions WHERE id = ?', (prediction_id,)).fetchone()
    conn.close()

    if not record:
        flash("Scan log record not found.", "error")
        return redirect(url_for('classifier'))

    global model, vectorizer
    if model is None or vectorizer is None:
        try:
            model, vectorizer = explain.load_classifier()
        except Exception:
            flash("Classifier models are offline.", "error")
            return redirect(url_for('classifier'))

    res = explain.explain_prediction(record['message_text'], model, vectorizer)
    
    # Overwrite with clean actual URLs from entity_extractor
    res['detected_links'] = entity_extractor.extract_urls(record['message_text'])

    # Parse sender/subject from stored message_text
    sender_val, subject_val = '', ''
    for line in record['message_text'].splitlines():
        if line.lower().startswith('from:'):
            sender_val = line[5:].strip()
        elif line.lower().startswith('subject:'):
            subject_val = line[8:].strip()

    # --- Phishing Detection Integration ---
    try:
        extracted_urls = entity_extractor.extract_urls(record['message_text'])
        if extracted_urls:
            phishing_report = phishing_detector.analyze_urls(extracted_urls)
            phishing_result = {
                "overall_risk": phishing_report["overall_risk"],
                "overall_level": phishing_report["overall_level"],
                "safe_urls": len(phishing_report["safe_urls"]),
                "dangerous_urls": len(phishing_report["dangerous_urls"]),
                "highest_risk": phishing_report["highest_risk"]["risk"] if phishing_report["highest_risk"] else 0,
                "reports": phishing_report["reports"]
            }
        else:
            phishing_result = {
                "overall_risk": 0,
                "overall_level": "Safe",
                "safe_urls": 0,
                "dangerous_urls": 0,
                "highest_risk": 0,
                "reports": []
            }
    except Exception as e:
        app.logger.error(f"Phishing detection failed: {e}")
        phishing_result = {
            "overall_risk": 0,
            "overall_level": "Safe",
            "safe_urls": 0,
            "dangerous_urls": 0,
            "highest_risk": 0,
            "reports": []
        }
    # --- End Phishing Detection Integration ---

    fallback_attachment = {
        "filename": "",
        "category": "None",
        "risk_score": 0,
        "risk_level": "Safe",
        "reasons": [],
        "recommendation": "No attachment."
    }
    threat_scores = calculate_threat_scores(
        sender_val,
        subject_val,
        record['message_text'],
        phishing_result=phishing_result,
        attachment_result=fallback_attachment
    )

    # --- Security Intelligence Engine Integration ---
    try:
        security_report = security_intelligence.analyze_email_security(
            spam_prediction=record['prediction'],
            spam_confidence=record['confidence'] * 100.0,
            threat_scores=threat_scores,
            phishing_report=phishing_result,
            indicators=record['indicators'].split(',') if record['indicators'] else [],
            sender=sender_val,
            subject=subject_val,
            email_body=record['message_text']
        )
    except Exception as e:
        app.logger.error(f"Security Intelligence Engine failed: {e}")
        security_report = {
            "security_score": 0,
            "threat_level": "SAFE",
            "attack_type": "Normal Email",
            "summary": "Legitimate email.",
            "recommendation": "You may safely open this email.",
            "confidence": "100%",
            "priority": "Low",
            "risk_breakdown": {"spam": 0, "phishing": 0, "behavior": 0, "content": 0}
        }
    # --- End Security Intelligence Engine Integration ---

    # Fetch sensitivity for the current user (if logged in)
    user_id = session.get('user_id')
    sensitivity = 0.5
    if user_id:
        conn = get_db()
        settings = conn.execute('SELECT sensitivity FROM settings WHERE user_id = ?', (user_id,)).fetchone()
        conn.close()
        if settings:
            sensitivity = settings['sensitivity']

    # Re-run calibration in fallback to populate UI cards and debug panel
    raw_spam_prob = res['confidence'] if res['classification'] == 'spam' else (1.0 - res['confidence'])
    h_scores = {
        "urgency_score": threat_scores.get("urgency", 0),
        "promotion_score": threat_scores.get("promo", 0),
        "sender_score": threat_scores.get("domain", 0),
        "behavior_score": security_report.get("risk_breakdown", {}).get("behavior", 0)
    }
    indicators_list = record['indicators'].split(',') if record['indicators'] else []
    
    calibration = confidence_calibrator.calibrate_prediction(
        raw_spam_prob,
        phishing_result=phishing_result,
        trusted_domain_result=None,
        heuristic_scores=h_scores,
        sender=sender_val,
        indicators=indicators_list
    )

    # Re-calculate debug info in fallback
    debug_info = explain.get_nb_debug_info(
        record['message_text'],
        model,
        vectorizer,
        sensitivity=sensitivity,
        threat_scores=threat_scores,
        phishing_result=phishing_result,
        security_report=security_report,
        sender=sender_val,
        attachment_result=fallback_attachment
    )
    debug_info['processing_mode_display'] = "Imported Email" if session.get('processing_mode') == "Email Import" else "Attachment Analysis"

    # Re-calculate security summary in fallback
    sec_summary = None
    try:
        import security_reasoner
        trusted_domain_status = False
        if phishing_result and phishing_result.get('reports'):
            for rep in phishing_result['reports']:
                if rep.get('trusted_domain', {}).get('trusted'):
                    trusted_domain_status = True
                    break
                    
        sec_summary = security_reasoner.generate_security_summary(
            prediction=record['prediction'],
            confidence=record['confidence'] * 100.0,
            phishing_result=phishing_result,
            attachment_result={
                "filename": "",
                "category": "None",
                "risk_score": 0,
                "risk_level": "Safe",
                "reasons": [],
                "recommendation": "No attachment."
            },
            threat_scores=threat_scores,
            trusted_domain=trusted_domain_status,
            sender=sender_val,
            subject=subject_val,
            message=record['message_text']
        )
    except Exception as e:
        app.logger.error(f"Security Reasoner Engine failed in fallback: {e}")

    return render_template(
        'result.html',
        prediction=record['prediction'],
        confidence=round(record['confidence'] * 100, 1),
        reasons=res['reasons'],
        suspicious_keywords=res['suspicious_keywords'],
        detected_links=res['detected_links'],
        urgency_score=res['urgency_score'],
        indicators=record['indicators'].split(',') if record['indicators'] else [],
        message_text=record['message_text'],
        prediction_id=record['id'],
        threat_scores=threat_scores,
        highlighted_body=res['highlighted_words'],
        sender=sender_val,
        subject=subject_val,
        # --- Phishing Detection Integration ---
        phishing=phishing_result,
        # --- End Phishing Detection Integration ---
        # --- Security Intelligence Engine Integration ---
        security=security_report,
        # --- End Security Intelligence Engine Integration ---
        debug_info=debug_info,
        calibration=calibration,
        attachment={
            "filename": "",
            "category": "None",
            "risk_score": 0,
            "risk_level": "Safe",
            "reasons": [],
            "recommendation": "No attachment."
        },
        security_summary=sec_summary,
    )

# --- Other Pages & Settings Routes ---

@app.route('/feedback', methods=['POST'])
def feedback():
    """
    Handles user feedback on a prediction.
    Receives: prediction_id, email_text, predicted_label, corrected_label.
    Stores in: SQLite feedback table + feedback/corrections.csv.
    Also stamps the predictions row with the feedback verdict.
    """
    prediction_id   = request.form.get('prediction_id', '').strip()
    email_text      = request.form.get('email_text', '').strip()
    predicted_label = request.form.get('predicted_label', '').strip()
    corrected_label = request.form.get('corrected_label', '').strip()
    # Legacy 'feedback' field (correct / incorrect) kept for test compatibility
    feedback_verdict = request.form.get('feedback', '').strip()

    # Validate required fields
    if not prediction_id:
        return jsonify({"error": "Missing prediction_id."}), 400
    if predicted_label not in ('spam', 'ham'):
        return jsonify({"error": "Invalid predicted_label."}), 400
    if corrected_label not in ('spam', 'ham'):
        return jsonify({"error": "Invalid corrected_label."}), 400

    # Derive legacy verdict from label comparison if not supplied
    if not feedback_verdict:
        feedback_verdict = 'correct' if predicted_label == corrected_label else 'incorrect'

    timestamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S')

    conn = get_db()
    cursor = conn.cursor()

    # Verify prediction record exists
    pred = cursor.execute(
        'SELECT id, message_text, prediction FROM predictions WHERE id = ?',
        (prediction_id,)
    ).fetchone()
    if not pred:
        conn.close()
        return jsonify({"error": "Scan record not found."}), 404

    # Use stored message_text if caller didn't send email_text
    if not email_text:
        email_text = pred['message_text']
    if not predicted_label:
        predicted_label = pred['prediction']

    # 1. Update predictions.feedback column
    cursor.execute(
        'UPDATE predictions SET feedback = ? WHERE id = ?',
        (feedback_verdict, prediction_id)
    )

    # 2. Insert into feedback table
    cursor.execute(
        '''INSERT INTO feedback (prediction_id, email_text, predicted_label, corrected_label, timestamp)
           VALUES (?, ?, ?, ?, ?)''',
        (prediction_id, email_text, predicted_label, corrected_label, timestamp)
    )
    conn.commit()
    conn.close()

    # 3. Append row to feedback/corrections.csv
    write_header = not os.path.exists(FEEDBACK_CSV) or os.path.getsize(FEEDBACK_CSV) == 0
    try:
        with open(FEEDBACK_CSV, 'a', newline='', encoding='utf-8') as csvfile:
            writer = csv.writer(csvfile)
            if write_header:
                writer.writerow(['prediction_id', 'predicted_label', 'corrected_label',
                                 'timestamp', 'email_text'])
            writer.writerow([
                prediction_id,
                predicted_label,
                corrected_label,
                timestamp,
                email_text.replace('\n', ' ').replace('\r', ''),
            ])
    except IOError as e:
        # Log CSV write failure but don't fail the request
        print(f"[!] CSV write error: {e}")

    return jsonify({
        "success": True,
        "message": "Feedback submitted. Thank you for helping us improve!"
    })

@app.route('/history')
def history():
    """Displays prediction history from the history table."""
    user_id = session.get('user_id')
    keyword = request.args.get('q', '').strip()
    prediction_filter = request.args.get('filter', 'all').strip().lower()
    if prediction_filter not in ('all', 'spam', 'ham'):
        prediction_filter = 'all'

    rows = fetch_history_records(user_id, keyword, prediction_filter)
    records = [format_history_record(row) for row in rows]

    return render_template(
        'history.html',
        records=records,
        keyword=keyword,
        prediction_filter=prediction_filter,
    )

@app.route('/history/delete/<int:history_id>', methods=['POST'])
def delete_history_item(history_id):
    """Deletes a single history record."""
    user_id = session.get('user_id')
    with get_db() as conn:
        if user_id is not None:
            cursor = conn.execute('DELETE FROM history WHERE id = ? AND user_id = ?', (history_id, user_id))
        else:
            cursor = conn.execute('DELETE FROM history WHERE id = ? AND user_id IS NULL', (history_id,))
        conn.commit()

    if cursor.rowcount == 0:
        return jsonify({"success": False, "error": "History record not found."}), 404

    return jsonify({"success": True, "message": "History record deleted."})

@app.route('/history/clear', methods=['POST'])
def clear_history_all():
    """Deletes all records from the history table for the current user."""
    user_id = session.get('user_id')
    with get_db() as conn:
        if user_id is not None:
            conn.execute('DELETE FROM history WHERE user_id = ?', (user_id,))
        else:
            conn.execute('DELETE FROM history WHERE user_id IS NULL')
        conn.commit()
    return jsonify({"success": True, "message": "All classification history has been cleared."})

@app.route('/analytics')
def analytics():
    """Calculates analytics from the SQLite history table."""
    user_id = session.get('user_id')
    records = fetch_all_history_records(user_id)
    analytics_data = build_analytics_summary(records)
    return render_template('analytics.html', **analytics_data)

@app.route('/about')
def about():
    """Renders project details page."""
    return render_template('about.html')

@app.route('/settings', methods=['GET', 'POST'])
def settings():
    """Manages user settings, profile updates, and history clearing."""
    user_id = session.get('user_id')
    if not user_id:
        flash("Please sign in to manage your settings.", "info")
        return redirect(url_for('signin'))
        
    conn = get_db()
    settings_row = conn.execute('SELECT * FROM settings WHERE user_id = ?', (user_id,)).fetchone()
    user_row = conn.execute('SELECT * FROM users WHERE id = ?', (user_id,)).fetchone()
    conn.close()
    
    if request.method == 'POST':
        action = request.form.get('action')
        
        if action == 'preferences':
            sensitivity = float(request.form.get('sensitivity', 0.5))
            notify = 1 if request.form.get('notify') else 0
            
            conn = get_db()
            conn.execute(
                'UPDATE settings SET sensitivity = ?, notify = ? WHERE user_id = ?',
                (sensitivity, notify, user_id)
            )
            conn.commit()
            conn.close()
            flash('Preferences updated successfully.', 'success')
            return redirect(url_for('settings'))
            
        elif action == 'profile':
            fullname = request.form.get('fullname', '').strip()
            password = request.form.get('password', '').strip()
            
            if not fullname:
                flash('Full Name field cannot be empty.', 'error')
                return redirect(url_for('settings'))
                
            conn = get_db()
            if password:
                password_hash = generate_password_hash(password)
                conn.execute(
                    'UPDATE users SET fullname = ?, password_hash = ? WHERE id = ?',
                    (fullname, password_hash, user_id)
                )
            else:
                conn.execute(
                    'UPDATE users SET fullname = ? WHERE id = ?',
                    (fullname, user_id)
                )
            conn.commit()
            conn.close()
            flash('Profile updated successfully.', 'success')
            return redirect(url_for('settings'))
            
        elif action == 'clear_history':
            conn = get_db()
            conn.execute('DELETE FROM predictions WHERE user_id = ?', (user_id,))
            conn.commit()
            conn.close()
            flash('Classification history cleared successfully.', 'success')
            return redirect(url_for('settings'))
            
    return render_template('settings.html', settings=settings_row, user=user_row)

def is_port_in_use(port):
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(('127.0.0.1', port)) == 0

if __name__ == '__main__':
    # Ensure database schema is initialized on run
    init_db()
    
    port = int(os.environ.get('PORT', 5000))
    if os.environ.get('WERKZEUG_RUN_MAIN') != 'true':
        start_port = port
        while is_port_in_use(port):
            print(f"[!] Port {port} is in use. Trying next port...")
            port += 1
            if port > start_port + 10:
                print("[!] Unable to find an open port. Exiting.")
                import sys
                sys.exit(1)
        os.environ['PORT'] = str(port)
        
    print(f"[*] Starting MailNest server on http://127.0.0.1:{port}")
    app.run(debug=True, port=port)

