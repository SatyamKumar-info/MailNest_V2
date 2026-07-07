import os
import tempfile
import sqlite3
import pytest
from flask import session
import app as flask_app
import explain

# --- Fixtures ---

@pytest.fixture
def app_context():
    """Sets up a temporary SQLite database and configures the Flask application for testing."""
    # Create a temporary file for the database
    db_fd, db_path = tempfile.mkstemp()
    
    # Save original database path and update to the temp one
    original_db = flask_app.DATABASE
    flask_app.DATABASE = db_path
    
    # Configure Flask app for testing
    flask_app.app.config['TESTING'] = True
    flask_app.app.config['WTF_CSRF_ENABLED'] = False
    
    # Initialize the database schema
    flask_app.init_db()
    
    # Try to load models on startup in app context if needed
    if flask_app.model is None or flask_app.vectorizer is None:
        try:
            flask_app.model, flask_app.vectorizer = explain.load_classifier()
        except Exception:
            pass

    yield flask_app.app
    
    # Clean up and restore original settings
    os.close(db_fd)
    try:
        os.unlink(db_path)
    except OSError:
        pass
    flask_app.DATABASE = original_db

@pytest.fixture
def client(app_context):
    """Provides a test client for the application."""
    return app_context.test_client()

@pytest.fixture
def db_conn(app_context):
    """Provides a connection to the temporary test database."""
    conn = sqlite3.connect(flask_app.DATABASE)
    conn.row_factory = sqlite3.Row
    yield conn
    conn.close()

# --- Tests ---

# 1. Database Connection Test
def test_database_connection(db_conn):
    """Verifies that the SQLite database initializes and structure conforms to schema."""
    cursor = db_conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
    tables = [row['name'] for row in cursor.fetchall()]
    
    # Assert all tables from schema exist
    assert 'users' in tables
    assert 'predictions' in tables
    assert 'history' in tables
    assert 'settings' in tables
    assert 'feedback' in tables

# 2. Home Route Test
def test_home_route(client):
    """Verifies that the home landing page loads correctly."""
    response = client.get('/')
    assert response.status_code == 200
    assert b'MailNest' in response.data
    assert b'Cultivate a Peaceful' in response.data or b'Spam' in response.data

# 3. Signup Route Test
def test_signup_route(client, db_conn):
    """Verifies user registration works and creates default user settings."""
    # Test GET method loads signup page
    get_res = client.get('/signup')
    assert get_res.status_code == 200

    # Test POST method with too short password (< 6 chars)
    short_res = client.post('/signup', data=dict(
        fullname='Short Pass',
        username='short_pass_user',
        password='123'
    ), follow_redirects=True)
    assert short_res.status_code == 200
    assert b'Password must be at least 6 characters long.' in short_res.data
    
    # Test POST method with valid credentials
    post_res = client.post('/signup', data=dict(
        fullname='Satyam Tester',
        username='satyam_test',
        password='testpassword123'
    ), follow_redirects=True)
    assert post_res.status_code == 200
    
    # Verify record in DB
    cursor = db_conn.cursor()
    user = cursor.execute("SELECT fullname, username FROM users WHERE username = 'satyam_test'").fetchone()
    assert user is not None
    assert user['fullname'] == 'Satyam Tester'
    
    # Verify settings initialization
    settings = cursor.execute("SELECT sensitivity FROM settings WHERE user_id = 1").fetchone()
    assert settings is not None
    assert settings['sensitivity'] == 0.5

# 4. Signin / Login Route Test
def test_signin_login_flow(client):
    """Verifies signin / login page loads and processes authentication."""
    # Test GET signin page
    response = client.get('/signin')
    assert response.status_code == 200
    
    # Register a user first
    client.post('/signup', data=dict(
        fullname='Satyam Tester',
        username='satyam_test',
        password='testpassword123'
    ), follow_redirects=True)
    
    # Logout to clear session
    client.get('/logout')
    
    # Attempt login with correct password
    login_res = client.post('/login', data=dict(
        username='satyam_test',
        password='testpassword123'
    ), follow_redirects=True)
    assert login_res.status_code == 200

# 5. Classifier Page Route Test
def test_classifier_route(client):
    """Verifies accessibility of the main classifier email input page."""
    response = client.get('/classifier')
    assert response.status_code == 200
    assert b'Sender' in response.data or b'Subject' in response.data or b'Email' in response.data or b'Analyze' in response.data

# 6. Predict Route Test
def test_predict_route(client, db_conn):
    """Verifies that email submissions to /predict are correctly processed."""
    # Test AJAX prediction endpoint
    response = client.post('/predict', data=dict(
        sender='scam@urgentdeals.net',
        subject='URGENT: Verify your account now',
        message='We detected unauthorized logins on your account. Click here to verify now!'
    ), headers={'X-Requested-With': 'XMLHttpRequest'})
    
    assert response.status_code == 200
    data = response.get_json()
    assert data['success'] is True
    assert 'prediction' in data
    assert 'prediction_id' in data
    assert 'html' in data
    
    # Verify both predictions and history tables are populated
    cursor = db_conn.cursor()
    pred_row = cursor.execute("SELECT prediction, confidence FROM predictions WHERE id = ?", (data['prediction_id'],)).fetchone()
    assert pred_row is not None
    assert pred_row['prediction'] == data['prediction']
    
    hist_row = cursor.execute("SELECT prediction FROM history ORDER BY id DESC LIMIT 1").fetchone()
    assert hist_row is not None
    assert hist_row['prediction'] == data['prediction']

# 7. Result Route Test
def test_result_route(client):
    """Verifies that the /result route renders explanation metrics."""
    # Submit a predict request to generate a prediction ID
    res = client.post('/predict', data=dict(
        sender='scam@deals.com',
        subject='Get your cash prize now',
        message='You are our winner! Claim your reward.'
    ), headers={'X-Requested-With': 'XMLHttpRequest'})
    
    data = res.get_json()
    pred_id = data['prediction_id']
    
    # Fetch result page
    result_response = client.get(f'/result?id={pred_id}')
    assert result_response.status_code == 200
    assert b'Confidence' in result_response.data
    assert b'Urgency Score' in result_response.data or b'Threat' in result_response.data or b'prediction-anchor' in result_response.data

# 8. History Page & Deletion Tests
def test_history_route_and_deletion(client, db_conn):
    """Verifies that history displays prediction logs and allows record deletion."""
    # Insert mock history entries
    cursor = db_conn.cursor()
    cursor.execute(
        "INSERT INTO history (email_text, prediction, confidence, timestamp) VALUES (?, ?, ?, ?)",
        ("URGENT claim free cash now", "spam", 0.99, "2026-07-03 12:00:00")
    )
    cursor.execute(
        "INSERT INTO history (email_text, prediction, confidence, timestamp) VALUES (?, ?, ?, ?)",
        ("Are we meeting for lunch at noon?", "ham", 0.95, "2026-07-03 12:30:00")
    )
    db_conn.commit()
    
    # Access history list with search query
    response = client.get('/history?q=lunch')
    assert response.status_code == 200
    assert b'meeting for lunch' in response.data or b'lunch' in response.data.lower()
    
    # Fetch the ID of the ham record
    row = cursor.execute("SELECT id FROM history WHERE email_text LIKE '%lunch%'").fetchone()
    history_id = row['id']
    
    # Test deletion of history record
    del_res = client.post(f'/history/delete/{history_id}')
    assert del_res.status_code == 200
    del_data = del_res.get_json()
    assert del_data['success'] is True
    
    # Verify record is removed
    deleted_row = cursor.execute("SELECT * FROM history WHERE id = ?", (history_id,)).fetchone()
    assert deleted_row is None

    # Test clearing all remaining history records
    clear_res = client.post('/history/clear')
    assert clear_res.status_code == 200
    clear_data = clear_res.get_json()
    assert clear_data['success'] is True

    # Verify history database table is empty
    remaining_rows = cursor.execute("SELECT * FROM history").fetchall()
    assert len(remaining_rows) == 0

# 9. Analytics Page Route Test
def test_analytics_route(client, db_conn):
    """Verifies analytics calculations and graph payloads from prediction history."""
    # Seed history data
    cursor = db_conn.cursor()
    cursor.execute(
        "INSERT INTO history (email_text, prediction, confidence, timestamp) VALUES (?, ?, ?, ?)",
        ("Click now to claim your free reward bonus", "spam", 0.95, "2026-07-03 10:00:00")
    )
    cursor.execute(
        "INSERT INTO history (email_text, prediction, confidence, timestamp) VALUES (?, ?, ?, ?)",
        ("Lunch details for the team meeting tomorrow", "ham", 0.88, "2026-07-03 11:00:00")
    )
    db_conn.commit()
    
    response = client.get('/analytics')
    assert response.status_code == 200
    assert b'Total' in response.data or b'average_confidence' in response.data or b'Pie' in response.data or b'Chart' in response.data

# 10. Feedback Submission Test
def test_feedback_submission(client, db_conn):
    """Verifies that user feedback is stored in predictions and logged in feedback destination."""
    # Create prediction record first
    cursor = db_conn.cursor()
    cursor.execute(
        "INSERT INTO predictions (message_text, prediction, confidence, indicators) VALUES (?, ?, ?, ?)",
        ("Congratulations you won a cash reward!", "spam", 0.97, "Promo Vocabulary")
    )
    db_conn.commit()
    pred_id = cursor.lastrowid
    
    # Submit feedback via POST
    response = client.post('/feedback', data=dict(
        prediction_id=pred_id,
        predicted_label='spam',
        corrected_label='spam',
        email_text='Congratulations you won a cash reward!',
        feedback='correct'
    ), headers={'X-Requested-With': 'XMLHttpRequest'})
    
    assert response.status_code == 200
    data = response.get_json()
    assert data['success'] is True
    
    # Verify predictions table feedback column is updated
    updated_pred = cursor.execute("SELECT feedback FROM predictions WHERE id = ?", (pred_id,)).fetchone()
    assert updated_pred['feedback'] == 'correct'
    
    # Verify feedback table row has been populated
    fb_row = cursor.execute("SELECT predicted_label, corrected_label, email_text FROM feedback WHERE prediction_id = ?", (pred_id,)).fetchone()
    assert fb_row is not None
    assert fb_row['predicted_label'] == 'spam'
    assert fb_row['corrected_label'] == 'spam'


def test_scoped_user_history(client, db_conn):
    """Verifies that logged-in users only see their own prediction history."""
    # 1. Register and login User A
    client.post('/signup', data=dict(
        fullname='User A',
        username='usera',
        password='password123'
    ), follow_redirects=True)
    
    # User A classifies an email (creates history)
    client.post('/predict', data=dict(
        message='This is user A classification text'
    ), follow_redirects=True)
    
    # Log out User A
    client.get('/logout')
    
    # 2. Register and login User B
    client.post('/signup', data=dict(
        fullname='User B',
        username='userb',
        password='password123'
    ), follow_redirects=True)
    
    # User B classifies a different email
    client.post('/predict', data=dict(
        message='Hello from user B'
    ), follow_redirects=True)
    
    # Check User B's history page
    res_b = client.get('/history')
    assert res_b.status_code == 200
    assert b'Hello from user B' in res_b.data
    assert b'This is user A classification text' not in res_b.data
    
    # Log out User B, log back in as User A
    client.get('/logout')
    client.post('/signin', data=dict(
        username='usera',
        password='password123'
    ), follow_redirects=True)
    
    # Check User A's history page
    res_a = client.get('/history')
    assert res_a.status_code == 200
    assert b'This is user A classification text' in res_a.data
    assert b'Hello from user B' not in res_a.data


def test_predict_phishing_integration(client):
    """Verifies that the /predict route integrates phishing detector outputs correctly."""
    # 1. URL present case (dangerous + safe)
    response = client.post('/predict', data=dict(
        sender='scam@deals.com',
        subject='Urgent account update',
        message='Go to https://paypa1.com/login and verify your credentials. Also see https://google.com for info.'
    ), headers={'X-Requested-With': 'XMLHttpRequest'})
    
    assert response.status_code == 200
    data = response.get_json()
    assert 'phishing' in data
    phish = data['phishing']
    assert phish['overall_risk'] > 0
    assert phish['overall_level'] != 'Safe'
    assert phish['safe_urls'] == 1       # https://google.com is Safe (scam@deals.com is filtered out)
    assert phish['dangerous_urls'] == 1  # https://paypa1.com/login is Dangerous
    assert len(phish['reports']) == 2
    
    # 2. No URL case
    response_no_url = client.post('/predict', data=dict(
        message='Hey Clara, let us meet for lunch tomorrow at 12.'
    ), headers={'X-Requested-With': 'XMLHttpRequest'})
    
    assert response_no_url.status_code == 200
    data_no_url = response_no_url.get_json()
    assert 'phishing' in data_no_url
    phish_no_url = data_no_url['phishing']
    assert phish_no_url['overall_risk'] == 0
    assert phish_no_url['overall_level'] == 'Safe'
    assert phish_no_url['safe_urls'] == 0
    assert phish_no_url['dangerous_urls'] == 0
    assert phish_no_url['highest_risk'] == 0
    assert phish_no_url['reports'] == []


def test_predict_security_intelligence_integration(client):
    """Verifies that the /predict route integrates the security intelligence engine outputs correctly."""
    response = client.post('/predict', data=dict(
        sender='scam@deals.com',
        subject='Urgent account update',
        message='Go to https://paypa1.com/login and verify your credentials. Also see https://google.com for info.'
    ), headers={'X-Requested-With': 'XMLHttpRequest'})
    
    assert response.status_code == 200
    data = response.get_json()
    assert 'security' in data
    sec = data['security']
    
    # Assert output schema fields
    assert 0 <= sec['security_score'] <= 100
    assert sec['threat_level'] in ['SAFE', 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL']
    assert sec['attack_type'] in [
        "Normal Email", "Marketing Spam", "Spam", "Phishing", 
        "Credential Theft", "Financial Scam", "Suspicious Link", 
        "Malicious URL", "Potential Business Email Compromise", "Unknown Threat"
    ]
    assert isinstance(sec['summary'], str)
    assert isinstance(sec['recommendation'], str)
    assert sec['confidence'].endswith('%')
    assert sec['priority'] in ['Low', 'Medium', 'High', 'Critical']
    assert 'risk_breakdown' in sec
    
    rb = sec['risk_breakdown']
    assert 'spam' in rb
    assert 'phishing' in rb
    assert 'behavior' in rb
    assert 'content' in rb


def test_predict_trusted_domain_reputation(client):
    """Verifies that the /predict route returns trusted domain info for URLs."""
    response = client.post('/predict', data=dict(
        sender='support@github.com',
        subject='GitHub Security Alert',
        message='Please review the security log at https://github.com/login/secure-update'
    ), headers={'X-Requested-With': 'XMLHttpRequest'})
    
    assert response.status_code == 200
    data = response.get_json()
    assert 'phishing' in data
    phish = data['phishing']
    assert len(phish['reports']) == 1
    for report in phish['reports']:
        assert 'trusted_domain' in report
        td = report['trusted_domain']
        assert td['trusted'] is True
        assert td['organization'] == 'GitHub'


def test_predict_xai_debug_panel(client):
    """Verifies that the /predict route generates and caches debug_info, and renders the debug panel when enabled."""
    from app import app
    app.config['SHOW_DEBUG_PANEL'] = True
    
    response = client.post('/predict', data=dict(
        sender='satyamkumar@gmail.com',
        subject='Project Review',
        message='You can check my repositories and can give your honest opinions and suggestions for the good of my projects. My github link: https://github.com/SatyamKumar-info'
    ), headers={'X-Requested-With': 'XMLHttpRequest'})
    
    assert response.status_code == 200
    with client.session_transaction() as sess:
        assert 'last_result' in sess
        cached = sess['last_result']
        assert 'debug_info' in cached
        debug_info = cached['debug_info']
        assert 'spam_probability' in debug_info
        assert 'ham_probability' in debug_info
        assert len(debug_info['top_features']) > 0
        assert debug_info['potential_false_positive'] == 'Yes'
        assert debug_info['trusted_domain_status'] == 'Yes'
        assert debug_info['sender_domain'] == 'gmail.com'
        assert debug_info['trusted_sender'] == 'Yes'
        assert debug_info['extracted_urls_count'] == 1
        assert len(debug_info['detected_urls']) == 1
        assert len(debug_info['ignored_emails']) == 1
        
        # Calibration checks
        assert 'calibration' in cached
        cal = cached['calibration']
        assert cal['original_probability'] > 0.70
        assert cal['calibrated_probability'] < 0.50
        assert cal['final_prediction'] == 'ham'
        assert len(cal['applied_rules']) >= 2

    # Also verify it renders the debug panel card and calibration card in HTML
    html = response.get_json()['html']
    assert 'debug-panel-card' in html
    assert 'Potential False Positive' in html
    assert 'Developer Debug Panel' in html
    assert 'confidence-calibration-card' in html
    assert 'Confidence Calibration' in html
    assert 'Sender Domain:' in html
    assert 'Trusted Sender:' in html
    assert 'Extracted URLs Count:' in html
    assert 'Detected URLs:' in html
    assert 'Ignored Email Addresses:' in html
    assert 'Overall Security Assessment' in html
    assert 'Positive Trust Signals' in html
    assert 'Context-Aware Security Engine Rule Trace' in html


def test_integration_no_attachment(client):
    response = client.post('/predict', data={
        'sender': 'test@example.com',
        'subject': 'Test',
        'message': 'Hello'
    }, headers={'X-Requested-With': 'XMLHttpRequest'})
    assert response.status_code == 200
    json_data = response.get_json()
    assert 'attachment' in json_data
    assert json_data['attachment']['filename'] == ""
    assert json_data['attachment']['category'] == "None"
    assert json_data['attachment']['risk_level'] == "Safe"
    assert json_data['attachment']['recommendation'] == "No attachment."
    
    with client.session_transaction() as sess:
        assert 'last_result' in sess
        assert sess['last_result']['attachment'] == json_data['attachment']


def test_integration_safe_pdf(client):
    import io
    response = client.post('/predict', data={
        'sender': 'test@example.com',
        'subject': 'Test',
        'message': 'Hello',
        'attachment': (io.BytesIO(b"dummy pdf data"), 'invoice.pdf')
    }, headers={'X-Requested-With': 'XMLHttpRequest'})
    assert response.status_code == 200
    json_data = response.get_json()
    assert 'attachment' in json_data
    assert json_data['attachment']['filename'] == "invoice.pdf"
    assert json_data['attachment']['category'] == "Document"
    assert json_data['attachment']['risk_score'] == 0
    assert json_data['attachment']['risk_level'] == "Safe"
    
    with client.session_transaction() as sess:
        assert 'last_result' in sess
        assert sess['last_result']['attachment']['filename'] == "invoice.pdf"

    # Verify result page receives attachment
    pred_id = json_data['prediction_id']
    res_page = client.get(f'/result?id={pred_id}')
    assert res_page.status_code == 200


def test_integration_docx(client):
    import io
    response = client.post('/predict', data={
        'sender': 'test@example.com',
        'subject': 'Test',
        'message': 'Hello',
        'attachment': (io.BytesIO(b"dummy docx data"), 'resume.docx')
    }, headers={'X-Requested-With': 'XMLHttpRequest'})
    assert response.status_code == 200
    json_data = response.get_json()
    assert json_data['attachment']['filename'] == "resume.docx"
    assert json_data['attachment']['category'] == "Document"
    assert json_data['attachment']['risk_score'] == 0


def test_integration_macro_document(client):
    import io
    response = client.post('/predict', data={
        'sender': 'test@example.com',
        'subject': 'Test',
        'message': 'Hello',
        'attachment': (io.BytesIO(b"dummy xlsm data"), 'budget.xlsm')
    }, headers={'X-Requested-With': 'XMLHttpRequest'})
    assert response.status_code == 200
    json_data = response.get_json()
    assert json_data['attachment']['filename'] == "budget.xlsm"
    assert json_data['attachment']['category'] == "Document"
    assert json_data['attachment']['risk_score'] == 80
    assert json_data['attachment']['risk_level'] == "High"


def test_integration_executable(client):
    import io
    response = client.post('/predict', data={
        'sender': 'test@example.com',
        'subject': 'Test',
        'message': 'Hello',
        'attachment': (io.BytesIO(b"dummy exe data"), 'installer.exe')
    }, headers={'X-Requested-With': 'XMLHttpRequest'})
    assert response.status_code == 200
    json_data = response.get_json()
    assert json_data['attachment']['filename'] == "installer.exe"
    assert json_data['attachment']['category'] == "Executable"
    assert json_data['attachment']['risk_score'] == 95
    assert json_data['attachment']['risk_level'] == "Critical"


def test_integration_double_extension(client):
    import io
    response = client.post('/predict', data={
        'sender': 'test@example.com',
        'subject': 'Test',
        'message': 'Hello',
        'attachment': (io.BytesIO(b"dummy js data"), 'photo.jpg.js')
    }, headers={'X-Requested-With': 'XMLHttpRequest'})
    assert response.status_code == 200
    json_data = response.get_json()
    assert json_data['attachment']['filename'] == "photo.jpg.js"
    assert json_data['attachment']['category'] == "Script"
    assert json_data['attachment']['risk_score'] == 100
    assert json_data['attachment']['risk_level'] == "Critical"
    assert "Double extension detected." in json_data['attachment']['reasons']


def test_integration_archive(client):
    import io
    response = client.post('/predict', data={
        'sender': 'test@example.com',
        'subject': 'Test',
        'message': 'Hello',
        'attachment': (io.BytesIO(b"dummy zip data"), 'backup.zip')
    }, headers={'X-Requested-With': 'XMLHttpRequest'})
    assert response.status_code == 200
    json_data = response.get_json()
    assert json_data['attachment']['filename'] == "backup.zip"
    assert json_data['attachment']['category'] == "Archive"
    assert json_data['attachment']['risk_score'] == 45
    assert json_data['attachment']['risk_level'] == "Medium"


def test_integration_unknown_extension(client):
    import io
    response = client.post('/predict', data={
        'sender': 'test@example.com',
        'subject': 'Test',
        'message': 'Hello',
        'attachment': (io.BytesIO(b"dummy custom data"), 'data.xyz')
    }, headers={'X-Requested-With': 'XMLHttpRequest'})
    assert response.status_code == 200
    json_data = response.get_json()
    assert json_data['attachment']['filename'] == "data.xyz"
    assert json_data['attachment']['category'] == "Unknown"
    assert json_data['attachment']['risk_score'] == 25
    assert json_data['attachment']['risk_level'] == "Low"


# --- Separated Upload Architecture Test Suite ---

def test_txt_import(client):
    """
    Workflow A: TXT File Import.
    Should read file contents as email body, set Email Import mode, 
    and set attachment category to None / filename to empty.
    """
    import io
    response = client.post('/predict', data={
        'sender': 'importer@test.com',
        'subject': 'Imported Subject',
        'file_upload': (io.BytesIO(b"This is the imported text body from txt file."), 'import.txt')
    }, headers={'X-Requested-With': 'XMLHttpRequest'})
    
    assert response.status_code == 200
    json_data = response.get_json()
    assert json_data['attachment']['filename'] == ""
    assert json_data['attachment']['category'] == "None"
    assert json_data['attachment']['recommendation'] == "No attachment."
    
    with client.session_transaction() as sess:
        assert sess['processing_mode'] == 'Email Import'
        assert "This is the imported text body from txt file." in sess['last_result']['message_text']
        assert "importer@test.com" in sess['last_result']['message_text']
        assert sess['last_result']['debug_info']['processing_mode_display'] == 'Imported Email'


def test_csv_import(client):
    """
    Workflow A: CSV File Import.
    Should extract body text from the second row/first data record, set Email Import mode,
    and return 'No attachment.'
    """
    import io
    csv_data = b"label,text\nham,\"This is spam classification body from CSV.\""
    response = client.post('/predict', data={
        'sender': 'csv@test.com',
        'subject': 'CSV Import',
        'file_upload': (io.BytesIO(csv_data), 'import.csv')
    }, headers={'X-Requested-With': 'XMLHttpRequest'})
    
    assert response.status_code == 200
    json_data = response.get_json()
    assert json_data['attachment']['filename'] == ""
    assert json_data['attachment']['category'] == "None"
    
    with client.session_transaction() as sess:
        assert sess['processing_mode'] == 'Email Import'
        assert "This is spam classification body from CSV." in sess['last_result']['message_text']


def test_pdf_attachment(client):
    """
    Workflow B: PDF Attachment Mode.
    Should treat file as attachment, keep manually typed body, run attachment detector,
    and set Attachment mode.
    """
    import io
    response = client.post('/predict', data={
        'sender': 'pdf_user@test.com',
        'subject': 'PDF Attachment',
        'message': 'Please read the attached invoice.',
        'attachment': (io.BytesIO(b"%PDF-1.4 ..."), 'invoice.pdf')
    }, headers={'X-Requested-With': 'XMLHttpRequest'})
    
    assert response.status_code == 200
    json_data = response.get_json()
    assert json_data['attachment']['filename'] == "invoice.pdf"
    assert json_data['attachment']['category'] == "Document"
    assert json_data['attachment']['risk_score'] == 0
    
    with client.session_transaction() as sess:
        assert sess['processing_mode'] == 'Attachment'
        assert "Please read the attached invoice." in sess['last_result']['message_text']
        assert sess['last_result']['debug_info']['processing_mode_display'] == 'Attachment Analysis'


def test_docx_attachment(client):
    """
    Workflow B: DOCX Attachment Mode.
    Should analyze filename only.
    """
    import io
    response = client.post('/predict', data={
        'sender': 'docx_user@test.com',
        'subject': 'DOCX Attachment',
        'message': 'Here is my resume.',
        'attachment': (io.BytesIO(b"docx file bytes"), 'resume.docx')
    }, headers={'X-Requested-With': 'XMLHttpRequest'})
    
    assert response.status_code == 200
    json_data = response.get_json()
    assert json_data['attachment']['filename'] == "resume.docx"
    assert json_data['attachment']['category'] == "Document"
    assert json_data['attachment']['risk_score'] == 0
    
    with client.session_transaction() as sess:
        assert sess['processing_mode'] == 'Attachment'


def test_zip_attachment(client):
    """
    Workflow B: ZIP Archive Attachment Mode.
    """
    import io
    response = client.post('/predict', data={
        'sender': 'zip_user@test.com',
        'subject': 'ZIP Attachment',
        'message': 'Here is the source files archive.',
        'attachment': (io.BytesIO(b"ZIP file bytes"), 'sources.zip')
    }, headers={'X-Requested-With': 'XMLHttpRequest'})
    
    assert response.status_code == 200
    json_data = response.get_json()
    assert json_data['attachment']['filename'] == "sources.zip"
    assert json_data['attachment']['category'] == "Archive"
    assert json_data['attachment']['risk_score'] == 45
    assert json_data['attachment']['risk_level'] == "Medium"


def test_exe_attachment(client):
    """
    Workflow B: EXE Executable Attachment Mode.
    Should trigger high risk flags on attachment analyzer.
    """
    import io
    response = client.post('/predict', data={
        'sender': 'exe_user@test.com',
        'subject': 'EXE Attachment',
        'message': 'Check this software update.',
        'attachment': (io.BytesIO(b"MZ executable bytes"), 'patch.exe')
    }, headers={'X-Requested-With': 'XMLHttpRequest'})
    
    assert response.status_code == 200
    json_data = response.get_json()
    assert json_data['attachment']['filename'] == "patch.exe"
    assert json_data['attachment']['category'] == "Executable"
    assert json_data['attachment']['risk_score'] == 95
    assert json_data['attachment']['risk_level'] == "Critical"


def test_image_attachment(client):
    """
    Workflow B: Image Attachment Mode.
    """
    import io
    response = client.post('/predict', data={
        'sender': 'img_user@test.com',
        'subject': 'Image Attachment',
        'message': 'Look at this picture.',
        'attachment': (io.BytesIO(b"JPEG bytes"), 'photo.jpg')
    }, headers={'X-Requested-With': 'XMLHttpRequest'})
    
    assert response.status_code == 200
    json_data = response.get_json()
    assert json_data['attachment']['filename'] == "photo.jpg"
    assert json_data['attachment']['category'] == "Image"
    assert json_data['attachment']['risk_score'] == 0


def test_empty_body_with_attachment(client):
    """
    Verify empty body + attachment doesn't crash or return validation error.
    """
    import io
    response = client.post('/predict', data={
        'sender': '',
        'subject': '',
        'message': '',
        'attachment': (io.BytesIO(b"dummy pdf bytes"), 'report.pdf')
    }, headers={'X-Requested-With': 'XMLHttpRequest'})
    
    assert response.status_code == 200
    json_data = response.get_json()
    assert json_data['attachment']['filename'] == "report.pdf"
    assert json_data['attachment']['category'] == "Document"
    
    with client.session_transaction() as sess:
        assert sess['processing_mode'] == 'Attachment'
        assert sess['last_result']['message_text'] == ""


def test_typed_email_with_attachment(client):
    """
    Verify typed email + attachment runs spam model on typed email only,
    and runs attachment detector on filename.
    """
    import io
    response = client.post('/predict', data={
        'sender': 'boss@work.com',
        'subject': 'Action Required',
        'message': 'Please review the PDF attachment and confirm.',
        'attachment': (io.BytesIO(b"PDF bytes"), 'review.pdf')
    }, headers={'X-Requested-With': 'XMLHttpRequest'})
    
    assert response.status_code == 200
    json_data = response.get_json()
    assert json_data['attachment']['filename'] == "review.pdf"
    
    with client.session_transaction() as sess:
        assert sess['processing_mode'] == 'Attachment'
        # Check that spam input only contains typed message and headers
        assert "Please review the PDF attachment and confirm." in sess['last_result']['message_text']
        assert "PDF bytes" not in sess['last_result']['message_text']


def test_typed_email_with_csv_import(client):
    """
    Verify typed email + CSV resolves to Email Import mode,
    replacing the email body with CSV content but keeping form headers.
    """
    import io
    csv_data = b"label,text\nham,\"Classify this body instead of the textarea.\""
    response = client.post('/predict', data={
        'sender': 'boss@work.com',
        'subject': 'CSV Import Test',
        'message': 'This textarea should be replaced.',
        'file_upload': (io.BytesIO(csv_data), 'import.csv')
    }, headers={'X-Requested-With': 'XMLHttpRequest'})
    
    assert response.status_code == 200
    json_data = response.get_json()
    assert json_data['attachment']['filename'] == ""
    
    with client.session_transaction() as sess:
        assert sess['processing_mode'] == 'Email Import'
        assert "Classify this body instead of the textarea." in sess['last_result']['message_text']
        assert "This textarea should be replaced." not in sess['last_result']['message_text']
        assert "boss@work.com" in sess['last_result']['message_text']





def test_dynamic_threat_factor_analysis(client):
    """
    Verifies that every threat factor dynamically reflects actual analysis results
    across different email/attachment types.
    """
    from app import app
    app.config['SHOW_DEBUG_PANEL'] = True

    # 1. Normal/Safe email: satyamkumar@gmail.com, Project Review, github link
    response = client.post('/predict', data=dict(
        sender='satyamkumar@gmail.com',
        subject='Project Review',
        message='You can check my repositories and can give your honest opinions and suggestions for my projects: https://github.com/SatyamKumar-info'
    ), headers={'X-Requested-With': 'XMLHttpRequest'})
    assert response.status_code == 200
    json_data = response.get_json()
    html = json_data['html']
    # GitHub URL is safe, so links score must be 0 (styled with green None detected)
    assert '✔ None detected' in html
    
    with client.session_transaction() as sess:
        cached = sess['last_result']
        threat_scores = cached['threat_scores']
        assert threat_scores['links'] == 0
        assert threat_scores['urgency'] == 0
        assert threat_scores['promo'] == 0
        assert threat_scores['domain'] == 0
        assert threat_scores['behavior'] == 0
        assert threat_scores['attachment'] is None
        
        # Threat Factor Trace check
        debug_info = cached['debug_info']
        assert 'threat_factor_trace' in debug_info
        trace = debug_info['threat_factor_trace']
        assert "Found 0 urgency keywords" in trace['urgency_source']
        assert trace['promo_keywords'] == []
        assert "Trusted (gmail.com)" in trace['sender_trust']
        assert "Highest Risk Score: 0 (Safe)" in trace['url_risk']
        assert trace['attachment_risk'] == "No attachment"
        assert trace['behavior_score'] == 0

    # 2. Spam email: contains promo words, urgency words
    response = client.post('/predict', data=dict(
        sender='spammer@badtld.xyz',
        subject='WIN CASH PRIZE IMMEDIATELY',
        message='ACT NOW to win free cash and claim your prize reward money! Deadline expires fast.'
    ), headers={'X-Requested-With': 'XMLHttpRequest'})
    assert response.status_code == 200
    with client.session_transaction() as sess:
        threat_scores = sess['last_result']['threat_scores']
        assert threat_scores['urgency'] > 0
        assert threat_scores['promo'] > 0
        assert threat_scores['domain'] == 80  # xyz is a suspicious TLD
        assert threat_scores['behavior'] >= 40  # TLD behavior modifier

    # 3. Phishing email: contains a dangerous URL
    response = client.post('/predict', data=dict(
        sender='hacker@phishingsite.com',
        subject='Important Update',
        message='Please log in to your account here: http://secure-update-bank.com'
    ), headers={'X-Requested-With': 'XMLHttpRequest'})
    assert response.status_code == 200
    with client.session_transaction() as sess:
        threat_scores = sess['last_result']['threat_scores']
        assert threat_scores['links'] >= 50  # Risk score mapped from phishing report
        assert threat_scores['domain'] == 100  # Unknown domain escalates to 100 on malicious indicators

    # 4. Safe Attachment: invoice.pdf
    import io
    response = client.post('/predict', data=dict(
        sender='billing@trusted.com',
        subject='Monthly Invoice',
        message='Attached is your monthly billing statement.',
        attachment=(io.BytesIO(b"PDF data"), 'invoice.pdf')
    ), headers={'X-Requested-With': 'XMLHttpRequest'})
    assert response.status_code == 200
    with client.session_transaction() as sess:
        threat_scores = sess['last_result']['threat_scores']
        assert threat_scores['attachment'] == 0

    # 5. Dangerous Attachment: payload.exe
    response = client.post('/predict', data=dict(
        sender='malicious@hacker.com',
        subject='Urgent Update',
        message='Run this update patch immediately.',
        attachment=(io.BytesIO(b"EXE data"), 'patch.exe')
    ), headers={'X-Requested-With': 'XMLHttpRequest'})
    assert response.status_code == 200
    with client.session_transaction() as sess:
        threat_scores = sess['last_result']['threat_scores']
        assert threat_scores['attachment'] == 95
