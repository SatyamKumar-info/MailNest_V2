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
