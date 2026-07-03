import os
import unittest
import tempfile
import sqlite3
from flask import session
import app as flask_app
import model_helper

class MailNestTestCase(unittest.TestCase):
    def setUp(self):
        # Create a temporary database file
        self.db_fd, self.db_path = tempfile.mkstemp()
        flask_app.DATABASE = self.db_path
        
        # Configure app for testing
        flask_app.app.config['TESTING'] = True
        flask_app.app.config['WTF_CSRF_ENABLED'] = False
        self.client = flask_app.app.test_client()
        
        # Initialize the database schema
        flask_app.init_db()
        
        # Force model_helper to load model for the test
        model_helper.init_model()

    def tearDown(self):
        # Close database and remove temporary file
        os.close(self.db_fd)
        os.unlink(self.db_path)

    def test_database_initialization(self):
        """Verifies database tables are created correctly."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        
        # Check tables exist
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
        tables = [row[0] for row in cursor.fetchall()]
        
        self.assertIn('users', tables)
        self.assertIn('predictions', tables)
        self.assertIn('history', tables)
        self.assertIn('settings', tables)
        conn.close()

    def test_model_prediction(self):
        """Verifies classification inferences are correct."""
        # Test spam detection
        res_spam = model_helper.predict_message("FREE entries in match win cash bonus prize! claim now!")
        self.assertEqual(res_spam['prediction'], 'spam')
        self.assertIn('Financial Hook', res_spam['indicators'])
        
        # Test ham detection
        res_ham = model_helper.predict_message("Hello Clara, are we still meeting for lunch at 12?")
        self.assertEqual(res_ham['prediction'], 'ham')
        self.assertIn('Clean Structure', res_ham['indicators'])

    def test_landing_page(self):
        """Verifies public landing page loads correctly."""
        response = self.client.get('/')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'MailNest', response.data)
        self.assertIn(b'Cultivate a Peaceful', response.data)

    def test_user_signup_and_signin(self):
        """Verifies user registration and subsequent login flow."""
        # 1. Signup new user
        response = self.client.post('/signup', data=dict(
            fullname='Clara Gardner',
            username='clara_nest',
            password='secret_password'
        ), follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Clara Gardner', response.data)
        
        # Check user database insertion
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        user = cursor.execute("SELECT fullname FROM users WHERE username = 'clara_nest'").fetchone()
        self.assertIsNotNone(user)
        self.assertEqual(user[0], 'Clara Gardner')
        
        # Check settings created
        settings = cursor.execute("SELECT sensitivity FROM settings WHERE user_id = 1").fetchone()
        self.assertIsNotNone(settings)
        self.assertEqual(settings[0], 0.5)
        conn.close()

        # 2. Log out
        self.client.get('/logout')

        # 3. Sign in back
        response = self.client.post('/login', data=dict(
            username='clara_nest',
            password='secret_password'
        ), follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Hello, Clara Gardner', response.data)

    def test_guest_prediction(self):
        """Verifies anonymous prediction processing."""
        response = self.client.post('/predict', data=dict(
            message='Win a free cash prize! Click here.'
        ), headers={'X-Requested-With': 'XMLHttpRequest'})
        
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data['success'])
        self.assertEqual(data['prediction'], 'spam')
        self.assertIn('Spam detected', data['html'])
        
        # Verify guest prediction saved to database with user_id NULL
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        pred = cursor.execute("SELECT user_id, prediction FROM predictions").fetchone()
        self.assertIsNotNone(pred)
        self.assertIsNone(pred[0])
        self.assertEqual(pred[1], 'spam')
        conn.close()

    def test_registered_user_prediction_and_history(self):
        """Verifies logged-in user classifications are registered to history."""
        # Login
        self.client.post('/signup', data=dict(
            fullname='Clara Gardner',
            username='clara_nest',
            password='secret_password'
        ), follow_redirects=True)
        
        # Submit prediction
        self.client.post('/predict', data=dict(
            message='Hello Clara, are we still meeting for lunch at 12?'
        ), headers={'X-Requested-With': 'XMLHttpRequest'})
        
        # Access history registry
        response = self.client.get('/history')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'meeting for lunch', response.data)
        self.assertIn(b'ham', response.data)

    def test_history_table_filters(self):
        """Verifies history page reads from history and applies filters."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO history (email_text, prediction, confidence, timestamp) VALUES (?, ?, ?, ?)",
            ("Win a cash prize now", "spam", 0.95, "2026-07-03 12:00:00")
        )
        cursor.execute(
            "INSERT INTO history (email_text, prediction, confidence, timestamp) VALUES (?, ?, ?, ?)",
            ("Project lunch update", "ham", 0.88, "2026-07-03 13:00:00")
        )
        conn.commit()
        conn.close()

        response = self.client.get('/history?q=lunch&filter=ham')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Project lunch update', response.data)
        self.assertIn(b'ham', response.data)
        self.assertNotIn(b'Win a cash prize now', response.data)

    def test_analytics_uses_history_table(self):
        """Verifies analytics metrics and chart payloads use history records."""
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute(
            "INSERT INTO history (email_text, prediction, confidence, timestamp) VALUES (?, ?, ?, ?)",
            ("Urgent click claim free prize", "spam", 0.90, "2026-07-01 09:00:00")
        )
        cursor.execute(
            "INSERT INTO history (email_text, prediction, confidence, timestamp) VALUES (?, ?, ?, ?)",
            ("Lunch plan for project team", "ham", 0.80, "2026-07-02 09:00:00")
        )
        cursor.execute(
            "INSERT INTO history (email_text, prediction, confidence, timestamp) VALUES (?, ?, ?, ?)",
            ("Verify account password now", "spam", 0.70, "2026-07-02 10:00:00")
        )
        conn.commit()
        conn.close()

        response = self.client.get('/analytics')
        self.assertEqual(response.status_code, 200)
        self.assertIn(b'Total Scanned', response.data)
        self.assertIn(b'>3</div>', response.data)
        self.assertIn(b'>2</div>', response.data)
        self.assertIn(b'>1</div>', response.data)
        self.assertIn(b'80.0%', response.data)
        self.assertIn(b'66.7%', response.data)
        self.assertIn(b'33.3%', response.data)
        self.assertIn(b'click', response.data)
        self.assertIn(b'spamHamPieChart', response.data)
        self.assertIn(b'suspiciousWordsBarChart', response.data)
        self.assertIn(b'spamTrendLineChart', response.data)

    def test_feedback_loop(self):
        """Verifies feedback triggers correction updates."""
        # Create a mock prediction record
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        cursor.execute("INSERT INTO predictions (message_text, prediction, confidence, indicators) VALUES (?, ?, ?, ?)",
                       ("test message", "spam", 0.99, "Urgent Tone"))
        prediction_id = cursor.lastrowid
        conn.commit()
        conn.close()
        
        # Submit feedback with full payload
        response = self.client.post('/feedback', data=dict(
            prediction_id=prediction_id,
            predicted_label='spam',
            corrected_label='spam',
            email_text='test message',
            feedback='correct'
        ), headers={'X-Requested-With': 'XMLHttpRequest'})
        
        self.assertEqual(response.status_code, 200)
        data = response.get_json()
        self.assertTrue(data['success'])
        
        # Verify predictions.feedback column updated
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        feedback = cursor.execute("SELECT feedback FROM predictions WHERE id = ?", (prediction_id,)).fetchone()
        self.assertEqual(feedback[0], 'correct')
        
        # Verify feedback table row inserted
        fb_row = cursor.execute("SELECT predicted_label, corrected_label FROM feedback WHERE prediction_id = ?",
                                (prediction_id,)).fetchone()
        self.assertIsNotNone(fb_row)
        self.assertEqual(fb_row[0], 'spam')
        self.assertEqual(fb_row[1], 'spam')
        conn.close()


    def test_unauthorized_settings_redirect(self):
        """Verifies settings views block anonymous sessions."""
        response = self.client.get('/settings', follow_redirects=True)
        self.assertIn(b'Please sign in to manage your settings.', response.data)

    def test_settings_updates(self):
        """Verifies preferences modifications persist."""
        # Signup
        self.client.post('/signup', data=dict(
            fullname='Clara Gardner',
            username='clara_nest',
            password='secret_password'
        ), follow_redirects=True)
        
        # Update preferences
        response = self.client.post('/settings', data=dict(
            action='preferences',
            sensitivity=0.8,
            notify=1
        ), follow_redirects=True)
        self.assertEqual(response.status_code, 200)
        
        # Check update in DB
        conn = sqlite3.connect(self.db_path)
        cursor = conn.cursor()
        settings = cursor.execute("SELECT sensitivity, notify FROM settings WHERE user_id = 1").fetchone()
        self.assertEqual(settings[0], 0.8)
        self.assertEqual(settings[1], 1)
        conn.close()

if __name__ == '__main__':
    unittest.main()
