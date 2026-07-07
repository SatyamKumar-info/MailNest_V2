# -*- coding: utf-8 -*-
import unittest
import sys
import os

# Add local path to ensure correct import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from security_reasoner import generate_security_summary


class TestSecurityReasoner(unittest.TestCase):
    def test_safe_email_trusted_sender(self):
        # Trusted sender, clean indicators, no attachment
        res = generate_security_summary(
            prediction="ham",
            confidence=95.0,
            phishing_result={
                "overall_risk": 0.0,
                "overall_level": "Safe",
                "reports": []
            },
            attachment_result={
                "filename": "",
                "category": "None",
                "risk_score": 0.0,
                "risk_level": "Safe",
                "reasons": []
            },
            threat_scores={
                "urgency": 10.0,
                "links": 0.0,
                "domain": 0.0,
                "promo": 5.0
            },
            trusted_domain=False,
            sender="support@gmail.com",
            subject="Meeting notes",
            message="Hi team, here are the meeting notes. Regards."
        )
        self.assertEqual(res["security_level"], "Excellent")
        self.assertGreaterEqual(res["security_score"], 90)
        self.assertIn("Whitelisted Sender Domain", res["positives"])
        self.assertIn("Safe Attachment Profile", res["positives"])
        self.assertNotIn("Unknown Sender", res["risks"])

    def test_dangerous_email_exe_attachment(self):
        # Unknown sender, executable attachment, urgent tone
        res = generate_security_summary(
            prediction="spam",
            confidence=99.0,
            phishing_result={
                "overall_risk": 10.0,
                "overall_level": "Safe",
                "reports": []
            },
            attachment_result={
                "filename": "patch.exe",
                "category": "Executable",
                "risk_score": 95.0,
                "risk_level": "Critical",
                "reasons": ["Executable file type"]
            },
            threat_scores={
                "urgency": 80.0,
                "links": 0.0,
                "domain": 80.0,
                "promo": 10.0
            },
            trusted_domain=False,
            sender="hacker@evil.com",
            subject="URGENT UPDATE REQUIRED",
            message="Run the attached patch immediately!"
        )
        self.assertEqual(res["security_level"], "Critical")
        self.assertLessEqual(res["security_score"], 24)
        self.assertIn("Executable Attachment", res["risks"])
        self.assertIn("Suspicious Attachment", res["risks"])
        self.assertIn("Unknown Sender", res["risks"])
        self.assertIn("Urgent Tone", res["risks"])

    def test_double_extension_and_macros(self):
        res = generate_security_summary(
            prediction="ham",
            confidence=50.0,
            phishing_result={"overall_risk": 0.0, "overall_level": "Safe"},
            attachment_result={
                "filename": "document.pdf.xlsm",
                "category": "Document",
                "risk_score": 50.0,
                "risk_level": "Medium",
                "reasons": []
            },
            threat_scores={"urgency": 10.0, "promo": 10.0},
            trusted_domain=False,
            sender="test@example.com",
            subject="Document",
            message="Here is the document."
        )
        self.assertIn("Double Extension", res["risks"])
        self.assertIn("Macro Document", res["risks"])

    def test_financial_hook_and_brand_spoofing(self):
        res = generate_security_summary(
            prediction="spam",
            confidence=85.0,
            phishing_result={"overall_risk": 0.0, "overall_level": "Safe"},
            attachment_result={},
            threat_scores={"urgency": 10.0, "promo": 10.0},
            trusted_domain=False,
            sender="alert-paypal@security-check.com",
            subject="Your PayPal Account is Limited",
            message="Please wire transfer payment to verify account."
        )
        self.assertIn("Financial Hook", res["risks"])
        self.assertIn("Brand Spoofing Attempt", res["risks"])

    def test_shortened_urls(self):
        res = generate_security_summary(
            prediction="spam",
            confidence=80.0,
            phishing_result={"overall_risk": 40.0, "overall_level": "Suspicious"},
            attachment_result={},
            threat_scores={"urgency": 10.0, "promo": 10.0},
            trusted_domain=False,
            sender="spam@spam.com",
            subject="Free Gift",
            message="Click here: http://bit.ly/freegift"
        )
        self.assertIn("Shortened URLs", res["risks"])
        self.assertIn("Moderate Phishing Threat", res["risks"])


if __name__ == "__main__":
    unittest.main()
