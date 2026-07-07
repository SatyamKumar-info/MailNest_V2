# -*- coding: utf-8 -*-
"""
Unit tests for the security_intelligence module.
"""

from security_intelligence import analyze_email_security

def test_safe_email():
    report = analyze_email_security(
        spam_prediction="ham",
        spam_confidence=99.0, # Ham confidence
        threat_scores={"urgency": 0, "links": 0, "domain": 0, "promo": 0},
        phishing_report={"overall_risk": 0, "overall_level": "Safe", "safe_urls": 0, "dangerous_urls": 0, "highest_risk": 0, "reports": []},
        indicators=[],
        sender="friend@gmail.com",
        subject="Lunch tomorrow",
        email_body="Hey! Are we still meeting for lunch tomorrow?"
    )
    
    assert report["security_score"] <= 20
    assert report["threat_level"] == "SAFE"
    assert report["attack_type"] == "Normal Email"
    assert "legitimate" in report["summary"]
    assert report["priority"] == "Low"

def test_phishing_credential_theft():
    # Simulate a critical phishing attack
    phish_report = {
        "overall_risk": 85,
        "overall_level": "Critical",
        "safe_urls": 0,
        "dangerous_urls": 1,
        "highest_risk": 85,
        "reports": [{"url": "https://paypa1.com/login", "risk": 85, "confidence": 90}]
    }
    
    report = analyze_email_security(
        spam_prediction="spam",
        spam_confidence=92.0,
        threat_scores={"urgency": 80, "links": 90, "domain": 50, "promo": 10},
        phishing_report=phish_report,
        indicators=["suspicious_links", "urgent_language"],
        sender="billing@paypa1-secure.xyz",
        subject="Urgent: Verify your account info immediately",
        email_body="Please login to your account immediately at http://paypa1.com/login"
    )
    
    assert report["security_score"] > 80
    assert report["threat_level"] == "CRITICAL"
    assert report["attack_type"] == "Credential Theft"
    assert "phishing" in report["summary"]
    assert report["priority"] == "Critical"
    assert report["risk_breakdown"]["phishing"] > 80
    assert report["risk_breakdown"]["behavior"] > 50

def test_marketing_spam():
    report = analyze_email_security(
        spam_prediction="spam",
        spam_confidence=88.0,
        threat_scores={"urgency": 10, "links": 0, "domain": 0, "promo": 85},
        phishing_report={"overall_risk": 0, "overall_level": "Safe", "safe_urls": 0, "dangerous_urls": 0, "highest_risk": 0, "reports": []},
        indicators=["promo_wording"],
        sender="offers@newsletter.com",
        subject="Get 50% off all shoes today only!",
        email_body="Click below to get your discount code for all shoes."
    )
    
    assert 40 <= report["security_score"] <= 80
    assert report["threat_level"] in ["MEDIUM", "HIGH"]
    assert report["attack_type"] == "Marketing Spam"
    assert "promotional spam" in report["summary"]
