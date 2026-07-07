# -*- coding: utf-8 -*-
"""
MailNest - Security Intelligence Engine
Combines Spam ML predictions, rule-based phishing URL analysis,
threat factor progress scores, and metadata into a unified threat report.
"""

import re
import urllib.parse
from phishing_detector import check_brand_impersonation, is_valid_ip

# Suspected sender TLDs commonly used in malicious emails
SUSPICIOUS_TLDS = {
    'xyz', 'top', 'click', 'link', 'gq', 'cf', 'ml', 'ga', 
    'info', 'work', 'loan', 'download', 'racing', 'date'
}

# Popular brands for sender domain checks
POPULAR_BRANDS = [
    "paypal", "google", "amazon", "microsoft", "facebook", 
    "netflix", "apple", "bankofamerica", "chase", "wellsfargo"
]

def analyze_email_security(
    spam_prediction: str,
    spam_confidence: float,
    threat_scores: dict,
    phishing_report: dict,
    indicators: list,
    sender: str,
    subject: str,
    email_body: str
) -> dict:
    """
    Combines all individual security components into a single gateway assessment.
    
    Returns:
        dict: The final security intelligence report.
    """
    # Normalize inputs
    spam_pred = (spam_prediction or 'ham').lower()
    spam_conf = float(spam_confidence or 0.0)
    
    t_scores = threat_scores or {}
    urgency_val = float(t_scores.get('urgency', 0.0))
    links_val = float(t_scores.get('links', 0.0))
    domain_val = float(t_scores.get('domain', 0.0))
    promo_val = float(t_scores.get('promo', 0.0))
    
    p_report = phishing_report or {}
    url_risk = float(p_report.get('overall_risk', 0.0))
    url_highest = float(p_report.get('highest_risk', 0.0))
    url_reports = p_report.get('reports', [])
    safe_urls_count = int(p_report.get('safe_urls', 0))
    dangerous_urls_count = int(p_report.get('dangerous_urls', 0))
    
    # Resolve indicators list
    ind_list = []
    if isinstance(indicators, str):
        ind_list = [i.strip() for i in indicators.split(',') if i.strip()]
    elif isinstance(indicators, list):
        ind_list = indicators

    # 1. Calculate Spam Risk Score (0-100)
    ml_spam_score = spam_conf if spam_pred == 'spam' else (100.0 - spam_conf) * 0.1
    spam_score = min(100.0, 0.7 * ml_spam_score + 0.3 * promo_val)

    # 2. Calculate Phishing Risk Score (0-100)
    if not url_reports and not dangerous_urls_count:
        phishing_score = 0.0
    else:
        phishing_score = min(100.0, 0.8 * max(url_risk, url_highest) + 0.2 * links_val)

    # 3. Calculate Behavior Score (0-100)
    behavior_score = 0.0
    
    # Analyze sender domain & TLD reputation
    sender_clean = (sender or '').strip().lower()
    sender_domain = ""
    if '@' in sender_clean:
        sender_domain = sender_clean.split('@')[-1]
    
    if sender_domain:
        # Check suspicious TLDs
        tld = sender_domain.split('.')[-1]
        if tld in SUSPICIOUS_TLDS:
            behavior_score += 40.0
            
        # Check brand impersonation on sender domain
        impersonated, brand = check_brand_impersonation(sender_domain, POPULAR_BRANDS)
        if impersonated:
            behavior_score += 70.0
            
        # Check suspicious sender usernames
        username = sender_clean.split('@')[0]
        if any(term in username for term in ['support', 'admin', 'secure', 'update', 'service', 'verify']):
            behavior_score += 25.0
            
    # Uppercase ratio check in email body
    body_clean = email_body or ""
    letters = re.sub(r'[^a-zA-Z]', '', body_clean)
    if len(letters) > 15:
        uppercase = sum(1 for c in letters if c.isupper())
        ratio = uppercase / len(letters)
        if ratio > 0.30:
            behavior_score += min(45.0, (ratio - 0.30) * 100)
            
    behavior_score = min(100.0, behavior_score)

    # 4. Calculate Content Score (0-100)
    content_score = 0.0
    content_score += 0.4 * urgency_val
    content_score += 0.2 * domain_val
    content_score += len(ind_list) * 15.0
    
    # Suspicious keywords in subject or body
    keywords = re.findall(r'\b(urgent|verify|login|password|update|bank|wire|payment|invoice|card|limited|action|mandatory)\b', (subject + " " + body_clean).lower())
    content_score += len(set(keywords)) * 8.0
    content_score = min(100.0, content_score)

    # 5. Determine Overall Security Score (Risk Score, 0-100)
    # Higher score = higher threat / risk
    base_overall = 0.40 * phishing_score + 0.30 * spam_score + 0.15 * behavior_score + 0.15 * content_score
    
    # Threat multiplier / override for high phishing risks
    overall_score = max(base_overall, phishing_score * 0.95, spam_score * 0.85)
    overall_score = min(100.0, max(0.0, overall_score))
    overall_score = int(round(overall_score))

    # 6. Map Threat Level
    if overall_score <= 20:
        threat_level = "SAFE"
    elif overall_score <= 40:
        threat_level = "LOW"
    elif overall_score <= 60:
        threat_level = "MEDIUM"
    elif overall_score <= 80:
        threat_level = "HIGH"
    else:
        threat_level = "CRITICAL"

    # 7. Map Attack Type
    attack_type = "Unknown Threat"
    if overall_score <= 20:
        attack_type = "Normal Email"
    elif phishing_score > 60:
        # Check specific phishing characteristics
        has_login = any(re.search(r'\b(login|signin|verify|credentials)\b', url_rep.get('url', '').lower()) for url_rep in url_reports)
        has_bank = any(re.search(r'\b(bank|paypal|card|payment|wire|transfer)\b', url_rep.get('url', '').lower()) for url_rep in url_reports)
        
        if has_login:
            attack_type = "Credential Theft"
        elif has_bank:
            attack_type = "Financial Scam"
        else:
            attack_type = "Phishing"
    elif phishing_score > 20:
        # Lower risk links
        has_malicious = any(url_rep.get('risk', 0) > 75 for url_rep in url_reports)
        if has_malicious:
            attack_type = "Malicious URL"
        else:
            attack_type = "Suspicious Link"
    elif behavior_score > 60 and urgency_val > 40:
        attack_type = "Potential Business Email Compromise"
    elif spam_score > 50:
        if promo_val > 60:
            attack_type = "Marketing Spam"
        else:
            attack_type = "Spam"

    # 8. Generate Summary
    if overall_score <= 20:
        summary = "The email is likely legitimate."
    elif attack_type in ["Credential Theft", "Phishing", "Financial Scam"]:
        summary = "This email contains multiple phishing indicators and suspicious URLs."
    elif attack_type in ["Malicious URL", "Suspicious Link"]:
        summary = "The message contains suspicious links that may redirect to insecure pages."
    elif attack_type == "Potential Business Email Compromise":
        summary = "The message exhibits urgency indicators combined with suspicious sender credentials."
    elif attack_type in ["Spam", "Marketing Spam"]:
        summary = "The message appears to be promotional spam."
    else:
        summary = "The email exhibits multiple suspicious characteristics."

    # 9. Generate Recommendation
    if threat_level == "SAFE":
        recommendation = "You may safely open this email."
    elif threat_level == "LOW":
        recommendation = "Verify sender address before replying or downloading attachments."
    elif threat_level == "MEDIUM":
        recommendation = "Verify sender before interacting with links or requested actions."
    elif threat_level == "HIGH":
        recommendation = "Avoid clicking any links, replying, or downloading attachments."
    else:  # CRITICAL
        recommendation = "Delete immediately and report this message to your security administrator."

    # 10. Overall Confidence & Priority
    ml_confidence = spam_conf
    url_confidence = 0.0
    if url_reports:
        url_confidence = max(float(rep.get('confidence', 0.0)) for rep in url_reports)
        overall_conf = 0.5 * ml_confidence + 0.5 * url_confidence
    else:
        overall_conf = ml_confidence
        
    overall_conf = min(100.0, max(50.0, overall_conf)) # Keep confidence bounded reasonably
    confidence_str = f"{int(round(overall_conf))}%"

    # Priority mapping
    if overall_score <= 20:
        priority = "Low"
    elif overall_score <= 50:
        priority = "Medium"
    elif overall_score <= 80:
        priority = "High"
    else:
        priority = "Critical"

    return {
        "security_score": overall_score,
        "threat_level": threat_level,
        "attack_type": attack_type,
        "summary": summary,
        "recommendation": recommendation,
        "confidence": confidence_str,
        "priority": priority,
        "risk_breakdown": {
            "spam": int(round(spam_score)),
            "phishing": int(round(phishing_score)),
            "behavior": int(round(behavior_score)),
            "content": int(round(content_score))
        }
    }
