# -*- coding: utf-8 -*-
"""
security_reasoner.py

This module implements the Context-Aware Security Decision Engine for MailNest.
It combines all security assessment dimensions (ML spam, phishing, reputation,
attachment analytics, heuristic scoring) into a unified master score, a SOC
analyst-style narrative explanation, and a detailed rule trace.
"""

from sender_reputation import is_trusted_sender

def generate_security_summary(
    prediction: str,
    confidence: float,
    phishing_result: dict,
    attachment_result: dict,
    threat_scores: dict,
    trusted_domain: bool,
    sender: str,
    subject: str,
    message: str
) -> dict:
    """
    Combines all security metrics to compute an overall security score (0-100),
    level classification, bulleted positive/risk signals, and a human-like SOC analyst explanation.
    
    Args:
        prediction (str): 'spam' or 'ham'
        confidence (float): ML spam classification confidence percentage (0.0 to 100.0)
        phishing_result (dict): Phishing analysis report
        attachment_result (dict): Attachment security analysis report
        threat_scores (dict): Heuristic scores (urgency, links, domain, promo)
        trusted_domain (bool): Trusted domain reputation flag
        sender (str): Email sender address
        subject (str): Email subject
        message (str): Email message body
        
    Returns:
        dict: Containing security_score, security_level, explanation, positives, risks, recommendation,
              and a rule_trace dictionary for developer debugging.
    """
    # 1. Normalize Inputs
    p_result = phishing_result or {}
    phish_risk = float(p_result.get('overall_risk', 0.0))
    phish_level = str(p_result.get('overall_level', 'Safe')).lower()
    
    a_result = attachment_result or {}
    attach_filename = str(a_result.get('filename', ''))
    attach_risk = float(a_result.get('risk_score', 0.0))
    attach_level = str(a_result.get('risk_level', 'Safe')).lower()
    attach_cat = str(a_result.get('category', 'None')).lower()
    
    t_scores = threat_scores or {}
    urgency_val = float(t_scores.get('urgency', 0.0))
    promo_val = float(t_scores.get('promo', 0.0))
    domain_val = float(t_scores.get('domain', 0.0))
    
    text_lower = f"{subject or ''} {message or ''}".lower()
    
    # 2. Extract Sender Domain
    sender_domain = ""
    is_sender_trusted = False
    if sender:
        parts = sender.split('@')
        sender_domain = parts[-1].strip().lower() if len(parts) > 1 else sender.strip().lower()
        is_sender_trusted = is_trusted_sender(sender_domain)
        
    # 3. Calculate Positive Trust Points (Base: 50)
    trust_elements = []
    
    # Trusted sender
    if is_sender_trusted:
        trust_elements.append(("Whitelisted Sender Domain", 20, "Sender domain belongs to trusted whitelist"))
        
    # Trusted URL
    # Either trusted_domain flag is True or phishing_result reports a trusted domain match
    has_trusted_url = bool(trusted_domain)
    if p_result.get('reports'):
        for rep in p_result['reports']:
            if rep.get('trusted_domain', {}).get('trusted'):
                has_trusted_url = True
                break
    if has_trusted_url:
        trust_elements.append(("Trusted URL Domain", 25, "Contains verified URL associated with known organization"))
        
    # Safe attachment (no attachment or risk score == 0)
    if not attach_filename or (attach_risk == 0 and attach_level == 'safe'):
        trust_elements.append(("Safe Attachment Profile", 15, "No attachment or attachment flagged as clean"))
        
    # No urgency
    if urgency_val <= 20:
        trust_elements.append(("Low Urgency", 10, "No urgency triggers or high-priority pressure words"))
        
    # No promotional wording
    if promo_val <= 15:
        trust_elements.append(("Clean Heuristic Profile", 10, "No promotional, cash bait, or discount wording"))
        
    # No phishing
    if phish_risk == 0 or phish_level == 'safe':
        trust_elements.append(("No Phishing Indicators", 25, "Zero dangerous or suspicious URLs identified"))
        
    # 4. Calculate Risk Points
    risk_elements = []
    
    # Unknown sender
    if not is_sender_trusted:
        risk_elements.append(("Unknown Sender", 15, "Sender is not on the trusted reputation whitelist"))
        
    # Unsafe attachment
    if attach_filename and attach_risk > 0:
        risk_elements.append(("Suspicious Attachment", 30, f"Attachment has a non-zero risk score of {attach_risk}"))
        
    # High/Moderate phishing score
    if phish_risk >= 70:
        risk_elements.append(("High Phishing Threat", 40, f"Phishing risk score is critical ({phish_risk}%)"))
    elif phish_risk >= 30:
        risk_elements.append(("Moderate Phishing Threat", 20, f"Phishing risk score is moderate ({phish_risk}%)"))
        
    # Urgency
    if urgency_val >= 50:
        risk_elements.append(("Urgent Tone", 15, f"High urgency score ({urgency_val}%) indicates high pressure"))
        
    # Promotional wording
    if promo_val >= 50:
        risk_elements.append(("Promotional Content", 15, f"Promotional score ({promo_val}%) indicates high commercial bait"))
        
    # Shortened URLs
    shortened_indicators = ['bit.ly', 'tinyurl.com', 't.co', 'freegift']
    if any(s in text_lower for s in shortened_indicators):
        risk_elements.append(("Shortened URLs", 15, "Body contains shortened links or redirects commonly used to mask targets"))
        
    # Executables
    if attach_cat == 'executable' or any(attach_filename.lower().endswith(ext) for ext in ['.exe', '.bat', '.cmd', '.sh', '.msi', '.vbs']):
        risk_elements.append(("Executable Attachment", 40, "Executable file detected, carrying high payload risk"))
        
    # Double extensions
    if attach_filename and len(attach_filename.split('.')) > 2:
        # e.g. document.pdf.exe
        risk_elements.append(("Double Extension", 25, "Attachment uses double extensions to masquerade its type"))
        
    # Macro documents
    macro_exts = ['.docm', '.xlsm', '.pptm', '.dotm', '.xltm']
    if any(attach_filename.lower().endswith(ext) for ext in macro_exts):
        risk_elements.append(("Macro Document", 25, "Macro-enabled office document detected, which could execute remote scripts"))
        
    # Financial hooks
    financial_keywords = ['invoice', 'wire transfer', 'payment', 'receipt', 'bank account', 'overdue', 'billing', 'transaction']
    if any(kw in text_lower for kw in financial_keywords):
        risk_elements.append(("Financial Hook", 15, "Email context references bank accounts, payments, or invoices"))
        
    # Fake brand (Spoofing)
    spoof_brands = ['paypal', 'microsoft', 'google', 'netflix', 'amazon', 'apple', 'facebook']
    has_brand_mention = any(brand in text_lower for brand in spoof_brands)
    if has_brand_mention and sender_domain:
        # Check if the brand name is in the sender domain
        is_official = False
        for brand in spoof_brands:
            if brand in sender_domain:
                is_official = True
                break
        # If brand mentioned but sender domain is not an official domain matching the brand
        if not is_official and not is_sender_trusted:
            risk_elements.append(("Brand Spoofing Attempt", 25, "Mentions high-profile brand name but sent from unrelated domain"))
            
    # 5. Calculate Final Score (Base 50, clamp [0, 100])
    total_trust_score = sum(item[1] for item in trust_elements)
    total_risk_score = sum(item[1] for item in risk_elements)
    
    overall_security_score = 50 + total_trust_score - total_risk_score
    overall_security_score = max(0, min(100, overall_security_score))
    
    # 6. Classify Security Level
    if overall_security_score >= 90:
        security_level = "Excellent"
    elif overall_security_score >= 75:
        security_level = "Good"
    elif overall_security_score >= 50:
        security_level = "Moderate"
    elif overall_security_score >= 25:
        security_level = "Risky"
    else:
        security_level = "Critical"
        
    # 7. Generate Bullet Signals
    positives = [item[0] for item in trust_elements]
    risks = [item[0] for item in risk_elements]
    
    # 8. SOC Analyst narrative explanation
    explanation = ""
    if security_level in ["Excellent", "Good"]:
        parts_exp = []
        if is_sender_trusted:
            parts_exp.append("originates from a trusted sender")
        else:
            parts_exp.append("shows no signs of sender spoofing")
            
        if phish_risk == 0:
            parts_exp.append("contains no suspicious hyperlinks")
        elif has_trusted_url:
            parts_exp.append("contains only trusted links")
            
        if not attach_filename:
            parts_exp.append("has no attachments")
        elif attach_risk == 0:
            parts_exp.append("includes a safe attachment")
            
        if urgency_val <= 20 and promo_val <= 15:
            parts_exp.append("lacks urgent or promotional language")
            
        explanation = f"This email appears legitimate because it {', '.join(parts_exp[:-1])}, and {parts_exp[-1]}."
    elif security_level == "Moderate":
        explanation = (
            "This email exhibits moderate security concerns. While there are no active phishing indicators "
            "or malicious payloads detected, the sender domain is unknown and minor urgency or promotional language is present."
        )
    else:
        # Risky / Critical
        parts_exp = []
        if not is_sender_trusted:
            parts_exp.append("unknown sender origin")
        if phish_risk >= 30:
            parts_exp.append(f"high-risk links ({phish_risk}% risk)")
        if attach_filename and attach_risk > 0:
            parts_exp.append(f"a suspicious attachment ({attach_filename})")
        if urgency_val >= 50:
            parts_exp.append("highly urgent pressure words")
        if any(item[0] == "Brand Spoofing Attempt" for item in risk_elements):
            parts_exp.append("potential brand spoofing")
            
        explanation = f"This email appears suspicious because of several risk signals: {', '.join(parts_exp)}."

    # 9. Recommendation
    if security_level == "Excellent":
        recommendation = "This email is safe to open and interact with."
    elif security_level == "Good":
        recommendation = "This email appears safe, but exercise standard caution."
    elif security_level == "Moderate":
        recommendation = "Be cautious. Verify the sender's identity before clicking links or replying."
    elif security_level == "Risky":
        recommendation = "Do not click any links or download attachments. Confirm authenticity via out-of-band communication."
    else: # Critical
        recommendation = "High threat detected. Delete this email immediately and report it to your IT security team."
        
    # 10. Rule Trace details for Developer Debug
    rule_trace = {
        "trust_calculation": [f"{item[0]}: +{item[1]} pts ({item[2]})" for item in trust_elements],
        "risk_calculation": [f"{item[0]}: -{item[1]} pts ({item[2]})" for item in risk_elements],
        "base_score": 50,
        "total_trust": total_trust_score,
        "total_risk": total_risk_score,
        "unclamped_score": 50 + total_trust_score - total_risk_score
    }
    
    return {
        "security_score": overall_security_score,
        "security_level": security_level,
        "explanation": explanation,
        "positives": positives,
        "risks": risks,
        "recommendation": recommendation,
        "rule_trace": rule_trace
    }
