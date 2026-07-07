# -*- coding: utf-8 -*-
"""
confidence_calibrator.py

This module implements the Intelligent Confidence Calibration Engine.
It runs as a post-processing layer after spam inference and security/phishing analysis,
adjusting the final confidence score based on trust signals and heuristics.
"""

def calibrate_prediction(
    raw_prob: float,
    phishing_result: dict,
    trusted_domain_result: dict,
    heuristic_scores: dict,
    sender: str,
    indicators: list
) -> dict:
    """
    Calibrates the classification confidence based on security and trust heuristics.
    
    Args:
        raw_prob (float): The raw ML probability of being Spam (0.0 to 1.0).
        phishing_result (dict): Output from phishing detector.
        trusted_domain_result (dict): Trusted domain reputation result.
        heuristic_scores (dict): Dictionary of gateway heuristic scores.
        sender (str): Email sender address.
        indicators (list): List of detected threat indicators.
        
    Returns:
        dict: Calibration result containing original probability, calibrated probability,
              adjustment value, list of applied reasons, and the final prediction.
    """
    # 1. Parse inputs safely
    p_result = phishing_result or {}
    phish_risk = float(p_result.get('overall_risk', 0.0))
    dangerous_urls = int(p_result.get('dangerous_urls', 0))
    
    # Resolve Trusted Domain indicator
    # Check if trusted_domain_result has trusted=True, or if any report in phishing_result is trusted
    is_trusted_url = False
    if trusted_domain_result and trusted_domain_result.get('trusted'):
        is_trusted_url = True
    elif p_result.get('reports'):
        for rep in p_result['reports']:
            if rep.get('trusted_domain', {}).get('trusted'):
                is_trusted_url = True
                break
                
    h_scores = heuristic_scores or {}
    urgency_score = float(h_scores.get('urgency_score', 0.0))
    promo_score = float(h_scores.get('promotion_score', 0.0))
    behavior_score = float(h_scores.get('behavior_score', 0.0))
    sender_score = float(h_scores.get('sender_score', 0.0))
    
    # Resolve safe sender
    # If sender_score <= 30 (like gmail.com in free domains), it is safe.
    # Also if the domain is explicitly trusted, it's safe.
    is_safe_sender = (sender_score <= 30)
    
    # 2. Track applied and skipped rules
    applied_rules = []
    skipped_rules = []
    
    # 3. Calculate adjustments
    adjustment = 0.0
    
    # Rule 4: Priority override for high phishing risk
    if phish_risk > 70:
        skipped_rules.append("Rule 4: Phishing Risk High Override (Original probability kept)")
        # Skip other rules
        calibrated_prob = raw_prob
    else:
        # Check Rule 1
        if is_trusted_url and phish_risk < 20:
            adjustment -= 0.20
            applied_rules.append({
                "rule": "Rule 1: Trusted Domain & Low Phishing Risk",
                "reduction": -0.20,
                "description": "Trusted Domain URL detected with very low phishing risk."
            })
        else:
            skipped_rules.append("Rule 1: Trusted Domain & Low Phishing Risk (Not met)")
            
        # Check Rule 2
        if urgency_score < 20 and promo_score < 20 and behavior_score < 20:
            adjustment -= 0.10
            applied_rules.append({
                "rule": "Rule 2: Low-Risk Heuristics",
                "reduction": -0.10,
                "description": "Urgency, Promotion, and Behavior scores are all below threshold."
            })
        else:
            skipped_rules.append("Rule 2: Low-Risk Heuristics (Not met)")
            
        # Check Rule 3
        # No phishing means phishing risk is low/zero (e.g. phish_risk < 20 or level is Safe)
        no_phishing = (phish_risk < 20)
        if is_trusted_url and dangerous_urls == 0 and no_phishing and is_safe_sender:
            adjustment -= 0.15
            applied_rules.append({
                "rule": "Rule 3: Trust & Safe Sender Alignment",
                "reduction": -0.15,
                "description": "Trusted domain URL present with safe sender domain and zero dangerous links."
            })
        else:
            skipped_rules.append("Rule 3: Trust & Safe Sender Alignment (Not met)")
            
        # Compute adjusted probability
        calibrated_prob = raw_prob + adjustment
        
    # Rule 5: Keep calibrated probability bounded in [0.05, 0.99]
    calibrated_prob = max(0.05, min(0.99, calibrated_prob))
    
    # Determine final prediction based on calibrated probability threshold (0.50)
    final_prediction = "spam" if calibrated_prob >= 0.50 else "ham"
    
    return {
        "original_probability": raw_prob,
        "calibrated_probability": calibrated_prob,
        "confidence_adjustment": adjustment,
        "applied_rules": applied_rules,
        "skipped_rules": skipped_rules,
        "final_prediction": final_prediction
    }
