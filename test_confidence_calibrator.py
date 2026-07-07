# -*- coding: utf-8 -*-
"""
test_confidence_calibrator.py
"""

import pytest
import confidence_calibrator

def test_rule_1_calibration():
    # Trusted Domain = True, Phishing Risk < 20
    # To isolate Rule 1 and avoid Rule 3, we set sender_score = 100 (unsafe sender)
    # Expected: 20% reduction (0.85 -> 0.65)
    res = confidence_calibrator.calibrate_prediction(
        raw_prob=0.85,
        phishing_result={"overall_risk": 10.0, "reports": [{"trusted_domain": {"trusted": True}}]},
        trusted_domain_result=None,
        heuristic_scores={"urgency_score": 50, "promotion_score": 50, "behavior_score": 50, "sender_score": 100},
        sender="random@example.com",
        indicators=[]
    )
    
    assert res["original_probability"] == 0.85
    assert res["calibrated_probability"] == pytest.approx(0.65)
    assert res["confidence_adjustment"] == pytest.approx(-0.20)
    assert len(res["applied_rules"]) == 1
    assert "Rule 1" in res["applied_rules"][0]["rule"]

def test_rule_2_calibration():
    # Urgency < 20, Promotion < 20, Behavior < 20
    # To isolate Rule 2, we set trusted_domain = False (so Rule 1 and Rule 3 are skipped)
    # Expected: 10% reduction (0.85 -> 0.75)
    res = confidence_calibrator.calibrate_prediction(
        raw_prob=0.85,
        phishing_result={"overall_risk": 0.0, "reports": []},
        trusted_domain_result=None,
        heuristic_scores={"urgency_score": 10, "promotion_score": 15, "behavior_score": 5, "sender_score": 100},
        sender="random@example.com",
        indicators=[]
    )
    
    assert res["calibrated_probability"] == pytest.approx(0.75)
    assert res["confidence_adjustment"] == pytest.approx(-0.10)
    assert len(res["applied_rules"]) == 1
    assert "Rule 2" in res["applied_rules"][0]["rule"]

def test_rule_3_calibration():
    # Rule 3: Trusted Domain AND No dangerous URLs AND No phishing AND Safe sender
    # To test Rule 1 + Rule 3 (with high urgency score to skip Rule 2)
    res = confidence_calibrator.calibrate_prediction(
        raw_prob=0.85,
        phishing_result={
            "overall_risk": 5.0, 
            "dangerous_urls": 0,
            "reports": [{"trusted_domain": {"trusted": True}}]
        },
        trusted_domain_result=None,
        heuristic_scores={"urgency_score": 50, "promotion_score": 50, "behavior_score": 50, "sender_score": 10},
        sender="gmail.com",
        indicators=[]
    )
    
    # Rule 1 applies (-20%)
    # Rule 3 applies (-15%)
    # Total = -35%
    # 0.85 - 0.35 = 0.50
    assert res["calibrated_probability"] == pytest.approx(0.50)
    assert res["confidence_adjustment"] == pytest.approx(-0.35)
    assert len(res["applied_rules"]) == 2

def test_all_rules_combined():
    # Rule 1 + Rule 2 + Rule 3 all met
    res = confidence_calibrator.calibrate_prediction(
        raw_prob=0.85,
        phishing_result={
            "overall_risk": 5.0, 
            "dangerous_urls": 0,
            "reports": [{"trusted_domain": {"trusted": True}}]
        },
        trusted_domain_result=None,
        heuristic_scores={"urgency_score": 10, "promotion_score": 10, "behavior_score": 10, "sender_score": 10},
        sender="gmail.com",
        indicators=[]
    )
    
    # 0.85 - 20% (Rule 1) - 10% (Rule 2) - 15% (Rule 3) = 0.40
    assert res["calibrated_probability"] == pytest.approx(0.40)
    assert res["confidence_adjustment"] == pytest.approx(-0.45)
    assert res["final_prediction"] == "ham"

def test_rule_4_high_phishing_override():
    # Phishing Risk > 70
    # Expected: ignore all adjustments, keep original probability
    res = confidence_calibrator.calibrate_prediction(
        raw_prob=0.85,
        phishing_result={
            "overall_risk": 75.0, 
            "dangerous_urls": 0,
            "reports": [{"trusted_domain": {"trusted": True}}]
        },
        trusted_domain_result=None,
        heuristic_scores={"urgency_score": 10, "promotion_score": 10, "behavior_score": 10, "sender_score": 10},
        sender="gmail.com",
        indicators=[]
    )
    
    assert res["calibrated_probability"] == pytest.approx(0.85)
    assert res["confidence_adjustment"] == pytest.approx(0.0)
    assert len(res["applied_rules"]) == 0
    assert "Rule 4" in res["skipped_rules"][0]

def test_rule_5_clamping():
    # Test lower bound clamp at 5%
    res_low = confidence_calibrator.calibrate_prediction(
        raw_prob=0.10,
        phishing_result={"overall_risk": 5.0, "reports": [{"trusted_domain": {"trusted": True}}]},
        trusted_domain_result=None,
        heuristic_scores={"urgency_score": 10, "promotion_score": 10, "behavior_score": 10, "sender_score": 10},
        sender="gmail.com",
        indicators=[]
    )
    # Raw prob 0.10 - 0.45 = -0.35, clamped to 0.05
    assert res_low["calibrated_probability"] == pytest.approx(0.05)
    
    # Test upper bound clamp at 99%
    res_high = confidence_calibrator.calibrate_prediction(
        raw_prob=0.999,
        phishing_result={"overall_risk": 80.0},
        trusted_domain_result=None,
        heuristic_scores={"urgency_score": 80, "promotion_score": 80, "behavior_score": 80, "sender_score": 80},
        sender="gmail.com",
        indicators=[]
    )
    # 0.999 clamped to 0.99
    assert res_high["calibrated_probability"] == pytest.approx(0.99)
