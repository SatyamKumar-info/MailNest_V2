# -*- coding: utf-8 -*-
"""
sender_reputation.py

This module contains a lightweight offline sender reputation list and logic
to check whether a sender's domain is trusted.
"""

from domain_reputation import check_domain_reputation

TRUSTED_SENDER_DOMAINS = {
    "gmail.com",
    "googlemail.com",
    "outlook.com",
    "hotmail.com",
    "live.com",
    "msn.com",
    "yahoo.com",
    "ymail.com",
    "icloud.com",
    "me.com",
    "proton.me",
    "protonmail.com",
    "zoho.com",
    "fastmail.com",
    "aol.com"
}

def is_trusted_sender(domain: str) -> bool:
    """
    Checks if a sender domain belongs to the trusted list offline.
    
    Args:
        domain (str): The domain to check (e.g. 'gmail.com').
        
    Returns:
        bool: True if the domain is trusted, False otherwise.
    """
    if not domain:
        return False
        
    domain_lower = domain.strip().lower().rstrip('.')
    
    # Check exact match or subdomain match against the sender whitelist
    for trusted in TRUSTED_SENDER_DOMAINS:
        if domain_lower == trusted or domain_lower.endswith('.' + trusted):
            return True
            
    # Fallback to general domain reputation whitelist
    rep = check_domain_reputation(domain_lower)
    if rep.get("trusted"):
        return True
        
    return False
