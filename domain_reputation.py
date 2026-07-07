# -*- coding: utf-8 -*-
"""
domain_reputation.py

This module implements an Offline Trusted Domain Reputation Engine.
It maintains an offline list of trusted domains and matches them
against input domains (including subdomains) without using external APIs,
WHOIS, or VirusTotal.
"""

# Well-structured offline whitelist of trusted domains and their organizations
TRUSTED_DOMAINS = {
    "github.com": {"organization": "GitHub", "base_domain": "github.com"},
    "google.com": {"organization": "Google", "base_domain": "google.com"},
    "drive.google.com": {"organization": "Google", "base_domain": "drive.google.com"},
    "docs.google.com": {"organization": "Google", "base_domain": "docs.google.com"},
    "mail.google.com": {"organization": "Google", "base_domain": "mail.google.com"},
    "gmail.com": {"organization": "Google", "base_domain": "gmail.com"},
    "microsoft.com": {"organization": "Microsoft", "base_domain": "microsoft.com"},
    "office.com": {"organization": "Microsoft", "base_domain": "office.com"},
    "outlook.com": {"organization": "Microsoft", "base_domain": "outlook.com"},
    "live.com": {"organization": "Microsoft", "base_domain": "live.com"},
    "linkedin.com": {"organization": "LinkedIn", "base_domain": "linkedin.com"},
    "stackoverflow.com": {"organization": "Stack Overflow", "base_domain": "stackoverflow.com"},
    "openai.com": {"organization": "OpenAI", "base_domain": "openai.com"},
    "python.org": {"organization": "Python", "base_domain": "python.org"},
    "mozilla.org": {"organization": "Mozilla", "base_domain": "mozilla.org"},
    "ubuntu.com": {"organization": "Ubuntu", "base_domain": "ubuntu.com"},
    "apple.com": {"organization": "Apple", "base_domain": "apple.com"},
    "amazon.com": {"organization": "Amazon", "base_domain": "amazon.com"},
    "paypal.com": {"organization": "PayPal", "base_domain": "paypal.com"},
    "cloudflare.com": {"organization": "Cloudflare", "base_domain": "cloudflare.com"},
    "gitlab.com": {"organization": "GitLab", "base_domain": "gitlab.com"},
    "bitbucket.org": {"organization": "Bitbucket", "base_domain": "bitbucket.org"},
    "reddit.com": {"organization": "Reddit", "base_domain": "reddit.com"},
    "wikipedia.org": {"organization": "Wikipedia", "base_domain": "wikipedia.org"},
    "youtube.com": {"organization": "YouTube", "base_domain": "youtube.com"}
}


def check_domain_reputation(domain: str) -> dict:
    """
    Checks if a domain belongs to a trusted organization offline.
    
    Args:
        domain (str): The domain to check (e.g. 'github.com', 'api.github.com').
        
    Returns:
        dict: A dictionary matching the required format.
    """
    if not domain:
        return {
            "trusted": False,
            "organization": None
        }

    # Normalize domain name
    domain_lower = domain.strip().lower().rstrip('.')

    # Find matches in whitelist
    matching_keys = []
    for trusted_key in TRUSTED_DOMAINS:
        if domain_lower == trusted_key or domain_lower.endswith('.' + trusted_key):
            matching_keys.append(trusted_key)

    if matching_keys:
        # Pick the most specific match (longest key)
        best_match = max(matching_keys, key=len)
        info = TRUSTED_DOMAINS[best_match]
        return {
            "trusted": True,
            "organization": info["organization"],
            "base_domain": info["base_domain"],
            "confidence": 100
        }

    return {
        "trusted": False,
        "organization": None
    }
