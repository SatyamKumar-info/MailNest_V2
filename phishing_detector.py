"""
phishing_detector.py

This module contains functions to extract URLs from text and analyze them for
phishing risks using heuristic rules. It calculates a risk score (0-100),
assigns a risk level (Safe, Low, Medium, High, Critical), generates a confidence score,
provides human-readable explanations, and provides a security recommendation.
"""

import re
from urllib.parse import urlparse
from typing import TypedDict, Optional
from domain_reputation import check_domain_reputation

# Default configuration for phishing detection
DEFAULT_CONFIG = {
    # Rule 3: Configurable URL length threshold
    "long_url_threshold": 75,
    
    # Rule 5: Configurable digit count/ratio thresholds
    "many_digits_threshold": 10,
    "digit_ratio_threshold": 0.2,
    
    # Rule 6: Configurable hyphen count threshold
    "many_hyphens_threshold": 3,
    
    # Rule 1: Unknown/Suspicious TLDs
    "suspicious_tlds": {
        "xyz", "top", "click", "loan", "win", 
        "club", "support", "gq", "cf", "tk", "ml", "ga"
    },
    
    # Rule 4: Suspicious words in URL
    "suspicious_words": {
        "login", "verify", "update", "secure", "confirm", 
        "account", "password", "bank", "wallet", "payment", 
        "signin", "bonus", "gift", "claim"
    },
    
    # Rule 7: Known URL shorteners
    "url_shorteners": {
        "bit.ly", "tinyurl", "t.co", "goo.gl", "rb.gy", "is.gd", "cli.re"
    },
    
    # New Feature 1: Popular brands for brand impersonation checks
    "popular_brands": [
        "paypal", "google", "amazon", "microsoft", "facebook", 
        "apple", "netflix", "instagram", "twitter", "yahoo"
    ],
    
    # New Feature 2: Suspicious subdomains
    "suspicious_subdomains": {
        "login", "verify", "secure", "signin", "account", "update", "auth", "support"
    },
    
    # New Feature 4: Suspicious ports
    "suspicious_ports": {
        "8080", "8888", "4444", "81", "8000"
    },
    
    # Risk weights for rules
    "weights": {
        "suspicious_tld": 25,
        "ip_domain": 40,
        "long_url": 15,
        "suspicious_word_base": 15,  # per word
        "suspicious_word_max": 45,   # max cap for suspicious words
        "many_digits": 15,
        "many_hyphens": 15,
        "url_shortener": 70,        # Rule 7: High Risk
        "contains_at": 70,          # Rule 8: High Risk
        "punycode": 90,             # Rule 9: Critical Risk
        
        # New weights for upgraded features
        "brand_impersonation": 60,
        "suspicious_subdomain": 25,
        "no_https": 15,
        "suspicious_port": 20
    }
}

class AnalysisResult(TypedDict):
    url: str
    risk: int
    risk_level: str
    reasons: list[str]
    parsed_domain: str
    url_length: int
    tld: str
    # New Feature 7: Richer Output fields
    confidence: int
    recommendation: str
    triggered_rules: list[str]
    trusted_domain: dict


def extract_urls(text: str) -> list[str]:
    """
    Extracts all potential URLs (including http/https, www, and plain domains/IPs)
    from the given text.

    Args:
        text (str): The email text or any text containing potential URLs.

    Returns:
        list[str]: A list of unique extracted URLs.
    """
    if not text:
        return []

    # Regex pattern to capture:
    # 1. URL schemes (http:// or https://)
    # 2. Subdomains starting with www.
    # 3. Valid IPv4 addresses (plain or with path)
    # 4. Plain domains (e.g. google.com, example.co.uk) with optional path
    pattern = (
        r'(?:https?://[^\s<>"]+'  # http(s)://...
        r'|www\.[^\s<>"]+'        # www...
        r'|\b(?:\d{1,3}\.){3}\d{1,3}\b(?:/[^\s<>"]*)?'  # IP address
        r'|\b(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,63}\b(?:/[^\s<>"]*)?)'  # Plain domain
    )
    
    candidates = re.findall(pattern, text)
    urls: list[str] = []
    
    for cand in candidates:
        cleaned = cand
        # Strip trailing punctuation commonly found at the end of sentences
        while cleaned and cleaned[-1] in '.,;:!?)"\'':
            cleaned = cleaned[:-1]
        
        # Strip leading quotes/parentheses if they matched by mistake
        while cleaned and cleaned[0] in '("':
            cleaned = cleaned[1:]
            
        if cleaned and cleaned not in urls:
            urls.append(cleaned)
            
    return urls


def is_valid_ip(domain: str) -> bool:
    """
    Checks if a domain string is a valid IPv4 address.
    """
    match = re.match(r'^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$', domain)
    if not match:
        return False
    return all(0 <= int(part) <= 255 for part in match.groups())


def parse_url_components(url: str) -> tuple[str, str]:
    """
    Parses a URL and extracts the clean domain name and its Top-Level Domain (TLD).

    Args:
        url (str): The URL to parse.

    Returns:
        tuple[str, str]: A tuple containing (domain, tld).
    """
    parsed_url = url
    # Prepend schema if missing to ensure urllib.parse.urlparse works correctly
    if not re.match(r'^https?://', url, re.IGNORECASE):
        if url.startswith('//'):
            parsed_url = 'http:' + url
        else:
            parsed_url = 'http://' + url

    try:
        parsed = urlparse(parsed_url)
        domain = parsed.hostname or ""
        domain = domain.rstrip('.')
    except Exception:
        domain = ""

    tld = ""
    if domain:
        if is_valid_ip(domain):
            tld = ""
        else:
            parts = domain.split('.')
            if len(parts) > 1:
                tld = parts[-1].lower()

    return domain, tld


def get_risk_level(score: int) -> str:
    """
    Maps a risk score (0-100) to a qualitative risk level.
    """
    if score <= 20:
        return "Safe"
    elif score <= 40:
        return "Low"
    elif score <= 60:
        return "Medium"
    elif score <= 80:
        return "High"
    else:
        return "Critical"


# New Feature 5: Security Recommendation Mapping
def get_recommendation(risk_level: str) -> str:
    """
    Returns a security action recommendation based on the risk level.
    """
    recommendations = {
        "Safe": "Proceed normally.",
        "Low": "Verify before clicking.",
        "Medium": "Exercise caution.",
        "High": "Avoid opening unless verified.",
        "Critical": "Do NOT click this link."
    }
    return recommendations.get(risk_level, "Exercise caution.")


# New Feature 1 Helper: Brand Impersonation Checker
def check_brand_impersonation(domain: str, popular_brands: list[str]) -> tuple[bool, str]:
    """
    Checks if a domain appears to impersonate any popular brands using character substitutions:
    o -> 0, l -> 1, i -> 1, e -> 3, a -> @, s -> 5.
    
    Returns:
        (is_impersonation, brand_name)
    """
    if not domain or is_valid_ip(domain):
        return False, ""
        
    domain_lower = domain.lower()
    
    # Construct possible character substitution translations.
    # Note: '1' can represent 'l' or 'i', so we test both possibilities.
    trans_l = domain_lower.translate(str.maketrans({
        '0': 'o', '1': 'l', '3': 'e', '@': 'a', '5': 's'
    }))
    trans_i = domain_lower.translate(str.maketrans({
        '0': 'o', '1': 'i', '3': 'e', '@': 'a', '5': 's'
    }))
    
    for brand in popular_brands:
        # If the brand name exists in the normalized string but NOT the original domain string,
        # it indicates character substitutions were used to obfuscate/impersonate the brand.
        if brand not in domain_lower:
            if brand in trans_l or brand in trans_i:
                return True, brand
    return False, ""


# New Feature 2 Helper: Subdomain Extractor
def extract_subdomains(domain: str) -> list[str]:
    """
    Extracts the subdomain parts of a domain name, handling standard multi-part TLDs.
    E.g., login.paypal.example.com -> ['login', 'paypal']
    """
    if not domain or is_valid_ip(domain):
        return []
        
    parts = domain.split('.')
    # Adjust for common double/multi-part TLDs (e.g. co.uk, com.cn, net.in)
    if len(parts) >= 3 and parts[-2].lower() in {"co", "com", "org", "net", "gov", "edu", "ac", "mil", "net", "web"}:
        return parts[:-3]
    return parts[:-2]


def analyze_url(url: str, config: Optional[dict] = None) -> AnalysisResult:
    """
    Analyzes a URL for phishing risk using heuristic rules and calculates a risk score.

    Args:
        url (str): The URL to analyze.
        config (dict, optional): Custom configuration to override default rules and weights.

    Returns:
        AnalysisResult: A dictionary containing the risk score, risk level, reasons,
                        URL/domain metadata, confidence score, recommendation,
                        and triggered rules.
    """
    cfg = DEFAULT_CONFIG if config is None else {**DEFAULT_CONFIG, **config}
    weights = cfg["weights"]
    reasons: list[str] = []
    triggered_rules: list[str] = []
    score = 0

    # Parse domain and TLD
    domain, tld = parse_url_components(url)
    url_length = len(url)
    
    # Check domain reputation before heuristic analysis
    reputation = check_domain_reputation(domain)
    
    # Check IP address format
    is_ip = is_valid_ip(domain) if domain else False

    # Prepend schema if missing to check protocol and port
    parsed_url = url
    if not re.match(r'^https?://', url, re.IGNORECASE):
        parsed_url = 'http:' + url if url.startswith('//') else 'http://' + url
        
    try:
        parsed_components = urlparse(parsed_url)
        port = parsed_components.port
    except Exception:
        port = None

    # Rule 1: Unknown TLD
    if tld and tld in cfg["suspicious_tlds"]:
        score += weights["suspicious_tld"]
        triggered_rules.append("Rule 1: Unknown TLD")
        reasons.append(f"The URL uses a suspicious or uncommon top-level domain '.{tld}', which is frequently associated with malicious websites.")

    # Rule 2: IP address instead of domain
    if is_ip:
        score += weights["ip_domain"]
        triggered_rules.append("Rule 2: IP Address instead of Domain")
        reasons.append(f"The domain name is a raw IP address ('{domain}'), which bypasses standard DNS reputation checks and is typical of malicious hosts.")

    # Rule 3: Very long URL
    if url_length > cfg["long_url_threshold"]:
        score += weights["long_url"]
        triggered_rules.append("Rule 3: Very Long URL")
        reasons.append(f"The URL length ({url_length} characters) exceeds the safe threshold of {cfg['long_url_threshold']} characters, a technique often used to hide the malicious part of the URL.")

    # Rule 4: Contains suspicious words
    matched_words = sorted(list({word for word in cfg["suspicious_words"] if word in url.lower()}))
    if matched_words:
        word_risk = len(matched_words) * weights["suspicious_word_base"]
        word_risk = min(word_risk, weights["suspicious_word_max"])
        score += word_risk
        triggered_rules.append("Rule 4: Suspicious Words")
        words_formatted = ", ".join(f"'{w}'" for w in matched_words)
        reasons.append(f"The URL contains the keyword(s) {words_formatted}, which are commonly used in social engineering and credential harvesting attacks.")

    # Rule 5: Contains many numbers (digits)
    # Avoid duplicate penalty if the domain is a raw IP address
    if not is_ip:
        digit_count = sum(1 for char in url if char.isdigit())
        digit_ratio = digit_count / url_length if url_length > 0 else 0
        if digit_count > cfg["many_digits_threshold"] or digit_ratio > cfg["digit_ratio_threshold"]:
            score += weights["many_digits"]
            triggered_rules.append("Rule 5: High Density of Numbers")
            reasons.append(f"The URL contains a high count of numeric characters ({digit_count}), which is typical of automatically generated domain names or tracking hashes.")

    # Rule 6: Contains many hyphens
    hyphen_count = url.count('-')
    if hyphen_count > cfg["many_hyphens_threshold"]:
        score += weights["many_hyphens"]
        triggered_rules.append("Rule 6: Multiple Hyphens")
        reasons.append(f"The URL contains multiple hyphens ({hyphen_count}), which is a common tactic to construct deceptive names resembling legitimate brands.")

    # Rule 7: Uses URL shorteners
    is_shortener = False
    if domain:
        for shortener in cfg["url_shorteners"]:
            if domain == shortener or domain.endswith("." + shortener):
                is_shortener = True
                break
    if is_shortener:
        score += weights["url_shortener"]
        triggered_rules.append("Rule 7: URL Shortener")
        reasons.append(f"The URL uses the shortening service '{domain}', obscuring the final destination address.")

    # Rule 8: Contains @ symbol
    if '@' in url:
        score += weights["contains_at"]
        triggered_rules.append("Rule 8: Contains @ Symbol")
        reasons.append("The URL contains an '@' symbol, which forces browsers to ignore the preceding authority and redirect the user to a potentially unsafe host.")

    # Rule 9: Uses punycode
    if domain and 'xn--' in domain.lower():
        score += weights["punycode"]
        triggered_rules.append("Rule 9: Punycode (IDN)")
        reasons.append(f"The URL uses punycode representation ('{domain}'), which is frequently exploited in homograph attacks to impersonate legitimate domains.")

    # New Feature 1: Fake Brand Detection (Character Substitutions)
    is_fake_brand, impersonated_brand = check_brand_impersonation(domain, cfg["popular_brands"])
    if is_fake_brand:
        score += weights["brand_impersonation"]
        triggered_rules.append("Rule 10: Brand Impersonation")
        reasons.append(f"The domain '{domain}' appears to impersonate the popular brand '{impersonated_brand}' using character substitution.")

    # New Feature 2: Suspicious Subdomains
    subdomain_parts = extract_subdomains(domain)
    matched_subdomains = [part for part in subdomain_parts if part.lower() in cfg["suspicious_subdomains"]]
    if matched_subdomains:
        score += weights["suspicious_subdomain"]
        triggered_rules.append("Rule 11: Suspicious Subdomain")
        subs_formatted = ", ".join(f"'{sub}'" for sub in matched_subdomains)
        reasons.append(f"The URL uses the suspicious subdomain(s) {subs_formatted}, which are commonly used to mimic secure pages on third-party sites.")

    # New Feature 3: HTTPS Validation (HTTP instead of HTTPS)
    if not url.lower().startswith("https://"):
        score += weights["no_https"]
        triggered_rules.append("Rule 12: Unencrypted Connection")
        reasons.append("Connection is not encrypted. Legitimate websites typically use HTTPS to protect user data.")

    # New Feature 4: Suspicious Port Detection
    if port and str(port) in cfg["suspicious_ports"]:
        score += weights["suspicious_port"]
        triggered_rules.append("Rule 13: Suspicious Port")
        reasons.append(f"The URL specifies an uncommon port '{port}', which is rarely used for secure public web traffic and suggests non-standard hosting.")

    # Apply Offline Trusted Domain Reputation adjustment
    if reputation["trusted"]:
        # Reduce score significantly (e.g. by 80%)
        score = int(score * 0.2)
        # Note: Do not automatically classify as phishing.
        # We continue to run remaining rules, but reduce the score here.

    # Ensure risk score is capped between 0 and 100
    final_score = max(0, min(100, score))
    risk_level = get_risk_level(final_score)
    recommendation = get_recommendation(risk_level)

    # New Feature 7: Confidence calculation logic based on triggered rules
    if not triggered_rules:
        confidence = 95
    else:
        # High confidence indicators
        if "Rule 9: Punycode (IDN)" in triggered_rules or "Rule 2: IP Address instead of Domain" in triggered_rules:
            confidence = 95
        elif "Rule 7: URL Shortener" in triggered_rules or "Rule 10: Brand Impersonation" in triggered_rules:
            confidence = 90
        elif "Rule 8: Contains @ Symbol" in triggered_rules:
            confidence = 85
        else:
            confidence = min(90, 50 + len(triggered_rules) * 10)

    return {
        "url": url,
        "risk": final_score,
        "risk_level": risk_level,
        "reasons": reasons,
        "parsed_domain": domain,
        "url_length": url_length,
        "tld": tld,
        "confidence": confidence,
        "recommendation": recommendation,
        "triggered_rules": triggered_rules,
        "trusted_domain": reputation
    }


# New Feature 6: Multi URL Analysis function
def analyze_urls(urls: list[str], config: Optional[dict] = None) -> dict[str, object]:
    """
    Analyzes multiple URLs and returns an aggregated security report.

    Args:
        urls (list[str]): A list of URLs to analyze.
        config (dict, optional): Custom configuration to override default rules and weights.

    Returns:
        dict: A summary report containing overall risk statistics, classified URL categories,
              the highest-risk report details, and list of individual URL analysis reports.
    """
    if not urls:
        return {
            "overall_risk": 0,
            "overall_level": "Safe",
            "safe_urls": [],
            "dangerous_urls": [],
            "highest_risk": None,
            "reports": []
        }

    reports: list[AnalysisResult] = []
    safe_urls: list[str] = []
    dangerous_urls: list[str] = []
    
    highest_risk_report: Optional[AnalysisResult] = None
    max_risk = 0

    for url in urls:
        report = analyze_url(url, config=config)
        reports.append(report)

        if report["risk"] > max_risk:
            max_risk = report["risk"]
            highest_risk_report = report

        # Classify as safe or dangerous based on risk level
        if report["risk_level"] == "Safe":
            safe_urls.append(url)
        else:
            dangerous_urls.append(url)

    # If all analyzed URLs have 0 risk, we default highest_risk to the first report
    if highest_risk_report is None and reports:
        highest_risk_report = reports[0]
        max_risk = highest_risk_report["risk"]

    overall_level = get_risk_level(max_risk)

    return {
        "overall_risk": max_risk,
        "overall_level": overall_level,
        "safe_urls": safe_urls,
        "dangerous_urls": dangerous_urls,
        "highest_risk": highest_risk_report,
        "reports": reports
    }
