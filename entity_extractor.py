# -*- coding: utf-8 -*-
"""
entity_extractor.py

This module contains functions to extract email addresses, web URLs,
and domains from text independently, ensuring they are not mixed up.
It also includes URL normalization and duplicate comparison functions.
"""

import re

# Regular expression pattern to match complete email addresses
EMAIL_PATTERN = r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}'

# Regular expression pattern to match potential URL candidates
URL_PATTERN = (
    r'(?:https?://[^\s<>"]+'  # http(s)://...
    r'|www\.[^\s<>"]+'        # www...
    r'|\b(?:\d{1,3}\.){3}\d{1,3}\b(?:/[^\s<>"]*)?'  # IP address
    r'|\b(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,63}\b(?:/[^\s<>"]*)?)'  # Plain domain
)


def extract_emails(text: str) -> list[str]:
    """
    Extracts all unique complete email addresses from the text.
    
    Args:
        text (str): The input text.
        
    Returns:
        list[str]: A list of unique email addresses.
    """
    if not text:
        return []
    
    matches = re.findall(EMAIL_PATTERN, text)
    seen = set()
    unique_emails = []
    
    for m in matches:
        # Strip trailing/leading punctuation
        clean = m.strip().strip('.,;:!?)"\'(')
        if clean and clean not in seen:
            seen.add(clean)
            unique_emails.append(clean)
            
    return unique_emails


def normalize_url(url: str) -> str:
    """
    Normalizes a URL before duplicate comparison and analysis.
    Treats https://github.com/OpenAI, github.com/OpenAI, www.github.com/OpenAI,
    and https://github.com/OpenAI/ as identical.
    
    Args:
        url (str): The URL/domain candidate.
        
    Returns:
        str: The normalized canonical URL (retaining scheme).
    """
    if not url:
        return ""
        
    val = url.strip()
    
    # Strip common enclosing characters and trailing slashes
    while val and val[-1] in '.,;:!?)"\'/':
        val = val[:-1]
    while val and val[0] in '("':
        val = val[1:]
        
    # Extract scheme or default to https://
    scheme = "https://"
    if val.lower().startswith("https://"):
        scheme = "https://"
        val = val[8:]
    elif val.lower().startswith("http://"):
        scheme = "http://"
        val = val[7:]
        
    # Strip leading www.
    if val.lower().startswith("www."):
        val = val[4:]
        
    # Lowercase the domain/host part, while keeping the path case-sensitive
    if "/" in val:
        parts = val.split("/", 1)
        val = parts[0].lower() + "/" + parts[1]
    else:
        val = val.lower()
        
    return scheme + val


def extract_urls(text: str) -> list[str]:
    """
    Extracts and normalizes unique web URLs from the text.
    Ensures that complete email addresses are never extracted as URLs.
    
    Args:
        text (str): The input text.
        
    Returns:
        list[str]: A list of unique normalized URLs.
    """
    if not text:
        return []
        
    # 1. Extract email addresses first
    emails = extract_emails(text)
    
    # 2. Mask email addresses in a temporary text copy to prevent matching parts of them as URLs
    masked_text = text
    for email in emails:
        masked_text = masked_text.replace(email, " [EMAIL_PLACEHOLDER] ")
        
    # 3. Extract URL candidates from the masked text
    candidates = re.findall(URL_PATTERN, masked_text)
    
    seen = set()
    unique_urls = []
    
    for cand in candidates:
        clean_cand = cand.strip()
        while clean_cand and clean_cand[-1] in '.,;:!?)"\'':
            clean_cand = clean_cand[:-1]
        while clean_cand and clean_cand[0] in '("':
            clean_cand = clean_cand[1:]
            
        if not clean_cand or "[EMAIL_PLACEHOLDER]" in clean_cand or '@' in clean_cand:
            continue
            
        # Normalize the candidate
        normalized = normalize_url(clean_cand)
        if normalized and normalized not in seen:
            seen.add(normalized)
            unique_urls.append(normalized)
            
    return unique_urls


def extract_domains(text_or_urls) -> list[str]:
    """
    Extracts root domains (including subdomains, excluding www.) from the text or a list of URLs.
    Used for reputation lookup.
    
    Args:
        text_or_urls: A string of text or a list of URL/domain strings.
        
    Returns:
        list[str]: A list of unique domains.
    """
    if not text_or_urls:
        return []
        
    if isinstance(text_or_urls, str):
        urls = extract_urls(text_or_urls)
    else:
        urls = text_or_urls
        
    seen = set()
    domains = []
    
    for url in urls:
        val = url.strip()
        if val.lower().startswith("https://"):
            val = val[8:]
        elif val.lower().startswith("http://"):
            val = val[7:]
            
        # Extract host (ignore path, port and www.)
        if "/" in val:
            val = val.split("/", 1)[0]
        if ":" in val:
            val = val.split(":", 1)[0]
        if val.lower().startswith("www."):
            val = val[4:]
            
        domain = val.lower()
        if domain and domain not in seen:
            seen.add(domain)
            domains.append(domain)
            
    return domains
