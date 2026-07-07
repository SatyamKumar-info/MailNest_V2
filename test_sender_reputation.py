# -*- coding: utf-8 -*-
import unittest
import sys
import os

# Add local path to ensure correct import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from sender_reputation import is_trusted_sender
from app import calculate_threat_scores
from entity_extractor import extract_urls
import explain


class TestSenderReputationAndLinks(unittest.TestCase):
    def test_gmail_sender_no_urls(self):
        # Gmail sender without URLs
        self.assertTrue(is_trusted_sender("gmail.com"))
        scores = calculate_threat_scores("sender@gmail.com", "Hello", "No links here.")
        self.assertEqual(scores["domain"], 0)
        self.assertEqual(scores["links"], 0)

    def test_outlook_sender_no_urls(self):
        # Outlook sender without URLs
        self.assertTrue(is_trusted_sender("outlook.com"))
        scores = calculate_threat_scores("sender@outlook.com", "Hello", "No links here.")
        self.assertEqual(scores["domain"], 0)
        self.assertEqual(scores["links"], 0)

    def test_yahoo_sender_no_urls(self):
        # Yahoo sender without URLs
        self.assertTrue(is_trusted_sender("yahoo.com"))
        scores = calculate_threat_scores("sender@yahoo.com", "Hello", "No links here.")
        self.assertEqual(scores["domain"], 0)
        self.assertEqual(scores["links"], 0)

    def test_company_sender_no_urls(self):
        # Company sender without URLs
        self.assertFalse(is_trusted_sender("company.com"))
        scores = calculate_threat_scores("sender@company.com", "Hello", "No links here.")
        self.assertEqual(scores["domain"], 50)
        self.assertEqual(scores["links"], 0)

    def test_body_only_email_addresses(self):
        # Body containing only email addresses
        text = "From: abc@yahoo.com\nTo: def@gmail.com\nContact us: support@company.com"
        urls = extract_urls(text)
        self.assertEqual(urls, [])
        
        scores = calculate_threat_scores("sender@gmail.com", "Hello", text)
        self.assertEqual(scores["links"], 0)
        
        analysis = explain.analyze_spam_indicators(text)
        self.assertEqual(analysis["detected_links"], [])

    def test_body_one_https_url(self):
        # Body containing one HTTPS URL
        text = "Check this link: https://example.com"
        urls = extract_urls(text)
        self.assertEqual(len(urls), 1)
        self.assertEqual(urls[0], "https://example.com")
        
        scores = calculate_threat_scores("sender@gmail.com", "Hello", text)
        self.assertGreater(scores["links"], 0)

    def test_body_two_urls(self):
        # Body containing two URLs
        text = "Visit https://example.com and www.google.com"
        urls = extract_urls(text)
        self.assertEqual(len(urls), 2)
        
        analysis = explain.analyze_spam_indicators(text)
        self.assertEqual(len(analysis["detected_links"]), 2)

    def test_mixed_email_addresses_and_urls(self):
        # Mixed email addresses and URLs
        text = "Hello user@gmail.com, visit http://example.com or support@company.com"
        urls = extract_urls(text)
        self.assertEqual(urls, ["http://example.com"])
        
        analysis = explain.analyze_spam_indicators(text)
        self.assertEqual(analysis["detected_links"], ["http://example.com"])

    def test_empty_body(self):
        # Empty body
        scores = calculate_threat_scores("sender@gmail.com", "", "")
        self.assertEqual(scores["links"], 0)
        
        urls = extract_urls("")
        self.assertEqual(urls, [])

    def test_url_inside_signature(self):
        # URL inside signature
        text = "Regards,\nJohn Doe\n---\nWeb: www.johndoe.com\nEmail: john@doe.com"
        urls = extract_urls(text)
        self.assertEqual(urls, ["https://johndoe.com"])
        
        analysis = explain.analyze_spam_indicators(text)
        self.assertEqual(analysis["detected_links"], ["www.johndoe.com"])


if __name__ == "__main__":
    unittest.main()
