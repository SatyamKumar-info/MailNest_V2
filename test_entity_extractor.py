# -*- coding: utf-8 -*-
import unittest
import sys
import os

# Add local path to ensure correct import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from entity_extractor import extract_emails, extract_urls, extract_domains, normalize_url


class TestEntityExtractor(unittest.TestCase):
    def test_email_only(self):
        text = "Contact john@gmail.com or alice@company.org."
        emails = extract_emails(text)
        urls = extract_urls(text)
        
        self.assertEqual(emails, ["john@gmail.com", "alice@company.org"])
        self.assertEqual(urls, [])

    def test_url_only(self):
        text = "Check out https://github.com/openai and http://example.com/path"
        emails = extract_emails(text)
        urls = extract_urls(text)
        
        self.assertEqual(emails, [])
        self.assertEqual(urls, [
            "https://github.com/openai",
            "http://example.com/path"
        ])

    def test_email_and_url(self):
        text = "From: satyamkumar@gmail.com\nBody: https://github.com/SatyamKumar-info"
        emails = extract_emails(text)
        urls = extract_urls(text)
        
        self.assertEqual(emails, ["satyamkumar@gmail.com"])
        self.assertEqual(urls, ["https://github.com/SatyamKumar-info"])

    def test_multiple_urls(self):
        text = "Links: www.google.com and https://microsoft.com/en-us"
        urls = extract_urls(text)
        self.assertEqual(urls, [
            "https://google.com",
            "https://microsoft.com/en-us"
        ])

    def test_duplicate_urls(self):
        # Normalization and deduplication checks
        text = (
            "Please visit https://github.com/OpenAI or github.com/OpenAI\n"
            "Also check www.github.com/OpenAI and https://github.com/OpenAI/\n"
            "Everything points to the same repository."
        )
        urls = extract_urls(text)
        self.assertEqual(len(urls), 1)
        self.assertEqual(urls[0], "https://github.com/OpenAI")

    def test_email_addresses_inside_text(self):
        text = "The user satyamkumar@gmail.com is sender, and has mail server at gmail.com."
        # Because gmail.com is part of satyamkumar@gmail.com, it should NOT be extracted as a standalone URL.
        # But if 'gmail.com' appears separately in the text, it will be extracted.
        # Let's verify that.
        emails = extract_emails(text)
        urls = extract_urls(text)
        
        self.assertEqual(emails, ["satyamkumar@gmail.com"])
        # 'gmail.com' was present separately: "...mail server at gmail.com."
        self.assertEqual(urls, ["https://gmail.com"])

        # What if it doesn't appear separately?
        text_no_extra = "My email is satyamkumar@gmail.com."
        self.assertEqual(extract_urls(text_no_extra), [])

    def test_domains_without_protocol(self):
        text = "Check stackoverflow.com and docs.google.com/document"
        urls = extract_urls(text)
        domains = extract_domains(urls)
        
        self.assertEqual(urls, [
            "https://stackoverflow.com",
            "https://docs.google.com/document"
        ])
        self.assertEqual(domains, [
            "stackoverflow.com",
            "docs.google.com"
        ])

    def test_mixed_content(self):
        text = (
            "Hi Satyam (satyamkumar@gmail.com),\n"
            "Please go to http://paypa1.com/login and www.google.com.\n"
            "Do not reply to support@paypa1.com."
        )
        emails = extract_emails(text)
        urls = extract_urls(text)
        domains = extract_domains(urls)
        
        self.assertEqual(set(emails), {"satyamkumar@gmail.com", "support@paypa1.com"})
        self.assertEqual(set(urls), {"http://paypa1.com/login", "https://google.com"})
        self.assertEqual(set(domains), {"paypa1.com", "google.com"})

    def test_normalization_specifics(self):
        self.assertEqual(normalize_url("https://github.com/OpenAI"), "https://github.com/OpenAI")
        self.assertEqual(normalize_url("github.com/OpenAI"), "https://github.com/OpenAI")
        self.assertEqual(normalize_url("www.github.com/OpenAI"), "https://github.com/OpenAI")
        self.assertEqual(normalize_url("https://github.com/OpenAI/"), "https://github.com/OpenAI")
        self.assertEqual(normalize_url("http://example.com/"), "http://example.com")


if __name__ == "__main__":
    unittest.main()
