import unittest
import sys
import os

# Add local path to ensure correct import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import phishing_detector

class TestPhishingDetector(unittest.TestCase):
    def test_extract_urls_schemes_and_subdomains(self):
        """Verifies URLs starting with http://, https://, or www. are extracted correctly."""
        text = "Check out https://example.com and http://test.org or www.subdomain.domain.net/path?query=val."
        extracted = phishing_detector.extract_urls(text)
        self.assertIn("https://example.com", extracted)
        self.assertIn("http://test.org", extracted)
        self.assertIn("www.subdomain.domain.net/path?query=val", extracted)

    def test_extract_urls_plain_domains(self):
        """Verifies plain domain names without schemes are extracted correctly."""
        text = "Visit google.com or yahoo.co.in/mail for search and mail."
        extracted = phishing_detector.extract_urls(text)
        self.assertIn("google.com", extracted)
        self.assertIn("yahoo.co.in/mail", extracted)

    def test_extract_urls_ip_addresses(self):
        """Verifies raw IP addresses are extracted correctly."""
        text = "Go to http://192.168.1.1:8080 or just 10.0.0.1/admin to access configuration."
        extracted = phishing_detector.extract_urls(text)
        self.assertIn("http://192.168.1.1:8080", extracted)
        self.assertIn("10.0.0.1/admin", extracted)

    def test_extract_urls_cleanup(self):
        """Verifies trailing punctuation and leading/trailing wrappers are removed."""
        text = "Please go to (http://example.com/path), and also see 'www.test.xyz'."
        extracted = phishing_detector.extract_urls(text)
        self.assertIn("http://example.com/path", extracted)
        self.assertIn("www.test.xyz", extracted)

    def test_rule_1_unknown_tld(self):
        """Verifies Rule 1: Unknown/suspicious TLD (.xyz, .top, etc.)."""
        # Note: http:// triggers Rule 12 (+15), TLD triggers Rule 1 (+25) -> score 40
        res = phishing_detector.analyze_url("http://example.xyz")
        self.assertEqual(res["tld"], "xyz")
        self.assertIn("Rule 1: Unknown TLD", res["triggered_rules"])
        self.assertIn("Rule 12: Unencrypted Connection", res["triggered_rules"])
        self.assertEqual(res["risk"], 40)
        self.assertEqual(res["risk_level"], "Low")

    def test_rule_2_ip_address(self):
        """Verifies Rule 2: IP address instead of domain."""
        # Note: http:// triggers Rule 12 (+15), IP triggers Rule 2 (+40), "login" keyword triggers Rule 4 (+15) -> score 70
        res = phishing_detector.analyze_url("http://192.168.1.50/login")
        self.assertEqual(res["tld"], "")
        self.assertIn("Rule 2: IP Address instead of Domain", res["triggered_rules"])
        self.assertEqual(res["risk"], 70)

    def test_rule_3_long_url(self):
        """Verifies Rule 3: Very long URL."""
        # https:// triggers no Rule 12, so only Rule 3 (+15) -> score 15
        long_url = "https://example.com/" + "a" * 80
        res = phishing_detector.analyze_url(long_url)
        self.assertIn("Rule 3: Very Long URL", res["triggered_rules"])
        self.assertEqual(res["risk"], 15)

    def test_rule_4_suspicious_words(self):
        """Verifies Rule 4: Contains suspicious keywords."""
        # https:// triggers no Rule 12, words trigger Rule 4 (+45 cap) -> score 45
        res = phishing_detector.analyze_url("https://example.com/secure-login-update-wallet")
        self.assertIn("Rule 4: Suspicious Words", res["triggered_rules"])
        self.assertEqual(res["risk"], 45)

    def test_rule_5_many_numbers(self):
        """Verifies Rule 5: URL contains many numbers."""
        # https:// triggers no Rule 12, numbers trigger Rule 5 (+15) -> score 15
        res = phishing_detector.analyze_url("https://domain123456789012.com")
        self.assertIn("Rule 5: High Density of Numbers", res["triggered_rules"])
        self.assertEqual(res["risk"], 15)

    def test_rule_6_many_hyphens(self):
        """Verifies Rule 6: URL contains multiple hyphens."""
        # https:// triggers no Rule 12, hyphens trigger Rule 6 (+15) -> score 15
        res = phishing_detector.analyze_url("https://my-secure-login-portal-page.com")
        self.assertIn("Rule 6: Multiple Hyphens", res["triggered_rules"])

    def test_rule_7_url_shorteners(self):
        """Verifies Rule 7: Uses URL shorteners."""
        # https:// triggers no Rule 12, shortener triggers Rule 7 (+70) -> score 70
        res = phishing_detector.analyze_url("https://bit.ly/xyz")
        self.assertIn("Rule 7: URL Shortener", res["triggered_rules"])
        self.assertEqual(res["risk"], 70)
        self.assertEqual(res["risk_level"], "High")

    def test_rule_8_contains_at(self):
        """Verifies Rule 8: URL contains '@' symbol."""
        # https:// triggers no Rule 12, @ triggers Rule 8 (+70) -> score 70
        res = phishing_detector.analyze_url("https://paypal.com@phishing-target.com")
        self.assertIn("Rule 8: Contains @ Symbol", res["triggered_rules"])
        self.assertEqual(res["risk"], 70)

    def test_rule_9_punycode(self):
        """Verifies Rule 9: Punycode (internationalized domain)."""
        # https:// triggers no Rule 12, punycode triggers Rule 9 (+90) -> score 90
        res = phishing_detector.analyze_url("https://xn--apple-cba.com")
        self.assertIn("Rule 9: Punycode (IDN)", res["triggered_rules"])
        self.assertEqual(res["risk"], 90)
        self.assertEqual(res["risk_level"], "Critical")

    def test_rule_10_brand_impersonation(self):
        """Verifies Rule 10: Brand Impersonation using substitutions."""
        # paypa1.com -> paypal (subs) -> +60. https:// -> no rule 12. Score: 60
        res = phishing_detector.analyze_url("https://paypa1.com")
        self.assertIn("Rule 10: Brand Impersonation", res["triggered_rules"])
        self.assertEqual(res["risk"], 60)
        self.assertIn("impersonate the popular brand 'paypal'", res["reasons"][0])

    def test_rule_11_suspicious_subdomain(self):
        """Verifies Rule 11: Suspicious Subdomain."""
        # login.example.com -> Rule 11 (+25) + Rule 4 for "login" keyword (+15) -> score 40
        res = phishing_detector.analyze_url("https://login.example.com")
        self.assertIn("Rule 11: Suspicious Subdomain", res["triggered_rules"])
        self.assertEqual(res["risk"], 40)

    def test_rule_12_unencrypted_connection(self):
        """Verifies Rule 12: Unencrypted Connection (HTTP)."""
        # http://example.com -> +15. Score: 15
        res = phishing_detector.analyze_url("http://example.com")
        self.assertIn("Rule 12: Unencrypted Connection", res["triggered_rules"])
        self.assertEqual(res["risk"], 15)

    def test_rule_13_suspicious_port(self):
        """Verifies Rule 13: Suspicious Port."""
        # https://example.com:8080 -> +20. Score: 20
        res = phishing_detector.analyze_url("https://example.com:8080")
        self.assertIn("Rule 13: Suspicious Port", res["triggered_rules"])
        self.assertEqual(res["risk"], 20)

    def test_safe_url(self):
        """Verifies a legitimate URL results in 0 risk and Safe level."""
        res = phishing_detector.analyze_url("https://www.google.com")
        self.assertEqual(res["risk"], 0)
        self.assertEqual(res["risk_level"], "Safe")
        self.assertEqual(len(res["reasons"]), 0)
        self.assertEqual(res["parsed_domain"], "www.google.com")
        self.assertEqual(res["tld"], "com")
        self.assertEqual(res["confidence"], 95)
        self.assertEqual(res["recommendation"], "Proceed normally.")

    def test_multi_url_analysis(self):
        """Verifies aggregated results from analyze_urls."""
        urls = [
            "https://www.google.com",
            "http://example.xyz",
            "https://paypa1.com"
        ]
        res = phishing_detector.analyze_urls(urls)
        # Highest risk should be paypa1.com (60 risk) vs http://example.xyz (40 risk)
        self.assertEqual(res["overall_risk"], 60)
        self.assertEqual(res["overall_level"], "Medium")
        self.assertIn("https://www.google.com", res["safe_urls"])
        self.assertIn("http://example.xyz", res["dangerous_urls"])
        self.assertIn("https://paypa1.com", res["dangerous_urls"])
        self.assertEqual(res["highest_risk"]["url"], "https://paypa1.com")
        self.assertEqual(len(res["reports"]), 3)

    def test_trusted_domain_score_reduction(self):
        """Verifies that trusted domains have their risk score reduced and contain the metadata."""
        # A URL like http://github.com/login/secure-update
        # Under normal heuristics:
        # Rule 12 (unencrypted): +15
        # Rule 4 (suspicious words: login, secure, update): +45 (capped)
        # Total: 60 (Medium)
        # With trusted domain reduction: 60 * 0.2 = 12 (Safe)
        res = phishing_detector.analyze_url("http://github.com/login/secure-update")
        self.assertEqual(res["risk"], 12)
        self.assertEqual(res["risk_level"], "Safe")
        self.assertTrue(res["trusted_domain"]["trusted"])
        self.assertEqual(res["trusted_domain"]["organization"], "GitHub")
        self.assertEqual(res["trusted_domain"]["base_domain"], "github.com")

        # Subdomain check
        res_sub = phishing_detector.analyze_url("https://docs.github.com/login/secure-update")
        # Rule 4: +45. With reduction: 45 * 0.2 = 9
        self.assertEqual(res_sub["risk"], 9)
        self.assertTrue(res_sub["trusted_domain"]["trusted"])
        self.assertEqual(res_sub["trusted_domain"]["organization"], "GitHub")

    def test_untrusted_domain_no_reduction(self):
        """Verifies that untrusted domains do not have their risk score reduced."""
        # http://mygithub.com/login/secure-update
        # Rule 12 (unencrypted): +15
        # Rule 4 (suspicious words): +45
        # Total: 60 (Medium)
        res = phishing_detector.analyze_url("http://mygithub.com/login/secure-update")
        self.assertEqual(res["risk"], 60)
        self.assertEqual(res["risk_level"], "Medium")
        self.assertFalse(res["trusted_domain"]["trusted"])

if __name__ == '__main__':
    unittest.main()
