# -*- coding: utf-8 -*-
import unittest
import sys
import os

# Add local path to ensure correct import
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from domain_reputation import check_domain_reputation


class TestDomainReputation(unittest.TestCase):
    def test_exact_matches(self):
        res = check_domain_reputation("github.com")
        self.assertTrue(res["trusted"])
        self.assertEqual(res["organization"], "GitHub")
        self.assertEqual(res["base_domain"], "github.com")
        self.assertEqual(res["confidence"], 100)

        res2 = check_domain_reputation("google.com")
        self.assertTrue(res2["trusted"])
        self.assertEqual(res2["organization"], "Google")

    def test_subdomains(self):
        res = check_domain_reputation("www.github.com")
        self.assertTrue(res["trusted"])
        self.assertEqual(res["organization"], "GitHub")
        self.assertEqual(res["base_domain"], "github.com")

        res2 = check_domain_reputation("docs.github.com")
        self.assertTrue(res2["trusted"])
        self.assertEqual(res2["organization"], "GitHub")

        res3 = check_domain_reputation("api.github.com")
        self.assertTrue(res3["trusted"])
        self.assertEqual(res3["organization"], "GitHub")

    def test_subdomain_of_subdomain(self):
        res = check_domain_reputation("foo.docs.google.com")
        self.assertTrue(res["trusted"])
        self.assertEqual(res["organization"], "Google")
        self.assertEqual(res["base_domain"], "docs.google.com")

    def test_untrusted_domains(self):
        res = check_domain_reputation("mygithub.com")
        self.assertFalse(res["trusted"])
        self.assertIsNone(res["organization"])

        res2 = check_domain_reputation("phishing-google.com")
        self.assertFalse(res2["trusted"])

        res3 = check_domain_reputation("")
        self.assertFalse(res3["trusted"])


if __name__ == "__main__":
    unittest.main()
