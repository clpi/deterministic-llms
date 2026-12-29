import unittest
from verify_verified_portfolio import audit
class VerifiedPortfolioResults(unittest.TestCase):
    def test_published(self):self.assertGreaterEqual(audit(),18)
if __name__=="__main__":unittest.main()
