"""Runs every Streamlit page headlessly with streamlit.testing (AppTest).
Skipped automatically when Streamlit is not installed."""
import os
import tempfile
import unittest
from pathlib import Path

try:
    from streamlit.testing.v1 import AppTest
    HAVE_ST = True
except Exception:  # pragma: no cover
    HAVE_ST = False

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted((ROOT / "pages").glob("*.py"), key=lambda p: int(p.name.split("_")[0]))


@unittest.skipUnless(HAVE_ST, "streamlit is not installed in this environment")
class PageSmokeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        os.environ["EOTD_ROOT"] = cls._tmp.name

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("EOTD_ROOT", None)
        cls._tmp.cleanup()

    def test_every_page_runs_without_exception(self):
        for page in PAGES:
            with self.subTest(page=page.name):
                at = AppTest.from_file(str(page), default_timeout=30).run()
                self.assertFalse(at.exception, f"{page.name}: {[e.value for e in at.exception]}")

    def test_missing_model_message_is_shown_on_model_page(self):
        at = AppTest.from_file(str(ROOT / "pages" / "8_Model_Management.py"), default_timeout=30).run()
        text = " ".join(e.value for e in at.error)
        self.assertIn("Custom three-class model not found", text)


if __name__ == "__main__":
    unittest.main()
