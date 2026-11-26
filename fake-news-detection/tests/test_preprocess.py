import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from preprocess import clean_text


def test_reuters_prefix_removed():
    assert clean_text("WASHINGTON (Reuters) - The Senate voted today.") == "The Senate voted today."


def test_urls_and_whitespace_cleaned():
    assert clean_text("Read   more at http://example.com   now") == "Read more at now"


def test_plain_text_unchanged():
    assert clean_text("Nothing to clean here.") == "Nothing to clean here."
