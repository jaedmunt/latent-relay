"""Exact-match scorer.

Numeric gold: the first number in the prediction must equal it.
Word gold: it must be one of the first 8 words of the prediction.
Both are case- and punctuation-insensitive.
"""
import re


def _toks(s: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", s.lower())


def exact_match(pred: str, gold: str) -> bool:
    p, g = _toks(pred), gold.lower()
    if g.isdigit():
        nums = [t for t in p if t.isdigit()]
        return bool(nums) and nums[0] == g
    return g in p[:8]


if __name__ == "__main__":
    assert exact_match("The key is 4172.", "4172")
    assert not exact_match("It is 1111, not 4172", "4172")
    assert not exact_match("I don't know", "4172")
    assert exact_match("Blue.", "blue") and exact_match("The sky is blue", "blue")
    assert not exact_match("", "blue")
    print("score.py ok")
