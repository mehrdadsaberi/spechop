"""Deterministic verifiers: does the speculator's guess match what the tool returned?

Two verifiers are provided. Both are cheap string checks (no model call) with the same signature,
`verifier(spec_answer, target_answer, subquery) -> bool`:

  "overlap" (default) Token-overlap matching; this matches the verifier used in the paper's
                      experiments. Accepts substring containment, or a guess that covers >= 72% of
                      the content words of the tool's answer (ignoring words copied from the
                      sub-question), or Jaccard overlap >= 0.55; numbers must agree. It accepts more
                      guesses (more speedup), but a guess can be accepted while saying a bit more or
                      less than the tool ("Jilin, China" vs "China"), and later sub-questions are
                      then built on the guess's wording.

  "exact"             The guess must have the same words as the tool's answer, ignoring case,
                      punctuation, accents, the articles a/an/the, and word order
                      ("January 1, 1885" == "1 January 1885", "Ning Hao." == "ning hao").
                      Extra or missing details ("Jilin, China" vs "China"), negations and different
                      numbers are rejected. A chain built on an accepted guess is (up to formatting)
                      the chain the agent would have built from the tool's answer.

In both, a guess that is a refusal ("I don't know") or "No relevant information found" is never
accepted. Committed hops
and the final answer always use the tool's own answer, whichever verifier is used.
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter

NO_INFO = "no relevant information found"


# ── shared helpers ──────────────────────────────────────────────────────────

_ARTICLES = frozenset({"a", "an", "the"})
_REFUSAL = re.compile(
    r"\b(i don ?t know|i do not know|not sure|unknown|cannot (?:answer|determine|find)|no (?:information|idea)"
    r"|not (?:available|enough information))\b")


def _strip_marks(s: str) -> str:
    """Remove accents: "Café" -> "Cafe"."""
    return "".join(c for c in unicodedata.normalize("NFKD", s) if unicodedata.category(c) != "Mn")


def _words(text: str) -> list[str]:
    """Lowercase, accent-free words without the articles a/an/the."""
    return [w for w in re.findall(r"\w+", _strip_marks((text or "").lower())) if w not in _ARTICLES]


def is_no_info(text: str) -> bool:
    """True if the text says the tool found nothing ("No relevant information found")."""
    return NO_INFO in " ".join(_words(text))


def is_usable_guess(text: str) -> bool:
    """False for empty guesses and refusals: they are never accepted, so the chain never builds on them."""
    words = _words(text)
    return bool(words) and not is_no_info(text) and not _REFUSAL.search(" ".join(words))


# ── exact verifier ──────────────────────────────────────────────────────────

def verify_exact(spec_answer: str, target_answer: str, subquery: str = "") -> bool:
    """Accept only if the guess and the tool's answer have the same multiset of words."""
    if not is_usable_guess(spec_answer) or is_no_info(target_answer):
        return False
    target = _words(target_answer)
    return bool(target) and Counter(_words(spec_answer)) == Counter(target)


# ── overlap verifier (matches the verifier used in the paper's experiments) ──

_REF_TOKEN_COVER = 0.72  # min share of the tool answer's content words found in the guess
_JACCARD_MIN = 0.55      # alternative: min word-set overlap (for answers with >= 2 content words)
_SHORT_MAX_CHARS = 5     # very short answers ("1885", "UK") must be covered completely

_STOPWORDS = frozenset("""
the a an of is was are were in on at to for and or by as from with his her their its this that these those
be been being have has had do does did not no yes but if than then into out also it he she they we you who
whom which what when where how why there here such any all both each some more most other very just only
about over after before between through during without within against among""".split())
_CONJUNCTIONS = frozenset({"and", "or", "but"})
_OVERLAP_REFUSALS = [re.compile(p, re.IGNORECASE) for p in [
    r"\b(i\s+am\s+not|i\s+m\s+not|i'?m\s+not)\s+(aware|sure|certain|familiar|able)\b",
    r"\b(i\s+do\s+not|i\s+don'?t|i\s+don\s+t)\s+(have|know|possess|recall)\b",
    r"\bdo\s+not\s+have\s+(any\s+)?(information|knowledge|details|data|context)\b",
    r"\b(don'?t|don\s+t)\s+have\s+(any\s+)?(information|knowledge|details|data|access)\b",
    r"\b(no|not\s+enough|insufficient|limited)\s+(information|knowledge|details|data|context)\b",
    r"\b(information|knowledge|details)\s+(is|are)\s+(not|un)available\b",
    r"\bnot\s+(aware|familiar)\s+of\b",
    r"\bnot\s+aware\s+that\b",
    r"\bunable\s+to\s+(find|provide|answer|determine|locate|verify|access)\b",
    r"\bcannot\s+(find|provide|answer|determine|locate|verify|say|confirm)\b",
    r"\bcan\s+not\s+(find|provide|answer|determine|locate|verify)\b",
    r"\b(i\s+cannot|i\s+can\s+not)\s+(find|provide|answer|determine|say)\b",
    r"\bno\s+(specific\s+)?(information|details|data)\s+(is\s+)?(available|provided|found)\b",
    r"\b(i\s+)?(have\s+)?no\s+(specific\s+)?(information|details|data)\b",
    r"\bnot\s+(included|available|found|provided|listed|mentioned)\b",
    r"\b(i\s+)?(would|could)\s+(need|not)\s+(to\s+)?(access|know|have)\b",
    r"\bas\s+an\s+ai\b",
    r"\b(i\s+)?(am\s+)?not\s+certain\b",
    r"\b(i\s+)?(am\s+)?unsure\b",
    r"\bunclear\b",
    r"\bunknown\b",
    r"\bn/?a\b",
    r"\bnot\s+specified\b",
    r"\bsearch\s+(returned\s+)?no\s+(results|matches)\b",
    r"\b(no|zero)\s+results\b",
    r"\bwithout\s+(more|additional)\s+(information|context|details)\b",
]]


def _normalize(text: str) -> str:
    """Lowercase, remove accents, replace punctuation with spaces, collapse whitespace."""
    t = re.sub(r"[^\w\s]", " ", _strip_marks((text or "").strip().lower()))
    return re.sub(r"\s+", " ", t).strip()


def _word_tokens(norm: str) -> list[str]:
    """Alphanumeric words of normalized text."""
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", norm)


def _content_tokens(norm: str) -> list[str]:
    """Words of >= 2 characters that are not stopwords (falling back to all words if none are left)."""
    toks = _word_tokens(norm)
    return ([t for t in toks if len(t) >= 2 and t not in _STOPWORDS]
            or [t for t in toks if len(t) >= 2] or toks)


def _is_refusal_overlap(norm: str) -> bool:
    """True for empty text, "No relevant information found" and refusal phrases."""
    return not norm or NO_INFO in norm or any(p.search(norm) for p in _OVERLAP_REFUSALS)


def verify_overlap(spec_answer: str, target_answer: str, subquery: str = "") -> bool:
    """Token-overlap verifier. It matches the verifier used in the paper (same rules and thresholds),
    plus one guard: nothing is accepted when the tool found no answer (the paper's version accepted
    e.g. the guess "No" against "No relevant information found" by containment)."""
    spec_n, ref_n = _normalize(spec_answer), _normalize(target_answer)
    if not ref_n or _is_refusal_overlap(spec_n) or _is_refusal_overlap(ref_n):
        return False

    # 1) One answer contains the other ("Paris" vs "Paris, France") -> accept, unless the guess
    #    turns a one-word answer into a list ("Paris" vs "Paris and Lyon").
    if ref_n in spec_n or spec_n in ref_n:
        if ref_n in spec_n and len(spec_n) > len(ref_n) and len(_content_tokens(ref_n)) == 1:
            remainder = spec_n.replace(ref_n, "", 1).strip()
            extra_words = _word_tokens(remainder)
            is_list = (any(t in _CONJUNCTIONS for t in extra_words) and len(_content_tokens(remainder)) >= 2
                       and not any(t in _STOPWORDS and t not in _CONJUNCTIONS for t in extra_words))
            if is_list:
                return False
        return True

    # 2) Numbers (years, counts) in the tool's answer must appear in the guess.
    ref_nums = set(re.findall(r"\d{2,}", ref_n))
    if ref_nums and not ref_nums & set(re.findall(r"\d{2,}", spec_n)):
        return False

    # 3) Token overlap, ignoring words copied from the sub-question.
    ref_tokens = _content_tokens(ref_n)
    if not ref_tokens:
        return False
    sq_tokens = set(_content_tokens(_normalize(subquery)))
    ref_non_q = [t for t in ref_tokens if t not in sq_tokens] or ref_tokens
    cover = sum(t in spec_n for t in ref_non_q) / len(ref_non_q)  # substring match, as in the paper
    ref_set = set(ref_non_q)
    spec_set = {t for t in _word_tokens(spec_n) if t not in sq_tokens} or set(_word_tokens(spec_n))
    jaccard = len(ref_set & spec_set) / (len(ref_set | spec_set) or 1)
    if len(ref_n) <= _SHORT_MAX_CHARS and cover < 1.0:
        return False
    return cover >= _REF_TOKEN_COVER or (len(ref_non_q) >= 2 and jaccard >= _JACCARD_MIN)


# ── registry ────────────────────────────────────────────────────────────────

VERIFIERS = {"exact": verify_exact, "overlap": verify_overlap}


def verify(spec_answer: str, target_answer: str, subquery: str = "", method: str = "overlap") -> bool:
    """Check a guess against the tool's answer with the named verifier ("exact" or "overlap")."""
    if method not in VERIFIERS:
        raise ValueError(f"unknown verifier {method!r}; choose from {sorted(VERIFIERS)}")
    return VERIFIERS[method](spec_answer, target_answer, subquery)
