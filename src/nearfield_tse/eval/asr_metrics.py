"""Dependency-free corpus MER, pure-language CER/WER and inactive leakage."""

from collections.abc import Sequence
from dataclasses import dataclass
import re
from typing import Any
import unicodedata

TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fff]|[a-z0-9]+")


def normalize_and_tokenize(text: str) -> list[str]:
    """NFKC/lowercase; CJK characters and ASCII words, punctuation separates words."""
    if not isinstance(text, str):
        raise ValueError("transcript must be a string")
    return TOKEN_PATTERN.findall(unicodedata.normalize("NFKC", text).lower())


@dataclass(frozen=True)
class EditStats:
    substitutions: int = 0
    deletions: int = 0
    insertions: int = 0
    ref_tokens: int = 0
    hyp_tokens: int = 0

    @property
    def errors(self) -> int:
        return self.substitutions + self.deletions + self.insertions

    @property
    def error_rate(self) -> float:
        return self.errors / self.ref_tokens if self.ref_tokens else 0.0


def compute_edit_stats(ref: str, hyp: str) -> EditStats:
    """Exact Levenshtein counts in O(ref*hyp) time and O(hyp) memory.

    Equal-cost alignments prefer substitution, then deletion, then insertion.
    """
    reference, hypothesis = normalize_and_tokenize(ref), normalize_and_tokenize(hyp)
    previous = [(0, 0, j) for j in range(len(hypothesis) + 1)]
    for i, token in enumerate(reference, 1):
        current = [(0, i, 0)]
        for j, candidate in enumerate(hypothesis, 1):
            if token == candidate:
                current.append(previous[j - 1])
            else:
                s, d, ins = previous[j - 1]
                sd, dd, idel = previous[j]
                si, di, ii = current[j - 1]
                current.append(min([(s + 1, d, ins), (sd, dd + 1, idel), (si, di, ii + 1)], key=sum))
        previous = current
    return EditStats(*previous[-1], len(reference), len(hypothesis))


def aggregate_asr_metrics(records: Sequence[dict[str, Any]]) -> dict[str, float | None]:
    """Corpus error counts; unavailable reference/language subsets return None.

    Active missing/empty references are unscored. Inactive hypotheses always
    count toward leakage, regardless of reference. Inactive durations must be
    finite and positive; absent inactive data yields None for leakage metrics.
    """
    errors = {key: 0 for key in ("mer", "zh_cer", "en_wer")}
    counts = errors.copy()
    inactive, leaked_utterances, leaked_tokens, seconds = 0, 0, 0, 0.0
    for record in records:
        hyp = record["hyp"]
        hyp_tokens = normalize_and_tokenize(hyp)
        if not record["is_target_active"]:
            duration = float(record["duration_s"])
            if not 0 < duration < float("inf"):
                raise ValueError("inactive duration_s must be finite and positive")
            inactive += 1
            seconds += duration
            leaked_tokens += len(hyp_tokens)
            leaked_utterances += bool(hyp_tokens)
            continue
        ref = record["ref"]
        if ref is None:
            continue
        ref_tokens = normalize_and_tokenize(ref)
        if not ref_tokens:
            continue
        stats = compute_edit_stats(ref, hyp)
        keys = ["mer"]
        if all(len(t) == 1 and "\u4e00" <= t <= "\u9fff" for t in ref_tokens):
            keys.append("zh_cer")
        elif all(re.fullmatch(r"[a-z0-9]+", t) for t in ref_tokens):
            keys.append("en_wer")
        for key in keys:
            errors[key] += stats.errors
            counts[key] += stats.ref_tokens
    result = {key: errors[key] / counts[key] if counts[key] else None for key in counts}
    result["leaked_tokens_per_min"] = leaked_tokens * 60 / seconds if inactive else None
    result["leaked_utterance_rate"] = leaked_utterances / inactive if inactive else None
    return result
