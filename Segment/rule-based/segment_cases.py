# Segment/segment_cases.py
from __future__ import annotations
from typing import List, Dict, Pattern, Iterable, Optional
import re
import logging

logger = logging.getLogger("segment_cases")
if not logger.handlers:
    # basic config if not set by the app
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")

# ---------------------------------------------------------
# 1) EXTENDED RULE-BASED PATIENT/HANDOVER SEGMENTATION
# ---------------------------------------------------------
DEFAULT_PATIENT_LABELS = [
    # ordinal patterns
    r"first patient",
    r"second patient",
    r"third patient",
    r"fourth patient",
    r"fifth patient",
    r"sixth patient",
    r"seventh patient",

    # shorthand variations
    r"\b1st patient\b",
    r"\b2nd patient\b",
    r"\b3rd patient\b",

    # handover cue-based segmenter
    r"next patient",
    r"another patient",
    r"moving on to the next patient",
    r"case number \d+",
    r"patient number \d+",

    # importance-based cues
    r"important case",
    r"critical case",
]

# compile pattern once
def _compile_marker_pattern(markers: Iterable[str]) -> Pattern:
    joined = "|".join(markers)
    # use word boundary and ignore-case
    return re.compile(r"(?i)\b(" + joined + r")\b")

# ---------------------------------------------------------
# 2) Rule-based extraction
# ---------------------------------------------------------
def _rule_based_patient_segments(transcript: str, markers: Optional[Iterable[str]] = None,
                                 min_words: int = 5) -> List[Dict]:
    """
    Extract segments based on explicit handover-like markers.

    Returns list of {"case_index": int, "text": str, "span": [start, end]}.
    If fewer than two markers are found, returns [] (so caller may fallback).
    """
    if not transcript or not transcript.strip():
        return []

    markers = markers if markers is not None else DEFAULT_PATIENT_LABELS
    pattern = _compile_marker_pattern(markers)

    text = transcript.strip()
    lower_text = text.lower()

    # finditer on lower_text but use span lengths — indices align because lengths are same
    matches = list(pattern.finditer(lower_text))
    if len(matches) < 2:
        # not enough explicit markers to split reliably
        return []

    segments: List[Dict] = []
    # iterate matches and cut from match.start() to next match.start()
    for i, match in enumerate(matches):
        start_idx = match.start()
        end_idx = matches[i + 1].start() if i + 1 < len(matches) else len(text)

        # extract from original text (indices align)
        seg_text = text[start_idx:end_idx].strip()

        # filter out tiny segments
        if len(seg_text.split()) < min_words:
            logger.debug("Skipping tiny segment (words=%d): %.30s", len(seg_text.split()), seg_text)
            continue

        segments.append({
            "case_index": len(segments) + 1,
            "text": seg_text,
            "span": [start_idx, end_idx]
        })

    # ensure non-empty
    segments = [s for s in segments if s["text"].strip()]
    return segments

# ---------------------------------------------------------
# 3) Sentence / length-based fallback splitter
# ---------------------------------------------------------
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[\.\?\!])\s+")

def _split_by_sentence_or_length(transcript: str, min_segment_words: int = 35, max_segment_words: int = 200) -> List[Dict]:
    """
    If no handover markers, split transcript into reasonable chunks using sentence boundaries,
    while ensuring each segment has at least `min_segment_words` words (merge small sentences).
    """
    text = transcript.strip()
    if not text:
        return []

    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(text) if s.strip()]
    segments: List[Dict] = []
    buffer = []
    buffer_count = 0
    idx = 0
    char_cursor = 0

    for s in sentences:
        wcount = len(s.split())
        buffer.append(s)
        buffer_count += wcount
        char_cursor += len(s) + 1  # approximate cursor for span

        if buffer_count >= min_segment_words or buffer_count >= max_segment_words:
            seg_text = " ".join(buffer).strip()
            start = text.find(seg_text)
            end = start + len(seg_text) if start >= 0 else None
            segments.append({
                "case_index": len(segments) + 1,
                "text": seg_text,
                "span": [start, end] if end is not None else [None, None]
            })
            buffer = []
            buffer_count = 0

    # flush remainder
    if buffer:
        seg_text = " ".join(buffer).strip()
        start = text.find(seg_text)
        end = start + len(seg_text) if start >= 0 else None
        segments.append({
            "case_index": len(segments) + 1,
            "text": seg_text,
            "span": [start, end] if end is not None else [None, None]
        })

    return segments

# ---------------------------------------------------------
# 4) MAIN ENTRY FOR PIPELINE
# ---------------------------------------------------------
def segment_transcript(
    transcript: str,
    merge_min_words: int = 6,
    smooth_window: int = 3,
    sim_threshold: float = 0.28,
    min_segment_words: int = 35,
    markers: Optional[Iterable[str]] = None,
):
    """
    Main segmentation entry point.
    Priority:
        1) Rule-based patient segmentation (explicit markers)
        2) Fallback -> sentence/length-based splitting
        3) Final fallback -> single segment (full transcript)
    Returns a list of {"case_index", "text", "span"} dictionaries.
    """
    # 1) Attempt rule-based segmentation
    rb_segments = _rule_based_patient_segments(transcript, markers=markers, min_words=merge_min_words)
    if rb_segments:
        logger.info("[segment_cases] Rule-based segmentation: %d segments found.", len(rb_segments))
        return rb_segments

    # 2) Fallback: sentence/length-based splitting
    sent_segments = _split_by_sentence_or_length(transcript, min_segment_words=min_segment_words)
    if sent_segments and len(sent_segments) > 1:
        logger.info("[segment_cases] Sentence-length fallback segmentation: %d segments.", len(sent_segments))
        return sent_segments

    # 3) Final fallback: return whole transcript as one segment
    logger.info("[segment_cases] No segmentation triggered. Returning single full transcript segment.")
    return [
        {
            "case_index": 1,
            "text": transcript.strip(),
            "span": [0, len(transcript)]
        }
    ]

# ---------------------------------------------------------
# 5) Quick unit-testable example (only runs when executed)
# ---------------------------------------------------------
if __name__ == "__main__":
    demo = """
    First patient: a 67-year-old male with chest pain. He had hypertension and diabetes.
    Next patient: a 45-year-old female with fever and cough. Important case: suspected pneumonia.
    Another patient: routine follow-up, mild headache.
    """
    out = segment_transcript(demo)
    for seg in out:
        print(f"CASE {seg['case_index']} ({seg['span']}): {seg['text'][:80]}...")
