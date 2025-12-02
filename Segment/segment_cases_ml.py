# Segment/segment_cases_ml.py
"""Segmenter: ML-first segmentation for ASR transcripts (production-ready).

Behavior:
 - Accepts str, list-of-sentences (optionally timestamped), or ASR dict with 'segments'.
 - Prefers explicit ordinal-based patient segmentation when phrases like 'first patient',
   'second patient', '3rd patient', '4th patient' are present (1 case per patient).
 - Otherwise:
    - Computes sentence embeddings (sentence-transformers); cached per model+device.
    - Computes pairwise cosine similarity between consecutive sentences, smooths, detects low-sim regions.
    - Uses adaptive threshold (kmeans-based) or robust fallback to decide candidate boundaries.
    - Applies soft ordinal bias (nudges boundary score when 'first patient', '2nd patient' tokens found) — bias only.
    - Enforces a minimum segment length and merges short fragments.
    - Applies rule-based fix for obvious continuation/vitals fragments.
 - Deterministic length-based fallback segmentation when ML libs not available.
 - CLI for quick usage: writes {"cases":[...]} to an output file and optionally structured JSON.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np

# Optional heavy imports
try:
    import torch  # type: ignore
    from sentence_transformers import SentenceTransformer  # type: ignore

    _HAS_ST = True
except Exception:
    SentenceTransformer = None  # type: ignore
    _HAS_ST = False

# Optional sklearn for adaptive threshold (kmeans). If missing, fallback to a robust stat.
try:
    from sklearn.cluster import KMeans  # type: ignore

    _HAS_SKLEARN = True
except Exception:
    KMeans = None  # type: ignore
    _HAS_SKLEARN = False

logger = logging.getLogger("segment_cases_ml")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")


# -----------------------
# Text utilities
# -----------------------
def split_into_sentences(text: str) -> List[str]:
    if not text:
        return []
    t = re.sub(r"\s+", " ", text.strip())
    t = re.sub(r"[。！？]+", ".", t)
    t = re.sub(r"\.{2,}", ".", t)
    t = re.sub(r"[,]{2,}", ",", t)
    parts: List[str] = []
    for chunk in t.split("\n"):
        chunk = chunk.strip()
        if not chunk:
            continue
        sents = re.split(r'(?<=[\.\?!])\s+|(?<=\))\s+|(?<=:)\s+', chunk)
        for s in sents:
            s = s.strip()
            if s:
                parts.append(s)
    cleaned = [
        re.sub(r"^\s*(um|uh|ah|hmm|mm)+\b[:,]?\s*", "", s, flags=re.I).strip()
        for s in parts
    ]
    cleaned = [re.sub(r"\s+", " ", s) for s in cleaned if s]
    return cleaned


def merge_short_sentences(sentences: List[str], min_words: int = 6) -> List[str]:
    if not sentences:
        return []
    merged: List[str] = []
    buffer = ""
    for s in sentences:
        if len(s.split()) < min_words:
            buffer = (buffer + " " + s).strip()
        else:
            if buffer:
                if merged and len(merged[-1].split()) < (2 * min_words):
                    merged[-1] = (merged[-1] + " " + buffer).strip()
                else:
                    merged.append(buffer.strip())
                buffer = ""
            merged.append(s)
    if buffer:
        if merged:
            merged[-1] = (merged[-1] + " " + buffer).strip()
        else:
            merged.append(buffer.strip())
    return merged


# -----------------------
# Embedding helpers (cached)
# -----------------------
_EMBEDDER_CACHE: Dict[Tuple[str, str], Any] = {}


def _detect_device(preferred: Optional[str] = None) -> str:
    if preferred:
        return preferred
    try:
        return "cuda" if (_HAS_ST and torch.cuda.is_available()) else "cpu"
    except Exception:
        return "cpu"


def get_embedder(model_name: str = "all-MiniLM-L6-v2", device: Optional[str] = None):
    if not _HAS_ST:
        raise RuntimeError("sentence-transformers is not available")
    device = _detect_device(device)
    key = (model_name, device)
    if key in _EMBEDDER_CACHE:
        return _EMBEDDER_CACHE[key]
    logger.info("Loading embedder %s on device=%s", model_name, device)
    embedder = SentenceTransformer(model_name, device=device)
    _EMBEDDER_CACHE[key] = embedder
    return embedder


def batch_encode(embedder, sentences: List[str], batch_size: int = 32) -> np.ndarray:
    if not sentences:
        try:
            dim = embedder.get_sentence_embedding_dimension()
            return np.zeros((0, dim), dtype=np.float32)
        except Exception:
            return np.zeros((0, 0), dtype=np.float32)
    embs = []
    for i in range(0, len(sentences), batch_size):
        batch = sentences[i : i + batch_size]
        try:
            emb = embedder.encode(batch, show_progress_bar=False, convert_to_numpy=True)
        except TypeError:
            emb = np.array(embedder.encode(batch, show_progress_bar=False))
        embs.append(emb)
    if not embs:
        return np.zeros((0, 0), dtype=np.float32)
    return np.vstack(embs)


# -----------------------
# Similarity / smoothing
# -----------------------
def cosine_similarities(embeddings: np.ndarray) -> np.ndarray:
    if embeddings.shape[0] < 2:
        return np.array([], dtype=float)
    norms = np.linalg.norm(embeddings, axis=1)
    sims: List[float] = []
    for i in range(1, embeddings.shape[0]):
        denom = norms[i - 1] * norms[i]
        sim = 0.0 if denom == 0 else float(np.dot(embeddings[i - 1], embeddings[i]) / denom)
        sims.append(sim)
    return np.array(sims, dtype=float)


def smooth(array: np.ndarray, window: int = 3) -> np.ndarray:
    if window <= 1 or array.size == 0:
        return array
    pad = window // 2
    padded = np.pad(array, (pad, pad), mode="edge")
    return np.convolve(padded, np.ones(window) / window, mode="valid")


# -----------------------
# ML-first boundary detection (adaptive)
# -----------------------
ORDINAL_TOKENS = [
    r"first patient",
    r"second patient",
    r"third patient",
    r"fourth patient",
    r"1st patient",
    r"2nd patient",
    r"3rd patient",
    r"4th patient",
    r"first case",
    r"second case",
    r"third case",
]
_ORDINAL_RE = re.compile("|".join(ORDINAL_TOKENS), flags=re.I)

# for explicit patient-case segmentation
_PATIENT_ORDINAL_RE = re.compile(
    r"\b(?:first|1st|second|2nd|third|3rd|fourth|4th)\s+patient\b", flags=re.I
)


def ordinal_bias_array(sentences: List[str]) -> np.ndarray:
    n = len(sentences)
    if n < 2:
        return np.ones(0, dtype=float)
    boost = np.ones(n - 1, dtype=float)
    for i in range(n - 1):
        # check the next sentence (where ordinal often appears)
        if _ORDINAL_RE.search(sentences[i + 1]):
            boost[i] = 1.25  # conservative nudge; tuneable
    return boost


def adaptive_threshold_from_sims(smoothed_sims: np.ndarray) -> float:
    if smoothed_sims.size == 0:
        return 0.28
    # small arrays -> return reasonable default
    if smoothed_sims.size < 6:
        return 0.28
    vals = smoothed_sims.reshape(-1, 1)
    if _HAS_SKLEARN:
        try:
            kmeans = KMeans(n_clusters=2, random_state=0, n_init=10).fit(vals)
            centers = sorted([c[0] for c in kmeans.cluster_centers_])
            mid = float((centers[0] + centers[1]) / 2.0)
            return max(0.05, min(mid, 0.6))
        except Exception:
            pass
    # fallback: mean - 0.5*std, clamped
    mu = float(np.mean(smoothed_sims))
    sigma = float(np.std(smoothed_sims))
    return max(0.05, min(mu - 0.5 * sigma, 0.6))


def enforce_min_segment_length(
    sentences: List[str], boundaries: List[int], min_words: int = 35
) -> List[Tuple[int, int]]:
    """
    Given a list of sentences and boundary indices (each boundary index i means a split between
    sentence i and i+1), return a list of segment ranges (start_idx, end_idx inclusive) after
    merging any segments with word_count < min_words into neighbors.

    This preserves order and merges small segments with the previous segment when possible,
    otherwise with the next one. This is deterministic and safe for production.
    """
    # build initial segments from boundaries
    segs: List[Tuple[int, int]] = []
    start = 0
    for b in boundaries:
        end = b
        segs.append((start, end))
        start = b + 1
    segs.append((start, len(sentences) - 1))

    def seg_word_count(seg: Tuple[int, int]) -> int:
        s, e = seg
        return sum(len(sentences[i].split()) for i in range(s, e + 1))

    # merge small segments into neighbors until all meet min_words or only one segment left
    i = 0
    while i < len(segs):
        wc = seg_word_count(segs[i])
        if wc < min_words and len(segs) > 1:
            # prefer merging with left neighbor if exists, else right
            if i > 0:
                s_prev, e_prev = segs[i - 1]
                s_cur, e_cur = segs[i]
                segs[i - 1] = (s_prev, e_cur)
                segs.pop(i)
                i = max(i - 1, 0)
            else:
                # merge with next segment
                s_cur, e_cur = segs[i]
                s_next, e_next = segs[i + 1]
                segs[i] = (s_cur, e_next)
                segs.pop(i + 1)
        else:
            i += 1

    return segs


def find_boundaries_ml(
    smoothed_sims: np.ndarray, sentences: List[str], sim_threshold: Optional[float] = None
) -> List[int]:
    if smoothed_sims.size == 0:
        return []
    thresh = sim_threshold if sim_threshold is not None else adaptive_threshold_from_sims(
        smoothed_sims
    )
    bias = ordinal_bias_array(sentences)  # length n-1
    raw = thresh - smoothed_sims
    raw = raw * bias
    # adaptive eps: 10% of dynamic range or small floor
    rng = float(np.max(raw) - np.min(raw)) if raw.size > 0 else 0.0
    eps = max(0.02, rng * 0.1)
    lows = np.where(raw > eps)[0]
    if lows.size == 0:
        return []
    boundaries = [int(lows[0])]
    for idx in lows[1:]:
        if idx - boundaries[-1] > 1:
            boundaries.append(int(idx))
    return boundaries


# -----------------------
# Post-processing: fix irregular splits (vitals/continuations)
# -----------------------
_CONTINUATION_PATTERNS = [
    r"^\s*(blood pressure|bp\b|vitals?|oxygen|oxygen saturation|pulse|heart rate|temp|temperature|temperatures|current vitals)\b",
    r"^\s*(we need|we'll need|please|please log|please schedule|arrange|schedule|priority)\b",
    r"^\s*\d{1,3}(\.\d+)?\s*(percent|%)?",  # numeric-start lines (e.g. "102.5 Fahrenheit" or "89%")
    r"^\s*(urine test|cbc|ecg|troponin|x-?ray|ct|city scan|scan of the head|ultrasound|ecg,?)\b",
    r"^[a-z]",  # starts with lowercase (likely continuation)
]
_CONT_RE = re.compile("|".join(_CONTINUATION_PATTERNS), flags=re.I)


def fix_irregular_case_splits(cases: List[Dict], sentence_objs: List[Dict[str, Any]]) -> List[Dict]:
    """
    Merge case N into case N-1 if case N begins with an obvious continuation
    (vitals, numeric lines, 'we need', lowercase start, short fragments).
    sentence_objs is the normalized list of sentence dicts (with 'text','start','end').
    Returns new list of cases (with case_index and recomputed start/end/time/word_count).
    """
    if not cases or not sentence_objs:
        return cases

    # Build list of first-sentence texts for each case (if start_sent is present)
    first_texts: List[Tuple[Optional[int], str]] = []
    for c in cases:
        sidx = c.get("start_sent")
        if sidx is None:
            # fallback: find first sentence whose text is contained in c['text']
            txt = (c.get("text") or "").strip()
            sidx = None
            if txt:
                for i, s in enumerate(sentence_objs):
                    st = (s.get("text") or "").strip()
                    if st and st in txt:
                        sidx = i
                        break
        first_texts.append((sidx, c.get("text", "") or ""))

    merged: List[Dict] = []
    for i, case in enumerate(cases):
        if i == 0:
            merged.append(dict(case))
            continue

        sidx, _ = first_texts[i]
        # get the candidate first sentence string
        first_sent = ""
        if sidx is not None and 0 <= sidx < len(sentence_objs):
            first_sent = (sentence_objs[sidx].get("text") or "").strip()
        # if first_sent empty, fallback to first 40 chars of case text
        if not first_sent:
            first_sent = (case.get("text") or "")[:40].strip()

        # small-short fragment detection (<=6 words)
        short_fragment = len(first_sent.split()) <= 6

        # decide if it is continuation
        is_continuation = False
        if first_sent and _CONT_RE.search(first_sent):
            is_continuation = True
        elif short_fragment and first_sent and first_sent[0].islower():
            is_continuation = True

        if is_continuation and merged:
            # merge into previous
            prev = merged[-1]
            # append texts (space-safe)
            prev_text = (prev.get("text") or "").rstrip()
            add_text = (case.get("text") or "").lstrip()
            prev["text"] = (prev_text + " " + add_text).strip()

            # update end_sent / end_time / word_count
            if case.get("end_sent") is not None:
                prev["end_sent"] = case.get("end_sent")
            if case.get("end_time") is not None:
                prev["end_time"] = case.get("end_time")
            prev["word_count"] = len(prev["text"].split())
        else:
            merged.append(dict(case))

    # reindex case_index and ensure integers
    for idx, c in enumerate(merged, start=1):
        c["case_index"] = idx
        # ensure ints for start/end sent where possible
        if c.get("start_sent") is not None:
            try:
                c["start_sent"] = int(c["start_sent"])
            except Exception:
                c["start_sent"] = None
        if c.get("end_sent") is not None:
            try:
                c["end_sent"] = int(c["end_sent"])
            except Exception:
                c["end_sent"] = None
        c["word_count"] = int(c.get("word_count", len((c.get("text") or "").split())))
    return merged


# -----------------------
# Length-based fallback (deterministic)
# -----------------------
def _sentence_length_fallback_segments(
    sentences: List[str], min_segment_words: int = 35
) -> List[Dict]:
    out: List[Dict] = []
    buf: List[str] = []
    buf_count = 0
    idx = 0
    for s in sentences:
        wc = len(s.split())
        buf.append(s)
        buf_count += wc
        if buf_count >= min_segment_words:
            txt = " ".join(buf).strip()
            out.append(
                {
                    "case_index": len(out) + 1,
                    "text": txt,
                    "start_sent": idx - (len(buf) - 1),
                    "end_sent": idx,
                    "word_count": len(txt.split()),
                    "start_time": None,
                    "end_time": None,
                }
            )
            buf = []
            buf_count = 0
        idx += 1
    if buf:
        txt = " ".join(buf).strip()
        start_idx = max(0, idx - len(buf))
        out.append(
            {
                "case_index": len(out) + 1,
                "text": txt,
                "start_sent": start_idx,
                "end_sent": idx - 1,
                "word_count": len(txt.split()),
                "start_time": None,
                "end_time": None,
            }
        )
    return out


# -----------------------
# Input normalization / adapters
# -----------------------
def _sentences_from_input(transcript_in: Union[str, dict, list]) -> List[Dict[str, Any]]:
    if isinstance(transcript_in, dict):
        if "segments" in transcript_in and isinstance(transcript_in["segments"], list):
            out: List[Dict[str, Any]] = []
            for s in transcript_in["segments"]:
                text = s.get("text") if isinstance(s, dict) else str(s)
                start = s.get("start") if isinstance(s, dict) else None
                end = s.get("end") if isinstance(s, dict) else None
                speaker = s.get("speaker") if isinstance(s, dict) else None
                out.append(
                    {"text": text or "", "start": start, "end": end, "speaker": speaker}
                )
            return out
        if "sentences" in transcript_in and isinstance(
            transcript_in["sentences"], list
        ):
            out2: List[Dict[str, Any]] = []
            for s in transcript_in["sentences"]:
                if isinstance(s, dict):
                    out2.append(
                        {
                            "text": s.get("text", ""),
                            "start": s.get("start"),
                            "end": s.get("end"),
                            "speaker": s.get("speaker"),
                        }
                    )
                else:
                    out2.append(
                        {"text": str(s), "start": None, "end": None, "speaker": None}
                    )
            return out2
        txt = transcript_in.get("text", "") or ""
        sents = split_into_sentences(txt)
        return [{"text": s, "start": None, "end": None, "speaker": None} for s in sents]

    if isinstance(transcript_in, list):
        if len(transcript_in) == 0:
            return []
        if isinstance(transcript_in[0], dict):
            out3: List[Dict[str, Any]] = []
            for s in transcript_in:
                out3.append(
                    {
                        "text": s.get("text", ""),
                        "start": s.get("start"),
                        "end": s.get("end"),
                        "speaker": s.get("speaker"),
                    }
                )
            return out3
        else:
            return [
                {"text": str(s), "start": None, "end": None, "speaker": None}
                for s in transcript_in
            ]

    if isinstance(transcript_in, str):
        sents2 = split_into_sentences(transcript_in)
        return [{"text": s, "start": None, "end": None, "speaker": None} for s in sents2]

    return []


def _segment_by_patient_ordinals(
    sentence_objs: List[Dict[str, Any]]
) -> Optional[List[Dict]]:
    """
    Ordinal-first segmentation:

    - Case 1: intro/meta (all sentences BEFORE the first 'first/1st patient').
    - Case 2..N+1: one case per patient, using ordinals like
      'first patient', 'second patient', '3rd patient', '4th patient'.

    Special handling when an ordinal appears in the MIDDLE of a sentence, e.g.:
        "Blood pressure ... priority high. Second patient, the patient name is ..."
    In that case:
      - The PREFIX before 'Second patient' is attached to the PREVIOUS case
        (intro or previous patient).
      - The 'Second patient...' part and the rest of that sentence belongs
        to the NEW patient case.
    """
    # 1) Find all sentences that contain a patient-ordinal phrase
    ordinal_meta: List[Tuple[int, int]] = []  # (sent_idx, match_start_char)
    for i, s in enumerate(sentence_objs):
        text = (s.get("text") or "")
        m = _PATIENT_ORDINAL_RE.search(text)
        if m:
            ordinal_meta.append((i, m.start()))

    if not ordinal_meta:
        return None  # no explicit patient ordinals → let ML handle segmentation

    ordinal_indices = [om[0] for om in ordinal_meta]

    # 2) Build ranges:
    #    - optional intro range (0 .. first_ordinal_sent-1)
    #    - one range per patient (from ordinal sentence to just before next ordinal)
    ranges: List[Dict[str, Any]] = []

    first_ord_sent = ordinal_indices[0]
    if first_ord_sent > 0:
        ranges.append({
            "kind": "intro",
            "start": 0,
            "end": first_ord_sent - 1,
            "patient_k": None,
        })

    for patient_k, ord_idx in enumerate(ordinal_indices):
        if patient_k + 1 < len(ordinal_indices):
            end_idx = ordinal_indices[patient_k + 1] - 1
        else:
            end_idx = len(sentence_objs) - 1

        ranges.append({
            "kind": "patient",
            "start": ord_idx,
            "end": end_idx,
            "patient_k": patient_k,
        })

    cases: List[Dict] = []

    # 3) Walk ranges in order and build case texts
    for r in ranges:
        kind = r["kind"]
        s_idx = r["start"]
        e_idx = r["end"]

        texts: List[str] = []

        if kind == "intro":
            # Just glue all intro sentences together
            for i in range(s_idx, e_idx + 1):
                sent_text = (sentence_objs[i].get("text") or "").strip()
                if sent_text:
                    texts.append(sent_text)

        else:
            # Patient range
            patient_k: int = r["patient_k"]
            ord_sent_idx, ord_char_pos = ordinal_meta[patient_k]

            for i in range(s_idx, e_idx + 1):
                sent_text = (sentence_objs[i].get("text") or "").strip()
                if not sent_text:
                    continue

                if i == ord_sent_idx:
                    # This is the sentence containing THIS patient's ordinal
                    prefix = sent_text[:ord_char_pos].strip()
                    patient_part = sent_text[ord_char_pos:].strip()

                    # Attach prefix to PREVIOUS case (intro or previous patient),
                    # if there is one and the prefix is non-empty.
                    if prefix and cases:
                        prev = cases[-1]
                        prev_text = prev.get("text") or ""
                        if prev_text:
                            prev["text"] = (prev_text.rstrip() + " " + prefix).strip()
                        else:
                            prev["text"] = prefix
                        prev["word_count"] = len(prev["text"].split())

                    # For this patient case, only keep the patient_part from this sentence
                    if patient_part:
                        texts.append(patient_part)
                else:
                    # Regular sentence inside this patient's span
                    texts.append(sent_text)

        full_text = " ".join(texts).strip()
        if not full_text:
            continue

        # Compute start/end timestamps from the underlying sentence timecodes
        starts = [
            sentence_objs[i].get("start")
            for i in range(s_idx, e_idx + 1)
            if sentence_objs[i].get("start") is not None
        ]
        ends = [
            sentence_objs[i].get("end")
            for i in range(s_idx, e_idx + 1)
            if sentence_objs[i].get("end") is not None
        ]
        start_time = float(starts[0]) if starts else None
        end_time = float(ends[-1]) if ends else None

        cases.append(
            {
                "case_index": len(cases) + 1,
                "text": full_text,
                "start_sent": s_idx,
                "end_sent": e_idx,
                "word_count": len(full_text.split()),
                "start_time": start_time,
                "end_time": end_time,
            }
        )

    if not cases:
        return None

    logger.info(
        "Using explicit ordinal-based patient segmentation with %d cases "
        "(intro as case 1 when present).",
        len(cases),
    )
    return cases


# -----------------------
# Main API
# -----------------------
def segment_transcript(
    transcript: Union[str, dict, list],
    *,
    merge_min_words: int = 6,
    smooth_window: int = 3,
    sim_threshold: Optional[float] = None,
    min_segment_words: int = 35,
    embed_model: str = "all-MiniLM-L6-v2",
    embed_batch_size: int = 32,
    device: Optional[str] = None,
) -> List[Dict]:
    sentence_objs = _sentences_from_input(transcript)
    if not sentence_objs:
        logger.warning("Empty transcript provided after normalization.")
        return []

    transcript_text = " ".join(s.get("text", "") for s in sentence_objs).strip()
    if not transcript_text:
        logger.warning("Transcript text empty after normalization.")
        return []

    raw_sent_texts: List[str] = [s.get("text", "").strip() for s in sentence_objs]
    timestamps: List[Tuple[Optional[float], Optional[float]]] = [
        (s.get("start"), s.get("end")) for s in sentence_objs
    ]

    # 1) Try ordinal-based patient segmentation first (1 patient = 1 case).
    ordinal_cases = _segment_by_patient_ordinals(sentence_objs)
    if ordinal_cases:
        return ordinal_cases

    # 2) Fall back to ML-based segmentation.
    merged_texts = merge_short_sentences(raw_sent_texts, min_words=merge_min_words)
    timestamps_available = any(t[0] is not None or t[1] is not None for t in timestamps)
    sentences_for_embedding = raw_sent_texts if timestamps_available else merged_texts

    if len(sentences_for_embedding) <= 4:
        txt = " ".join(sentences_for_embedding).strip()
        return [
            {
                "case_index": 1,
                "text": txt,
                "start_sent": 0,
                "end_sent": len(sentences_for_embedding) - 1,
                "word_count": len(txt.split()),
                "start_time": timestamps[0][0] if timestamps else None,
                "end_time": timestamps[-1][1] if timestamps else None,
            }
        ]

    logger.info(
        "Running ML segmentation on %d sentences (timestamps_available=%s)",
        len(sentences_for_embedding),
        timestamps_available,
    )

    # embedder availability
    if not _HAS_ST:
        logger.warning(
            "sentence-transformers not available; using deterministic fallback segmentation."
        )
        fallback_sentences = merged_texts if not timestamps_available else raw_sent_texts
        segments_out = _sentence_length_fallback_segments(
            fallback_sentences, min_segment_words
        )
        try:
            segments_out = fix_irregular_case_splits(segments_out, sentence_objs)
        except Exception:
            logger.exception(
                "fix_irregular_case_splits failed in fallback; returning unmodified segments"
            )
        return segments_out

    device = _detect_device(device)
    try:
        embedder = get_embedder(embed_model, device=device)
    except Exception as e:
        logger.exception("Embedder load failed: %s", e)
        fallback_sentences = merged_texts if not timestamps_available else raw_sent_texts
        segments_out = _sentence_length_fallback_segments(
            fallback_sentences, min_segment_words
        )
        try:
            segments_out = fix_irregular_case_splits(segments_out, sentence_objs)
        except Exception:
            logger.exception(
                "fix_irregular_case_splits failed in embedder-fallback; returning unmodified segments"
            )
        return segments_out

    try:
        embeddings = batch_encode(
            embedder, sentences_for_embedding, batch_size=embed_batch_size
        )
    except Exception as e:
        logger.exception("Embedding failed: %s", e)
        try:
            embedder_cpu = get_embedder(embed_model, device="cpu")
            embeddings = batch_encode(
                embedder_cpu,
                sentences_for_embedding,
                batch_size=max(1, min(embed_batch_size, 16)),
            )
        except Exception as e2:
            logger.exception("CPU embedding fallback failed: %s", e2)
            fallback_sentences = merged_texts if not timestamps_available else raw_sent_texts
            segments_out = _sentence_length_fallback_segments(
                fallback_sentences, min_segment_words
            )
            try:
                segments_out = fix_irregular_case_splits(segments_out, sentence_objs)
            except Exception:
                logger.exception(
                    "fix_irregular_case_splits failed in CPU-fallback; returning unmodified segments"
                )
            return segments_out

    if embeddings.size == 0 or embeddings.shape[0] != len(sentences_for_embedding):
        logger.error("Embedding unexpected shape; using deterministic fallback.")
        fallback_sentences = merged_texts if not timestamps_available else raw_sent_texts
        segments_out = _sentence_length_fallback_segments(
            fallback_sentences, min_segment_words
        )
        try:
            segments_out = fix_irregular_case_splits(segments_out, sentence_objs)
        except Exception:
            logger.exception(
                "fix_irregular_case_splits failed in shape-fallback; returning unmodified segments"
            )
        return segments_out

    sims = cosine_similarities(embeddings)
    smoothed = smooth(sims, window=smooth_window)
    boundaries = find_boundaries_ml(
        smoothed, sentences_for_embedding, sim_threshold=sim_threshold
    )
    seg_ranges = enforce_min_segment_length(
        sentences_for_embedding, boundaries, min_words=min_segment_words
    )

    segments_out: List[Dict] = []
    for idx, (s, e) in enumerate(seg_ranges, start=1):
        if timestamps_available:
            txt = " ".join(raw_sent_texts[s : e + 1]).strip()
        else:
            txt = " ".join(sentences_for_embedding[s : e + 1]).strip()

        start_time: Optional[float] = None
        end_time: Optional[float] = None
        try:
            if timestamps_available and len(timestamps) == len(raw_sent_texts):
                starts = [t[0] for t in timestamps[s : e + 1] if t[0] is not None]
                ends = [t[1] for t in timestamps[s : e + 1] if t[1] is not None]
                start_time = float(starts[0]) if starts else None
                end_time = float(ends[-1]) if ends else None
        except Exception:
            start_time = None
            end_time = None

        segments_out.append(
            {
                "case_index": idx,
                "text": txt,
                "start_sent": s,
                "end_sent": e,
                "word_count": len(txt.split()),
                "start_time": start_time,
                "end_time": end_time,
            }
        )

    # conservative post-fix: merge obvious continuation fragments into previous case
    try:
        segments_out = fix_irregular_case_splits(segments_out, sentence_objs)
    except Exception:
        logger.exception(
            "fix_irregular_case_splits failed after ML segmentation; returning unmodified segments"
        )

    logger.info(
        "Produced %d ML segments (timestamps_available=%s)",
        len(segments_out),
        timestamps_available,
    )
    return segments_out


# -----------------------
# CLI helpers
# -----------------------
def _load_input(path_or_obj: str) -> Union[str, dict]:
    """
    Load transcript input which can be:
      - A path to a JSON/text file (Windows or POSIX style, e.g. '.\\foo\\bar.json' or 'foo/bar.json')
      - A JSON string
      - A raw text string

    This is made robust for devcontainers where the user may pass Windows-style paths
    ('.\\pipeline_outputs\\asr_output.json') but the filesystem is Linux-style. We try
    a few normalized variants of the path before falling back to treating it as text.
    """
    from pathlib import Path

    # If it's not even a string, just return as-is
    if not isinstance(path_or_obj, str):
        return path_or_obj

    raw = path_or_obj.strip().strip('"').strip("'")

    # Heuristic: does this look like a file path?
    looks_like_path = ("\\" in raw) or ("/" in raw) or raw.lower().endswith(
        (".json", ".txt")
    )

    if looks_like_path:
        candidates: List[str] = []

        # 1) As-is
        candidates.append(raw)

        # 2) Replace backslashes with forward slashes
        if "\\" in raw:
            candidates.append(raw.replace("\\", "/"))

            # 3) Special-case '.\\' -> './'
            if raw.startswith(".\\"):
                candidates.append("./" + raw[2:].replace("\\", "/"))

        # 4) Also try with leading "./" if it's a relative path without it
        if not raw.startswith(("/", "./")):
            candidates.append("./" + raw.replace("\\", "/"))

        tried: set[str] = set()
        for cand in candidates:
            if cand in tried:
                continue
            tried.add(cand)

            p = Path(cand)
            if p.exists():
                try:
                    with p.open("r", encoding="utf-8") as fh:
                        try:
                            obj = json.load(fh)
                            logger.info("Loaded transcript JSON from file: %s", p)
                            return obj
                        except Exception:
                            # Not valid JSON, treat as plain text file
                            fh.seek(0)
                            txt = fh.read()
                            logger.info("Loaded plain text transcript from file: %s", p)
                            return txt
                except Exception as e:
                    logger.exception("Failed to read input file %s: %s", p, e)

    # If we reach here, either it didn't look like a path or no candidate file existed.
    # Try parsing directly as JSON string.
    try:
        obj = json.loads(raw)
        logger.info("Loaded transcript from JSON string input.")
        return obj
    except Exception:
        # Fall back to treating it as raw text transcript.
        logger.info("Treating input as raw text transcript (no file/JSON match).")
        return raw


def main_cli(argv: Optional[List[str]] = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        description="Segment transcript into patient cases (ML-based with fallbacks)"
    )
    p.add_argument(
        "input", help="path to transcript.txt or JSON containing 'segments' or 'text'"
    )
    p.add_argument("--out", "-o", default="cases.json")
    p.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    p.add_argument("--min-segment-words", default=35, type=int)
    args = p.parse_args(argv)

    inp = _load_input(args.input)
    segs = segment_transcript(
        inp,
        embed_model=args.embed_model,
        min_segment_words=args.min_segment_words,
    )

    # ---- Write primary segmentation output ----
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"cases": segs}, fh, ensure_ascii=False, indent=2)
    logger.info("Wrote %d cases to %s", len(segs), args.out)

    # ---- Postprocess and write structured JSON (defensive) ----
    try:
        # ensure repo root (one level above this file) is on sys.path so `import Segment...` succeeds
        from pathlib import Path as _Path

        repo_root = str(_Path(__file__).resolve().parent.parent)
        if repo_root not in sys.path:
            sys.path.insert(0, repo_root)

        # import postprocess functions (module optional)
        from Segment.postprocess import (  # type: ignore
            postprocess_cases,
            write_structured_cases,
        )
    except Exception as e:
        logger.info("Segment.postprocess not available or failed to import: %s", e)
    else:
        try:
            case_texts: List[str] = []
            for c in segs:
                if isinstance(c, dict):
                    txt = c.get("text") or c.get("sentence") or ""
                else:
                    txt = str(c)
                case_texts.append(txt)

            roster = None  # optional future feature

            structured = postprocess_cases(case_texts, roster=roster)

            from pathlib import Path

            out_dir = (
                Path(args.out).parent
                if Path(args.out).parent.exists()
                else Path(".")
            )
            struct_path = out_dir / "segment_structured.json"

            write_structured_cases(str(struct_path), structured)
            logger.info(
                "Wrote structured cases to %s (count=%d)",
                str(struct_path),
                len(structured),
            )
        except Exception as e:
            logger.exception("Postprocessing failed: %s", e)

    return 0


if __name__ == "__main__":
    raise SystemExit(main_cli())
