# Segment/segment.py
"""Segmenter: ML-first segmentation for ASR transcripts (production-ready).

Behavior:
 - Accepts str, list-of-sentences (optionally timestamped), or ASR dict with 'segments'.
 - Compute sentence embeddings (sentence-transformers); cached per model+device.
 - Compute pairwise cosine similarity between consecutive sentences, smooth, detect low-sim regions.
 - Adaptive threshold (kmeans-based) or robust fallback to decide candidate boundaries.
 - Soft ordinal bias (nudges boundary score when "first patient", "2nd patient" tokens found) — bias only.
 - Deterministic fallback segmentation when ML libs not available.
 - CLI for quick usage: writes {"cases":[...]} to an output file.

Drop this into Segment/segment.py
"""
from __future__ import annotations
import re
import sys
import json
import logging
from typing import List, Tuple, Dict, Union, Optional, Any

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

logger = logging.getLogger("segment")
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
    cleaned = [re.sub(r"^\s*(um|uh|ah|hmm|mm)+\b[:,]?\s*", "", s, flags=re.I).strip() for s in parts]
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
        raise RuntimeError("sentence-transformers not available")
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
# ordinal tokens used for soft bias only (do not force)
ORDINAL_TOKENS = [
    r"first patient", r"second patient", r"third patient", r"fourth patient",
    r"1st patient", r"2nd patient", r"3rd patient", r"4th patient",
    r"first case", r"second case", r"third case"
]
_ORDINAL_RE = re.compile("|".join(ORDINAL_TOKENS), flags=re.I)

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

def enforce_min_segment_length(sentences: List[str], boundaries: List[int], min_words: int = 35) -> List[Tuple[int, int]]:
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

def find_boundaries_ml(smoothed_sims: np.ndarray, sentences: List[str], sim_threshold: Optional[float] = None) -> List[int]:
    if smoothed_sims.size == 0:
        return []
    thresh = sim_threshold if sim_threshold is not None else adaptive_threshold_from_sims(smoothed_sims)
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
# Length-based fallback (deterministic)
# -----------------------
def _sentence_length_fallback_segments(sentences: List[str], min_segment_words: int = 35) -> List[Dict]:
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
            out.append({
                "case_index": len(out) + 1,
                "text": txt,
                "start_sent": idx - (len(buf) - 1),
                "end_sent": idx,
                "word_count": len(txt.split()),
                "start_time": None,
                "end_time": None
            })
            buf = []
            buf_count = 0
        idx += 1
    if buf:
        txt = " ".join(buf).strip()
        start_idx = max(0, idx - len(buf))
        out.append({
            "case_index": len(out) + 1,
            "text": txt,
            "start_sent": start_idx,
            "end_sent": idx - 1,
            "word_count": len(txt.split()),
            "start_time": None,
            "end_time": None
        })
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
                out.append({"text": text or "", "start": start, "end": end, "speaker": speaker})
            return out
        if "sentences" in transcript_in and isinstance(transcript_in["sentences"], list):
            out = []
            for s in transcript_in["sentences"]:
                if isinstance(s, dict):
                    out.append({"text": s.get("text",""), "start": s.get("start"), "end": s.get("end"), "speaker": s.get("speaker")})
                else:
                    out.append({"text": str(s), "start": None, "end": None, "speaker": None})
            return out
        txt = transcript_in.get("text", "") or ""
        sents = split_into_sentences(txt)
        return [{"text": s, "start": None, "end": None, "speaker": None} for s in sents]

    if isinstance(transcript_in, list):
        if len(transcript_in) == 0:
            return []
        if isinstance(transcript_in[0], dict):
            out = []
            for s in transcript_in:
                out.append({"text": s.get("text",""), "start": s.get("start"), "end": s.get("end"), "speaker": s.get("speaker")})
            return out
        else:
            return [{"text": str(s), "start": None, "end": None, "speaker": None} for s in transcript_in]

    if isinstance(transcript_in, str):
        sents = split_into_sentences(transcript_in)
        return [{"text": s, "start": None, "end": None, "speaker": None} for s in sents]

    return []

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

    transcript_text = " ".join(s.get("text","") for s in sentence_objs).strip()
    if not transcript_text:
        logger.warning("Transcript text empty after normalization.")
        return []

    raw_sent_texts: List[str] = [s.get("text","").strip() for s in sentence_objs]
    timestamps: List[Tuple[Optional[float], Optional[float]]] = [(s.get("start"), s.get("end")) for s in sentence_objs]

    merged_texts = merge_short_sentences(raw_sent_texts, min_words=merge_min_words)
    timestamps_available = any(t[0] is not None or t[1] is not None for t in timestamps)
    sentences_for_embedding = raw_sent_texts if timestamps_available else merged_texts

    if len(sentences_for_embedding) <= 4:
        txt = " ".join(sentences_for_embedding).strip()
        return [{
            "case_index": 1,
            "text": txt,
            "start_sent": 0,
            "end_sent": len(sentences_for_embedding) - 1,
            "word_count": len(txt.split()),
            "start_time": timestamps[0][0] if timestamps else None,
            "end_time": timestamps[-1][1] if timestamps else None
        }]

    logger.info("Running ML segmentation on %d sentences (timestamps_available=%s)", len(sentences_for_embedding), timestamps_available)

    # embedder availability
    if not _HAS_ST:
        logger.warning("sentence-transformers not available; using deterministic fallback segmentation.")
        fallback_sentences = merged_texts if not timestamps_available else raw_sent_texts
        return _sentence_length_fallback_segments(fallback_sentences, min_segment_words)

    device = _detect_device(device)
    try:
        embedder = get_embedder(embed_model, device=device)
    except Exception as e:
        logger.exception("Embedder load failed: %s", e)
        fallback_sentences = merged_texts if not timestamps_available else raw_sent_texts
        return _sentence_length_fallback_segments(fallback_sentences, min_segment_words)

    try:
        embeddings = batch_encode(embedder, sentences_for_embedding, batch_size=embed_batch_size)
    except Exception as e:
        logger.exception("Embedding failed: %s", e)
        try:
            embedder_cpu = get_embedder(embed_model, device="cpu")
            embeddings = batch_encode(embedder_cpu, sentences_for_embedding, batch_size=max(1, min(embed_batch_size, 16)))
        except Exception as e2:
            logger.exception("CPU embedding fallback failed: %s", e2)
            fallback_sentences = merged_texts if not timestamps_available else raw_sent_texts
            return _sentence_length_fallback_segments(fallback_sentences, min_segment_words)

    if embeddings.size == 0 or embeddings.shape[0] != len(sentences_for_embedding):
        logger.error("Embedding unexpected shape; using deterministic fallback.")
        fallback_sentences = merged_texts if not timestamps_available else raw_sent_texts
        return _sentence_length_fallback_segments(fallback_sentences, min_segment_words)

    sims = cosine_similarities(embeddings)
    smoothed = smooth(sims, window=smooth_window)
    boundaries = find_boundaries_ml(smoothed, sentences_for_embedding, sim_threshold=sim_threshold)
    seg_ranges = enforce_min_segment_length(sentences_for_embedding, boundaries, min_words=min_segment_words)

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

        segments_out.append({
            "case_index": idx,
            "text": txt,
            "start_sent": s,
            "end_sent": e,
            "word_count": len(txt.split()),
            "start_time": start_time,
            "end_time": end_time,
        })

    logger.info("Produced %d ML segments (timestamps_available=%s)", len(segments_out), timestamps_available)
    return segments_out

# -----------------------
# CLI helpers
# -----------------------
def _load_input(path_or_obj: str) -> Union[str, dict]:
    p = None
    try:
        p = __import__("pathlib").Path(path_or_obj)
    except Exception:
        p = None
    if p and p.exists():
        with open(p, "r", encoding="utf-8") as fh:
            try:
                return json.load(fh)
            except Exception:
                return fh.read()
    try:
        return json.loads(path_or_obj)
    except Exception:
        return path_or_obj

def main_cli(argv: Optional[List[str]] = None) -> int:
    import argparse
    p = argparse.ArgumentParser(description="Segment transcript into patient cases (ML-first, adaptive threshold)")
    p.add_argument("input", help="path to transcript.txt or JSON containing 'segments' or 'text'")
    p.add_argument("--out", "-o", default="cases.json")
    p.add_argument("--embed-model", default="all-MiniLM-L6-v2")
    p.add_argument("--min-segment-words", default=35, type=int)
    p.add_argument("--smooth-window", default=3, type=int)
    p.add_argument("--sim-threshold", default=None, type=float, help="Optional fixed similarity threshold (overrides adaptive)")
    args = p.parse_args(argv)

    inp = _load_input(args.input)
    segs = segment_transcript(inp,
                              merge_min_words=6,
                              smooth_window=args.smooth_window,
                              sim_threshold=args.sim_threshold,
                              min_segment_words=args.min_segment_words,
                              embed_model=args.embed_model)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump({"cases": segs}, fh, ensure_ascii=False, indent=2)
    logger.info("Wrote %d cases to %s", len(segs), args.out)
    return 0

if __name__ == "__main__":
    raise SystemExit(main_cli())
