#!/usr/bin/env python3
"""
ASR/transcribe.py  (final merged)

Single-file production-ready ASR runner combining:
 - VAD-aware chunking (webrtcvad)
 - fixed-length chunk fallback (original)
 - faster-whisper preferred, openai/whisper fallback
 - pydub-based conversion to 16k mono WAV (ffmpeg required)
 - safe temp handling, retries, and stitched segments
 - vocabulary corrections via VOCAB_MAP
 - CLI + programmatic API

Usage (CLI):
  python ASR/transcribe.py path/to/audio --model small --json-out out.json --save outputs/txt.txt

Programmatic:
  from ASR.transcribe import transcribe_audio_file
  res = transcribe_audio_file("uploads/patient sample 1.wav", model_name="small")
"""
from __future__ import annotations
import argparse
import logging
import os
import sys
import tempfile
import math
import json
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

# Prefer faster-whisper; fallback to openai/whisper
_HAS_FASTER = False
_HAS_WHISPER = False
try:
    from faster_whisper import WhisperModel  # type: ignore
    _HAS_FASTER = True
except Exception:
    _HAS_FASTER = False

try:
    import whisper  # type: ignore
    _HAS_WHISPER = True
except Exception:
    _HAS_WHISPER = False

# audio libs
try:
    from pydub import AudioSegment
except Exception as e:
    print("ERROR: pydub is required for audio conversion. pip install pydub and ensure ffmpeg is installed.")
    raise

import soundfile as sf
import numpy as np
from scipy import signal

# VAD
import webrtcvad

# optional torch check for device
try:
    import torch  # type: ignore
except Exception:
    torch = None

# logging
logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")
logger = logging.getLogger("asr")

# -------------------------
# Configuration
# -------------------------
DEFAULT_MODEL = "small"
TARGET_SR = 16000
DEFAULT_CHUNK_SECONDS = 240
MAX_CHUNK_SECONDS = 180    # max safe chunk length for model calls
OVERLAP_SECONDS = 0.5     # overlap when splitting long voiced region
VAD_FRAME_MS = 30

# Small domain vocab map - extend as needed
VOCAB_MAP: Dict[str, str] = {
    "carvedol": "carvedilol",
    "aspiriin": "aspirin",
}

# -------------------------
# Utilities
# -------------------------
def detect_device() -> str:
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    return "cpu"

def apply_vocab_map(text: str, mapping: Dict[str, str]) -> str:
    if not mapping:
        return text
    out = text
    for wrong, right in mapping.items():
        out = out.replace(wrong, right)
        out = out.replace(wrong.capitalize(), right.capitalize())
    return out

# -------------------------
# Audio helpers
# -------------------------
def ensure_wav_16k_mono(src_path: str, dst_path: str) -> None:
    """Convert arbitrary input to 16kHz mono WAV using pydub (ffmpeg required)."""
    logger.info("Converting %s -> %s (16k mono wav)", src_path, dst_path)
    audio = AudioSegment.from_file(src_path)
    audio = audio.set_frame_rate(TARGET_SR).set_channels(1).set_sample_width(2)
    audio.export(dst_path, format="wav")
    logger.info("Converted -> %s", dst_path)

def split_wav_fixed(wav_path: str, max_seconds: int = DEFAULT_CHUNK_SECONDS) -> List[str]:
    """Split WAV into fixed-length chunks; return paths (temp files)."""
    audio = AudioSegment.from_wav(wav_path)
    duration_s = math.ceil(len(audio) / 1000.0)
    if duration_s <= max_seconds:
        return [wav_path]
    tmpdir = Path(tempfile.mkdtemp(prefix="tx_chunks_"))
    logger.info("Splitting %s (%ds) into %ds chunks in %s", wav_path, duration_s, max_seconds, tmpdir)
    chunks: List[str] = []
    idx = 0
    while idx < duration_s:
        start_ms = idx * 1000
        end_ms = min((idx + max_seconds) * 1000, len(audio))
        seg = audio[start_ms:end_ms]
        out_path = tmpdir / f"chunk_{idx}_{idx+max_seconds}.wav"
        seg.export(str(out_path), format="wav")
        chunks.append(str(out_path))
        idx += max_seconds
    logger.info("Created %d chunks", len(chunks))
    return chunks

# -------------------------
# VAD helpers
# -------------------------
def wav_to_pcm16_bytes(wav_path: str) -> Tuple[bytes,int]:
    audio = AudioSegment.from_wav(wav_path)
    return audio.raw_data, audio.frame_rate

def frames_from_bytes(pcm16_bytes: bytes, sample_rate: int, frame_ms: int = VAD_FRAME_MS):
    n_bytes_per_frame = int(sample_rate * frame_ms / 1000) * 2
    offset = 0
    while offset + n_bytes_per_frame <= len(pcm16_bytes):
        yield pcm16_bytes[offset:offset + n_bytes_per_frame]
        offset += n_bytes_per_frame

def get_voiced_regions(wav_path: str, aggressiveness: int = 2) -> List[Tuple[float,float]]:
    logger.info("Running VAD on %s (aggr=%d)", wav_path, aggressiveness)
    pcm16, sr = wav_to_pcm16_bytes(wav_path)
    vad = webrtcvad.Vad(aggressiveness)
    frame_ms = VAD_FRAME_MS
    voiced: List[Tuple[float,float]] = []
    current_start = None
    cur_time = 0.0
    for frame in frames_from_bytes(pcm16, sr, frame_ms=frame_ms):
        is_speech = vad.is_speech(frame, sr)
        if is_speech and current_start is None:
            current_start = cur_time
        if (not is_speech) and current_start is not None:
            voiced.append((current_start, cur_time))
            current_start = None
        cur_time += frame_ms / 1000.0
    if current_start is not None:
        voiced.append((current_start, cur_time))
    # merge small gaps
    merged: List[Tuple[float,float]] = []
    for s,e in voiced:
        if not merged:
            merged.append((s,e))
            continue
        ps, pe = merged[-1]
        if s <= pe + 0.25:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s,e))
    return merged

def make_chunks_from_voiced_regions(regions: List[Tuple[float,float]], max_len: float = MAX_CHUNK_SECONDS, overlap: float = OVERLAP_SECONDS) -> List[Tuple[float,float]]:
    chunks: List[Tuple[float,float]] = []
    for s,e in regions:
        if e - s <= max_len:
            chunks.append((s,e))
        else:
            start = s
            while start < e:
                end = min(e, start + max_len)
                chunks.append((max(s, start - overlap), end))
                start += (max_len - overlap)
    return sorted(chunks, key=lambda x: x[0])

# -------------------------
# Model backend wrapper
# -------------------------
class ASRBackend:
    def __init__(self, model_name: str = DEFAULT_MODEL, device: Optional[str] = None, compute_type: Optional[str] = "int8_float16"):
        self.model_name = model_name
        self.device = device or detect_device()
        self.compute_type = compute_type
        self.backend = None
        self.model = None
        self._load()

    def _load(self):
        if _HAS_FASTER:
            try:
                logger.info("Loading faster-whisper model %s on %s (compute=%s)", self.model_name, self.device, self.compute_type)
                self.model = WhisperModel(self.model_name, device=self.device, compute_type=self.compute_type)
                self.backend = "faster-whisper"
                return
            except Exception as e:
                logger.exception("faster-whisper failed: %s", e)
        if _HAS_WHISPER:
            try:
                device = "cuda" if torch is not None and torch.cuda.is_available() else "cpu"
                logger.info("Loading openai/whisper model %s on %s", self.model_name, device)
                self.model = whisper.load_model(self.model_name, device=device)
                self.backend = "whisper"
                return
            except Exception as e:
                logger.exception("whisper failed: %s", e)
        raise RuntimeError("No ASR backend available. Install faster-whisper or openai-whisper.")

    def transcribe_chunk(self, audio_np: np.ndarray, sr: int, offset: float = 0.0, language: Optional[str] = None, beam_size: int = 5) -> List[Dict[str,Any]]:
        # faster-whisper path (supports numpy arrays)
        if self.backend == "faster-whisper":
            result = self.model.transcribe(audio_np, beam_size=beam_size, language=language, vad_filter=False)
            out: List[Dict[str,Any]] = []
            for seg in result:
                if isinstance(seg, (tuple, list)):
                    text = seg[0] if len(seg) > 0 else ""
                    start = seg[1] if len(seg) > 1 else 0.0
                    end = seg[2] if len(seg) > 2 else 0.0
                else:
                    text = getattr(seg, "text", "")
                    start = getattr(seg, "start", 0.0)
                    end = getattr(seg, "end", 0.0)
                if text and text.strip():
                    out.append({"start": float(offset + start), "end": float(offset + end), "text": text.strip()})
            return out
        # whisper path (write temp file)
        elif self.backend == "whisper":
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as tf:
                sf.write(tf.name, audio_np, sr)
                res = self.model.transcribe(tf.name, language=language)
            out = []
            for s in res.get("segments", []):
                out.append({"start": float(offset + s["start"]), "end": float(offset + s["end"]), "text": s["text"].strip()})
            return out
        else:
            raise RuntimeError("Unsupported backend")

# -------------------------
# Top-level pipeline
# -------------------------
def transcribe_audio_file(audio_path: str,
                          model_name: str = DEFAULT_MODEL,
                          language: Optional[str] = None,
                          vad_aggressiveness: int = 2,
                          max_chunk_seconds: int = MAX_CHUNK_SECONDS,
                          overlap_seconds: float = OVERLAP_SECONDS,
                          post_vocab_map: Dict[str,str] = VOCAB_MAP,
                          chunk_fallback_seconds: int = DEFAULT_CHUNK_SECONDS) -> Dict[str,Any]:
    """
    Convert audio -> VAD-based chunks (or fixed fallback) -> transcribe chunks -> stitch & merge
    Returns {"text": str, "segments": [ {"start","end","text"}, ... ] }
    """
    if not os.path.exists(audio_path):
        raise FileNotFoundError(audio_path)

    with tempfile.TemporaryDirectory(prefix="asr_tmp_") as tmpd:
        tmp_wav = os.path.join(tmpd, "conv.wav")
        ensure_wav_16k_mono(audio_path, tmp_wav)

        # VAD-based chunking
        voiced = get_voiced_regions(tmp_wav, aggressiveness=vad_aggressiveness)
        if not voiced:
            logger.info("VAD produced no regions — falling back to fixed chunking")
            fixed_chunks = split_wav_fixed(tmp_wav, max_seconds=chunk_fallback_seconds)
            chunk_bounds: List[Tuple[float,float]] = []
            offset = 0.0
            for ch in fixed_chunks:
                try:
                    dur = len(AudioSegment.from_wav(ch)) / 1000.0
                except Exception:
                    dur = float(chunk_fallback_seconds)
                chunk_bounds.append((offset, offset + dur))
                offset += dur
        else:
            chunk_bounds = make_chunks_from_voiced_regions(voiced, max_len=max_chunk_seconds, overlap=overlap_seconds)

        logger.info("Prepared %d chunk bounds", len(chunk_bounds))

        # load model
        backend = ASRBackend(model_name=model_name)

        # read full wav samples once
        data, sr = sf.read(tmp_wav)
        if data.ndim > 1:
            data = np.mean(data, axis=1)
        data = data.astype("float32")
        total_secs = len(data) / float(sr)

        all_segments: List[Dict[str,Any]] = []
        stitched_texts: List[str] = []

        for idx, (cstart, cend) in enumerate(chunk_bounds, start=1):
            s = max(0.0, float(cstart))
            e = min(total_secs, float(cend))
            if s >= e:
                continue
            sidx = int(round(s * sr))
            eidx = int(round(e * sr))
            chunk_np = data[sidx:eidx]
            logger.info("Transcribing chunk %d/%d: %.2f-%.2fs", idx, len(chunk_bounds), s, e)
            if chunk_np.size == 0:
                logger.warning("Empty chunk, skipping.")
                continue
            try:
                segs = backend.transcribe_chunk(chunk_np, sr, offset=s, language=language)
            except Exception as exc:
                logger.exception("Chunk transcription failed: %s; retrying via temp file", exc)
                import tempfile as _tf
                with _tf.NamedTemporaryFile(suffix=".wav", delete=True) as tf:
                    sf.write(tf.name, chunk_np, sr)
                    if backend.backend == "whisper":
                        res = backend.model.transcribe(tf.name, language=language)
                        segs = [{"start": float(s + seg["start"]), "end": float(s + seg["end"]), "text": seg["text"].strip()} for seg in res.get("segments", [])]
                    else:
                        segs = backend.transcribe_chunk(chunk_np, sr, offset=s, language=language)
            all_segments.extend(segs)
            stitched_texts.append(" ".join(seg["text"] for seg in segs if seg.get("text")).strip())

        # merge adjacent/near segments
        merged: List[Dict[str,Any]] = []
        for seg in sorted(all_segments, key=lambda x: x["start"]):
            if not merged:
                merged.append(dict(seg))
                continue
            prev = merged[-1]
            if seg["start"] <= prev["end"] + 0.25:
                prev["end"] = max(prev["end"], seg["end"])
                prev["text"] = (prev["text"] + " " + seg["text"]).strip()
            else:
                merged.append(dict(seg))

        stitched = " ".join(t for t in stitched_texts if t).strip()
        stitched = apply_vocab_map(stitched, post_vocab_map)
        for m in merged:
            m["text"] = apply_vocab_map(m.get("text", ""), post_vocab_map)

        return {"text": stitched, "segments": merged}

# Backwards-compat text-only wrapper
def transcribe_audio_file_textonly(*args, **kwargs) -> str:
    res = transcribe_audio_file(*args, **kwargs)
    if isinstance(res, dict):
        return res.get("text", "") or ""
    return str(res)

# -------------------------
# CLI
# -------------------------
def parse_args():
    p = argparse.ArgumentParser(description="ASR transcription (VAD-aware, faster-whisper/whisper fallback)")
    p.add_argument("audio", help="Path to audio file")
    p.add_argument("--model", default=DEFAULT_MODEL, help="Model name (tiny/base/small/medium/large)")
    p.add_argument("--language", default=None, help="Language code (e.g., en, hi) or None to auto-detect")
    p.add_argument("--vad-aggressiveness", type=int, default=2, choices=[0,1,2,3], help="webrtcvad aggressiveness")
    p.add_argument("--max-chunk-seconds", type=int, default=MAX_CHUNK_SECONDS, help="Max seconds for VAD chunk splitting")
    p.add_argument("--overlap-seconds", type=float, default=OVERLAP_SECONDS, help="Overlap seconds when splitting long regions")
    p.add_argument("--chunk-fallback-seconds", type=int, default=DEFAULT_CHUNK_SECONDS, help="Fixed-chunk fallback length")
    p.add_argument("--json-out", default=None, help="Save structured JSON (text + segments) to this path")
    p.add_argument("--save", default=None, help="Save stitched text to this path")
    p.add_argument("--text-only", action="store_true", help="Print only stitched text")
    p.add_argument("--verbose", action="store_true", help="Verbose logging")
    return p.parse_args()

def main():
    args = parse_args()
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    logger.info("Starting ASR; input=%s", args.audio)
    out = transcribe_audio_file(
        audio_path=args.audio,
        model_name=args.model,
        language=args.language,
        vad_aggressiveness=args.vad_aggressiveness,
        max_chunk_seconds=args.max_chunk_seconds,
        overlap_seconds=args.overlap_seconds,
        post_vocab_map=VOCAB_MAP,
        chunk_fallback_seconds=args.chunk_fallback_seconds,
    )
    if args.json_out:
        os.makedirs(os.path.dirname(args.json_out) or ".", exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(out, fh, ensure_ascii=False, indent=2)
        logger.info("Saved JSON to %s", args.json_out)
    if args.save:
        os.makedirs(os.path.dirname(args.save) or ".", exist_ok=True)
        with open(args.save, "w", encoding="utf-8") as fh:
            fh.write(out.get("text", ""))
        logger.info("Saved stitched text to %s", args.save)
    if args.text_only:
        print(out.get("text", ""))
    else:
        print(out.get("text", ""))

if __name__ == "__main__":
    main()
