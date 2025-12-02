#!/usr/bin/env python3
"""
Pipeline/pipeline.py

End-to-end clinical handover pipeline:

  1) ASR                   -> asr_output.json, asr.txt
  2) ML Segmentation       -> cases.json          (raw case chunks with timestamps)
  3) Clinical Postprocess  -> segment_structured.json
                             (name, age, sex, vitals, priority, tests, departments, ...)
  4) Summarization         -> summaries.json
                             (Case N: ... handover-style summaries)
  5) Final Join            -> pipeline_output.json / .csv / .xlsx

Typical usage (from repo root):

  python Pipeline/pipeline.py "uploads/patient sample 1.wav" \
      --out-dir pipeline_outputs

Inside Docker (image name: speech_to_cases):

  docker run --rm -it `
    -v "${PWD}:/app" `
    -w /app `
    speech_to_cases `
    python Pipeline/pipeline.py "uploads/patient sample 1.wav" --out-dir pipeline_outputs
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import sys

# --------------------------------------------------------------------
# Project root on sys.path
# --------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


# --------------------------------------------------------------------
# Safe imports from local modules
# --------------------------------------------------------------------
def _import_transcribe():
    """
    Import the production ASR entry point:
        from ASR.transcribe import transcribe_audio_file
    """
    try:
        mod = __import__("ASR.transcribe", fromlist=["*"])
    except Exception as e:
        raise ImportError("Failed to import ASR.transcribe: " + str(e))
    if hasattr(mod, "transcribe_audio_file"):
        return getattr(mod, "transcribe_audio_file")
    raise ImportError(
        "ASR.transcribe does not expose transcribe_audio_file(). "
        "Expected: from ASR.transcribe import transcribe_audio_file"
    )


def _import_segmenter():
    """
    Import the ML-first segmentation function:
        from Segment.segment_cases_ml import segment_transcript
    """
    try:
        mod = __import__("Segment.segment_cases_ml", fromlist=["*"])
    except Exception as e:
        raise ImportError("Failed to import Segment.segment_cases_ml: " + str(e))
    if hasattr(mod, "segment_transcript"):
        return getattr(mod, "segment_transcript")
    raise ImportError("segment_transcript not found in Segment.segment_cases_ml")


def _import_struct_postprocess():
    """
    Import clinical postprocessing helpers:
        from Segment.postprocess import postprocess_cases, write_structured_cases
    """
    try:
        mod = __import__("Segment.postprocess", fromlist=["*"])
    except Exception as e:
        raise ImportError("Failed to import Segment.postprocess: " + str(e))
    for name in ("postprocess_cases", "write_structured_cases"):
        if not hasattr(mod, name):
            raise ImportError(f"{name} not found in Segment.postprocess")
    return getattr(mod, "postprocess_cases"), getattr(mod, "write_structured_cases")


def _import_summarizer():
    """
    Import the clinical-aware summarizer:
        from Summary.summarize_cases import process_cases
    """
    try:
        mod = __import__("Summary.summarize_cases", fromlist=["*"])
    except Exception as e:
        raise ImportError("Failed to import Summary.summarize_cases: " + str(e))
    if hasattr(mod, "process_cases"):
        return getattr(mod, "process_cases")
    raise ImportError("process_cases not found in Summary.summarize_cases")


# --------------------------------------------------------------------
# Utility writers
# --------------------------------------------------------------------
def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    logger.info("Wrote JSON -> %s", path)


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for r in rows:
            row: Dict[str, Any] = {}
            for k in fieldnames:
                v = r.get(k, "")
                if isinstance(v, (dict, list)):
                    try:
                        row[k] = json.dumps(v, ensure_ascii=False)
                    except Exception:
                        row[k] = str(v)
                else:
                    row[k] = v
            writer.writerow(row)
    logger.info("Wrote CSV -> %s", path)


def write_xlsx(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    """
    Best-effort XLSX writer. Requires pandas.
    """
    try:
        import pandas as pd  # type: ignore
    except Exception as e:
        raise ImportError("pandas required for XLSX output") from e

    path.parent.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    for col in fieldnames:
        if col not in df.columns:
            df[col] = None
    df = df[list(fieldnames)]
    df.to_excel(path, index=False)
    logger.info("Wrote XLSX -> %s", path)


# --------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] [%(levelname)s] %(message)s",
)
logger = logging.getLogger("pipeline")


# --------------------------------------------------------------------
# Main pipeline
# --------------------------------------------------------------------
def run_pipeline(
    audio_path: str,
    out_dir: Optional[str] = None,
    *,
    embed_model: str = "all-MiniLM-L6-v2",
    min_segment_words: int = 35,
    summarizer_model: str = "google/flan-t5-base",
    enable_classification: bool = False,
) -> Dict[str, str]:
    """
    Run the full ASR → segmentation → clinical postprocess → summarization pipeline.

    Parameters
    ----------
    audio_path : str
        Path to input audio (absolute or relative to repo root).
    out_dir : str, optional
        Output directory. Defaults to "<repo_root>/pipeline_outputs".
    embed_model : str
        Sentence-transformers model name for ML segmentation.
    min_segment_words : int
        Minimum words per segment (fallback length-based splitter).
    summarizer_model : str
        HF model name for abstractive summarization (for unstructured cases).
        Structured clinical cases use rule-based summarization.
    enable_classification : bool
        If True, include legacy category/flags/risk_score from summarizer in final output.

    Returns
    -------
    Dict[str, str]
        Mapping of key output artifacts to their absolute paths.
    """
    # Resolve output root
    if out_dir:
        out_root = Path(out_dir)
    else:
        out_root = PROJECT_ROOT / "pipeline_outputs"
    out_root = out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    logger.info("Outputs will be written to: %s", out_root)

    # Resolve audio path
    audio_p = Path(audio_path)
    if not audio_p.is_absolute():
        audio_p = (PROJECT_ROOT / audio_p).resolve()
    if not audio_p.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_p}")

    # Deferred imports
    transcribe_fn = _import_transcribe()
    segment_fn = _import_segmenter()
    postprocess_cases_fn, write_structured_cases_fn = _import_struct_postprocess()
    summarize_cases_fn = _import_summarizer()

    # ----------------------------------------------------------------
    # 1) ASR
    # ----------------------------------------------------------------
    logger.info("Starting ASR for %s", audio_p)
    try:
        asr_result = transcribe_fn(str(audio_p))
    except Exception as e:
        logger.exception("ASR failed: %s", e)
        raise

    if not isinstance(asr_result, dict) or "text" not in asr_result:
        raise RuntimeError("ASR output must be a dict with 'text' and 'segments' keys.")

    full_text: str = asr_result.get("text", "") or ""
    logger.info("ASR complete: %d characters, %d segments", len(full_text), len(asr_result.get("segments", [])))

    # Write raw ASR artifacts
    asr_json_path = out_root / "asr_output.json"
    write_json(asr_json_path, asr_result)

    asr_txt_path = out_root / "asr.txt"
    asr_txt_path.write_text(full_text, encoding="utf-8")
    logger.info("Wrote transcript text -> %s", asr_txt_path)

    # ----------------------------------------------------------------
    # 2) Segmentation (ML-first)
    # ----------------------------------------------------------------
    logger.info("Running ML segmentation into patient cases.")
    try:
        seg_out = segment_fn(
            asr_result,
            embed_model=embed_model,
            min_segment_words=min_segment_words,
        )
    except Exception as e:
        logger.exception("Segmentation failed: %s", e)
        raise

    # Normalise to {"cases":[...]} shape on disk
    if isinstance(seg_out, dict) and "cases" in seg_out:
        raw_cases = seg_out["cases"]
    elif isinstance(seg_out, list):
        raw_cases = seg_out
    else:
        raw_cases = [seg_out]

    cases_list: List[Dict[str, Any]] = []
    for i, c in enumerate(raw_cases, start=1):
        if isinstance(c, dict):
            c = dict(c)  # shallow copy
            c.setdefault("case_index", i)
            c.setdefault("text", c.get("text", ""))
            cases_list.append(c)
        else:
            cases_list.append(
                {
                    "case_index": i,
                    "text": str(c),
                    "start_sent": None,
                    "end_sent": None,
                    "word_count": len(str(c).split()),
                    "start_time": None,
                    "end_time": None,
                }
            )

    cases_path = out_root / "cases.json"
    write_json(cases_path, {"cases": cases_list})
    logger.info("Segmentation produced %d cases -> %s", len(cases_list), cases_path)

    # ----------------------------------------------------------------
    # 3) Clinical postprocess -> structured cases
    # ----------------------------------------------------------------
    logger.info("Postprocessing cases into structured clinical fields.")
    # Only pass the plain case text into the clinical parser
    case_texts: List[str] = []
    for c in cases_list:
        if isinstance(c, dict):
            txt = c.get("text") or c.get("sentence") or ""
        else:
            txt = str(c)
        case_texts.append(str(txt))

    try:
        structured_cases = postprocess_cases_fn(case_texts, roster=None)
    except Exception as e:
        logger.exception("Clinical postprocessing failed: %s", e)
        raise

    struct_path = out_root / "segment_structured.json"
    write_structured_cases_fn(str(struct_path), structured_cases)
    logger.info("Wrote %d structured cases -> %s", len(structured_cases), struct_path)

    # ----------------------------------------------------------------
    # 4) Summarization (handover-style)
    # ----------------------------------------------------------------
    logger.info("Summarizing structured cases.")
    summaries_path = out_root / "summaries.json"
    try:
        summarize_cases_fn(
            input_path=str(struct_path),
            output_path=str(summaries_path),
            model_name=summarizer_model,
            max_len=None,
            classify=enable_classification,
        )
    except TypeError:
        # Backward-compat if summarize_cases.process_cases had slightly different signature
        summarize_cases_fn(str(struct_path), str(summaries_path), model_name=summarizer_model, max_len=None, classify=enable_classification)
    except Exception as e:
        logger.exception("Summarization failed: %s", e)
        raise

    logger.info("Summaries written -> %s", summaries_path)

    # Load summaries for final join
    with summaries_path.open("r", encoding="utf-8") as fh:
        summaries_data = json.load(fh)

    # Summarizer returns a list: [{case_index, text, summary, ...}, ...]
    if isinstance(summaries_data, dict) and "cases" in summaries_data:
        summaries = summaries_data["cases"]
    else:
        summaries = summaries_data

    summary_by_index: Dict[int, Dict[str, Any]] = {}
    for s in summaries:
        try:
            idx = int(s.get("case_index"))
        except Exception:
            continue
        summary_by_index[idx] = s

    # ----------------------------------------------------------------
    # 5) Final join -> pipeline_output.* (per-case row)
    # ----------------------------------------------------------------
    logger.info("Composing final pipeline_output artifacts.")
    with struct_path.open("r", encoding="utf-8") as fh:
        struct_data = json.load(fh)

    structured_cases_loaded = struct_data.get("cases", []) if isinstance(struct_data, dict) else struct_data

    pipeline_rows: List[Dict[str, Any]] = []
    for idx, case in enumerate(structured_cases_loaded, start=1):
        if not isinstance(case, dict):
            case = {"text_snippet": str(case)}

        s = summary_by_index.get(idx, {})  # may be empty if something went wrong

        vitals = case.get("vitals") or {}
        if not isinstance(vitals, dict):
            vitals = {}

        row: Dict[str, Any] = {
            "case_index": idx,
            "source_audio": audio_p.name,
            "text_snippet": case.get("text_snippet") or s.get("text") or "",
            "summary": s.get("summary", ""),

            "name": case.get("name"),
            "age": case.get("age"),
            "sex": case.get("sex"),
            "priority": case.get("priority"),
            "recommended_tests": case.get("recommended_tests") or [],
            "departments": case.get("departments") or [],
            "confidence": case.get("confidence"),

            # Flattened vitals
            "bp_systolic": vitals.get("bp_systolic"),
            "bp_diastolic": vitals.get("bp_diastolic"),
            "bp_raw": vitals.get("bp_raw"),
            "oxygen": vitals.get("oxygen"),
            "pulse": vitals.get("pulse"),
            "temp_c": vitals.get("temp_c"),
            "vitals": vitals,
        }

        if enable_classification:
            row["category"] = s.get("category")
            row["flags"] = s.get("flags")
            row["risk_score"] = s.get("risk_score")

        pipeline_rows.append(row)

    pipeline_json_path = out_root / "pipeline_output.json"
    write_json(pipeline_json_path, pipeline_rows)
    logger.info("Saved pipeline_output.json (%d rows) -> %s", len(pipeline_rows), pipeline_json_path)

    # CSV + XLSX
    csv_fields = [
        "case_index",
        "source_audio",
        "name",
        "age",
        "sex",
        "priority",
        "summary",
        "text_snippet",
        "bp_systolic",
        "bp_diastolic",
        "bp_raw",
        "oxygen",
        "pulse",
        "temp_c",
        "recommended_tests",
        "departments",
        "confidence",
    ]
    if enable_classification:
        csv_fields += ["category", "flags", "risk_score"]

    csv_path = out_root / "pipeline_output.csv"
    write_csv(csv_path, pipeline_rows, csv_fields)

    xlsx_path = out_root / "pipeline_output.xlsx"
    try:
        write_xlsx(xlsx_path, pipeline_rows, csv_fields)
    except ImportError:
        logger.info("pandas not installed; skipping XLSX output.")
    except Exception:
        logger.exception("Failed to write XLSX (non-fatal).")

    result = {
        "asr_json": str(asr_json_path),
        "asr_txt": str(asr_txt_path),
        "cases_json": str(cases_path),
        "segment_structured_json": str(struct_path),
        "summaries_json": str(summaries_path),
        "pipeline_json": str(pipeline_json_path),
        "pipeline_csv": str(csv_path),
        "pipeline_xlsx": str(xlsx_path) if xlsx_path.exists() else None,
    }
    return result


# --------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------
def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        prog="pipeline.py",
        description="Run clinical ASR -> segmentation -> handover summarization pipeline",
    )
    parser.add_argument("audio", help="Path to audio file (absolute or relative to repo root)")
    parser.add_argument(
        "--out-dir",
        default=str(PROJECT_ROOT / "pipeline_outputs"),
        help="Where to write outputs (default: ./pipeline_outputs)",
    )
    parser.add_argument(
        "--embed-model",
        default="all-MiniLM-L6-v2",
        help="Sentence-transformers model for segmentation (default: all-MiniLM-L6-v2)",
    )
    parser.add_argument(
        "--min-seg-words",
        type=int,
        default=35,
        help="Minimum words per ML/fallback segment (default: 35)",
    )
    parser.add_argument(
        "--summarizer-model",
        default="google/flan-t5-base",
        help="Summarization model for unstructured text (structured cases are rule-based).",
    )
    parser.add_argument(
        "--classify",
        action="store_true",
        help="Include legacy category/flags/risk_score in summaries and final output.",
    )

    args = parser.parse_args(argv)

    try:
        outputs = run_pipeline(
            audio_path=args.audio,
            out_dir=args.out_dir,
            embed_model=args.embed_model,
            min_segment_words=args.min_seg_words,
            summarizer_model=args.summarizer_model,
            enable_classification=args.classify,
        )
        for k, v in outputs.items():
            if v:
                print(f"{k}={v}")
    except Exception as e:
        logger.exception("Pipeline failed: %s", e)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
