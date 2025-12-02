#!/usr/bin/env python3
"""
summarize_cases.py

Clinical-aware summarizer for segmented cases.

Behaviors:
- Input can be:
    * segment_structured.json  -> {"cases": [ {name, age, vitals, priority, ...}, ... ]}
    * cases.json               -> {"cases": [ "text", {...}, ... ]} or a simple list

- For *structured* clinical cases (with fields like name/age/vitals/priority),
  we build a concise rule-based summary without calling any LLM.

- For *unstructured* cases (plain text), we reuse the existing Option A flow:
    * HF summarization model if available (default: google/flan-t5-base)
    * Fallback to a simple heuristic (first sentence / first N words)

- `--classify` keeps the old fraud-style flags/risk logic for backwards
  compatibility; in the clinical pipeline you typically DO NOT pass this flag.

Output:
    summaries.json  -> [ {case_index, text, summary, ...}, ... ]
"""

from __future__ import annotations

import argparse
import json
import math
import re
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, Pipeline, pipeline

# Use the central cleaner (do not redefine locally)
try:
    from Summary.cleaner_patch import clean_text_for_model
except Exception:
    # Fallback: minimal local cleaner if import fails (very small)
    def clean_text_for_model(text: Any) -> str:
        if not text:
            return ""
        if isinstance(text, dict):
            for k in ("text", "transcript", "summary", "content", "text_snippet"):
                if k in text and isinstance(text[k], str):
                    return text[k].strip()
            # Join scalar string values
            parts: List[str] = []
            for v in text.values():
                if isinstance(v, str):
                    parts.append(v)
            return " ".join(parts).strip()
        if isinstance(text, (list, tuple)):
            return " ".join([clean_text_for_model(x) for x in text]).strip()
        return str(text).strip()


# ------------------- Heuristics for classification (optional / legacy) -------------------
# NOTE: This section is kept for backwards compatibility with earlier fraud/risk experiments.
# For your clinical handover pipeline, you typically will NOT use the --classify flag.

CATEGORY_KEYWORDS: Dict[str, List[str]] = {
    "Remote Access Attempt": [
        "anydesk",
        "teamviewer",
        "remote",
        "access code",
        "access id",
        "give me the numbers",
    ],
    "App Install / Payment App": [
        "install",
        "download",
        "app",
        "cash app",
        "payment app",
        "qr code",
        "scan qr",
    ],
    "Verification / Identity": [
        "verify",
        "verification",
        "manager",
        "confirm your",
        "identity",
        "id",
    ],
    "Payment / Withdrawal Request": [
        "withdraw",
        "withdrawal",
        "transfer",
        "bank",
        "refund",
    ],
    "Support / Legit Help": [
        "support",
        "help",
        "customer service",
        "finance department",
    ],
}

FLAG_KEYWORDS: Dict[str, List[str]] = {
    "remote_access": [
        "anydesk",
        "teamviewer",
        "remote",
        "give me the numbers",
        "access code",
        "control your",
    ],
    "requests_codes": [
        r"\b\d{3,}\b",
        "access code",
        "code",
        "pin",
    ],
    "app_install": [
        "download",
        "install",
        "get the app",
    ],
    "qr_scan": [
        "qr",
        "scan",
    ],
    "payment_request": [
        "withdraw",
        "transfer",
        "send money",
        "refund",
    ],
    "urgency": [
        "now",
        "immediately",
        "quick",
    ],
}


def detect_flags_and_category(text: str) -> Dict[str, Any]:
    """
    Legacy fraud-oriented classification. Left intact so that passing
    --classify still produces category/flags/risk_score for older workflows.

    In the clinical pipeline, you normally call summarize_cases.py WITHOUT
    --classify, so this is not used.
    """
    lower = (text or "").lower()
    flags: Dict[str, bool] = {}
    score = 0.0

    for flag, kws in FLAG_KEYWORDS.items():
        found = any(
            (re.search(kw, lower) if kw.startswith("\\") else kw in lower) for kw in kws
        )
        flags[flag] = bool(found)

    # Category scoring
    cat_scores: Dict[str, int] = {
        cat: sum(1 for kw in kws if kw in lower)
        for cat, kws in CATEGORY_KEYWORDS.items()
    }
    best_cat = max(cat_scores, key=lambda k: cat_scores[k])
    category = best_cat if cat_scores[best_cat] > 0 else "Other"

    if flags.get("remote_access"):
        score += 35
    if flags.get("app_install"):
        score += 20
    if flags.get("requests_codes"):
        score += 20
    if flags.get("payment_request"):
        score += 15
    if flags.get("qr_scan"):
        score += 10
    if flags.get("urgency"):
        score += 8
    if flags.get("remote_access") and "support" in lower:
        score += 5

    risk_score = int(min(100, math.floor(score)))
    return {"category": category, "flags": flags, "risk_score": risk_score}


# ------------------- Summarization helpers -------------------


def compute_safe_max_length(
    text: str,
    model_name: str = "sshleifer/distilbart-cnn-12-6",
    requested_max: Optional[int] = None,
) -> int:
    """
    Heuristic to pick a safe max_length for the summarization call.
    If tokenizer can't be loaded, fallback to a heuristic based on token count estimate.
    """
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)
        enc = tokenizer(text, truncation=False)
        input_len = len(enc["input_ids"])
    except Exception:
        input_len = max(50, len(text.split()))

    # Suggest approx 40-50% of input tokens, bounded
    suggested = max(20, int(input_len * 0.45))
    if requested_max is not None:
        return min(requested_max, max(20, suggested))
    return min(200, suggested)


def make_summarizer(model_name: str) -> Pipeline:
    """
    Create a transformers pipeline for summarization.
    Returns the pipeline object or raises an error.
    """
    # Choose device: GPU index 0 if CUDA available else CPU (-1)
    device = 0 if torch.cuda.is_available() else -1

    # Try to instantiate model/pipeline defensively
    try:
        summarizer = pipeline("summarization", model=model_name, device=device)
        return summarizer
    except Exception:
        try:
            tok = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
            summarizer = pipeline(
                "summarization", model=model, tokenizer=tok, device=device
            )
            return summarizer
        except Exception as e2:
            raise RuntimeError(
                f"Failed to create summarizer pipeline for model '{model_name}': {e2}"
            ) from e2


def abstractive_summary(
    summarizer: Pipeline, text: str, requested_max: Optional[int] = None
) -> str:
    """
    Use the pipeline to produce an abstractive summary for a chunk of text.
    If the model fails, fallback to a simple lead-truncate heuristic.
    """
    # Compute safe max length tokens for the model
    try:
        model_name = getattr(summarizer.model, "name_or_path", None) or getattr(
            getattr(summarizer, "model", None), "config", {}
        ).get("name_or_path", "model")
    except Exception:
        model_name = "model"

    safe_max = compute_safe_max_length(
        text, model_name=model_name, requested_max=requested_max
    )

    # Transformers pipeline can choke on extremely long strings — chunk if needed
    chunk = text if len(text) < 5000 else text[:5000]
    try:
        out = summarizer(chunk, max_length=safe_max, min_length=8, do_sample=False)
        if isinstance(out, list) and out:
            summary_text = out[0].get("summary_text", out[0].get("generated_text", "")) or ""
        else:
            summary_text = ""
    except Exception:
        summary_text = " ".join(chunk.split()[:40]) + (
            "..." if len(chunk.split()) > 40 else ""
        )

    summary_text = re.sub(r"\s+", " ", summary_text).strip()
    return summary_text


def _heuristic_short_summary(text: str, max_words: int = 25) -> str:
    """
    Simple fallback that picks first sentence or first N words.
    """
    if not text:
        return ""
    parts = re.split(r"(?<=[\.\?\!])\s+|\n+", text)
    if parts and parts[0].strip() and len(parts[0].split()) <= max_words:
        return parts[0].strip()
    tokens = text.split()
    return (" ".join(tokens[:max_words]) + ".").strip()


# ------------------- Clinical structured summarization -------------------


def _build_clinical_summary_from_structured(
    case: Dict[str, Any], index: Optional[int] = None
) -> str:
    """
    Build a concise, human-readable clinical summary from a structured case
    as produced by Segment/postprocess.py.

    Hospital handover style (SBAR-ish):

      Case N: [Name], [age]-year-old [sex]. Presenting with [reason].
      Vitals: [...]. Priority: [...]. Plan: [...]. Destination: [...].

    Expected keys (optional):
      - name, age, sex
      - vitals: {bp_systolic, bp_diastolic, oxygen, pulse, temp_c}
      - priority: "high"|"medium"|"low"|None
      - recommended_tests: list[str]
      - departments: list[str]
      - text_snippet: original free text for this case
    """
    snippet = (case.get("text_snippet") or "").strip()
    lower_snip = snippet.lower()

    # ---------- Special handling for intro / meta case (usually case 1) ----------
    # We treat an "intro" as something that sounds like a handover preamble
    # rather than a specific patient.
    intro_patterns = [
        r"\bhand ?over\b",
        r"\bhand\-?over\b",
        r"incoming patients",
        r"today['’]s incoming patients",
        r"today['’]s patients",
        r"\bquick handover\b",
        r"\bcentral patient coordination desk\b",
        r"\bi['’]ll go over the details one by one\b",
    ]
    is_intro = bool(
        snippet
        and index == 1
        and any(re.search(p, lower_snip, flags=re.I) for p in intro_patterns)
    )
    if is_intro:
        intro = _heuristic_short_summary(snippet, max_words=25)
        return f"Case 1: Handover introduction – {intro}"

    # ---------- Pull structured fields ----------
    name = (case.get("name") or "").strip()
    # Clean up any trailing "age 32", "Age, 32", "aged 58", etc. that leaked into the name
    if name:
        # Drop everything from the word "age"/"aged" onwards
        name = re.sub(r"\b(age|aged)\b.*$", "", name, flags=re.I)
        # Collapse extra spaces/commas
        name = re.sub(r"\s{2,}", " ", name).strip(" ,.")

    age = case.get("age")
    sex = (case.get("sex") or "").lower().strip() if case.get("sex") else None
    priority = (case.get("priority") or "").lower().strip() if case.get("priority") else None

    vit = case.get("vitals", {}) or {}
    bp_sys = vit.get("bp_systolic")
    bp_dia = vit.get("bp_diastolic")
    oxy = vit.get("oxygen")
    pulse = vit.get("pulse")
    temp_c = vit.get("temp_c")

    tests = case.get("recommended_tests") or []
    depts = case.get("departments") or []

    has_struct = any(
        [
            bool(name),
            age is not None,
            bool(sex),
            bool(vit),
            bool(priority),
            bool(tests),
            bool(depts),
        ]
    )

    # If this is case 1 but we *still* have no real structured info, treat as generic intro.
    if index == 1 and not has_struct:
        if snippet:
            intro = _heuristic_short_summary(snippet, max_words=25)
            return f"Case 1: Handover introduction – {intro}"
        return "Case 1: Handover introduction summarizing the incoming patient cases."

    # ---------- Demographics (Name, age, sex) ----------
    demographics_bits: List[str] = []
    if name:
        demographics_bits.append(name)

    age_sex_frag: Optional[str] = None
    if age is not None and sex:
        age_sex_frag = f"{age}-year-old {sex}"
    elif age is not None:
        age_sex_frag = f"{age}-year-old"
    elif sex:
        age_sex_frag = sex

    if age_sex_frag:
        demographics_bits.append(age_sex_frag)

    demographics_str = ", ".join(demographics_bits) if demographics_bits else ""

    # ---------- Chief complaint / reason ----------
    chief: Optional[str] = None
    if snippet:
        patterns = [
            r"\b(admitted for|coming in for|coming in after|complains of|complaining of)\s+([^\.]+)",
            r"\bprimary concerns include\s+([^\.]+)",
            r"\breports\s+([^\.]+)",
        ]
        for patt in patterns:
            m = re.search(patt, lower_snip, flags=re.I)
            if m:
                # For the first pattern we want group(2), others group(1)
                chief = m.group(2 if patt.startswith(r"\b(admitted") else 1).strip(" .")
                break

    # ---------- Vitals ----------
    vitals_bits: List[str] = []
    if bp_sys is not None and bp_dia is not None:
        vitals_bits.append(f"BP {bp_sys}/{bp_dia}")
    if oxy is not None:
        vitals_bits.append(f"SpO₂ {oxy}%")
    if pulse is not None:
        vitals_bits.append(f"HR {pulse}")
    if temp_c is not None:
        vitals_bits.append(f"T {temp_c}°C")

    vitals_str = ", ".join(vitals_bits) if vitals_bits else ""

    # ---------- Plan / tests ----------
    plan_str = ""
    if tests:
        unique_tests = sorted(set(tests))
        plan_str = ", ".join(unique_tests)

    # ---------- Departments / destination ----------
    destination_str = ""
    if depts:
        destination_str = ", ".join(sorted(set(depts)))

    # ---------- Assemble final summary in a hospital-handover style ----------
    sentences: List[str] = []

    # Lead line with case + demographics
    if index is not None and index >= 1:
        if demographics_str:
            sentences.append(f"Case {index}: {demographics_str}.")
        else:
            sentences.append(f"Case {index}: Patient summary.")
    else:
        if demographics_str:
            sentences.append(f"{demographics_str}.")
        elif snippet:
            sentences.append(_heuristic_short_summary(snippet, max_words=25))

    # Reason / chief complaint
    if chief:
        sentences.append(f"Presenting with {chief}.")
    elif snippet:
        sentences.append(_heuristic_short_summary(snippet, max_words=20))

    # Vitals
    if vitals_str:
        sentences.append(f"Vitals: {vitals_str}.")

    # Priority
    if priority:
        sentences.append(f"Priority: {priority}.")

    # Plan
    if plan_str:
        sentences.append(f"Plan: {plan_str}.")

    # Destination / departments
    if destination_str:
        sentences.append(f"Destination: {destination_str}.")

    # If nothing meaningful, fall back to snippet
    if not sentences:
        if snippet:
            return _heuristic_short_summary(snippet, max_words=30)
        return ""

    summary = " ".join(s.strip() for s in sentences if s and s.strip())
    return summary.strip()


def _looks_like_structured_case(c: Any) -> bool:
    """
    Decide whether this entry is a structured case from Segment/postprocess.py.
    """
    if not isinstance(c, dict):
        return False
    if "text_snippet" in c:
        # Strong hint it's from postprocess.py
        return True
    # Some minimal heuristic: presence of typical clinical keys
    fields = {"name", "age", "vitals", "priority", "recommended_tests", "departments"}
    return any(k in c for k in fields)


# ------------------- Orchestration -------------------


def _normalize_cases_input(data: Any) -> List[Any]:
    """
    Accept multiple shapes:
      - {"cases": [...]}
      - list of strings
      - list of dicts with 'text' or 'text_snippet', or raw strings

    Returns list of raw case entries (as they appeared).
    """
    if isinstance(data, dict):
        if "cases" in data and isinstance(data["cases"], list):
            return data["cases"]
        return [data]
    if isinstance(data, list):
        return data
    raise ValueError(
        "Unsupported input data shape for cases; expected list or {'cases': [...] }."
    )


def process_cases(
    input_path: str,
    output_path: str,
    model_name: str = "google/flan-t5-base",
    max_len: Optional[int] = None,
    classify: bool = False,
) -> None:
    """
    Entry point used by pipeline.py — compatible signature.

    In clinical mode you will usually call:
        python Summary/summarize_cases.py pipeline_outputs/segment_structured.json \
            --out pipeline_outputs/summaries.json

    This function detects structured clinical cases automatically and uses
    the template-based summarizer for them. For plain text cases it falls
    back to the LLM + heuristic path.
    """
    with open(input_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)

    raw_cases = _normalize_cases_input(data)
    print(f"[+] Loaded {len(raw_cases)} cases from {input_path}")

    # Instantiate summarizer (only needed for unstructured text cases)
    summarizer: Optional[Pipeline] = None
    if raw_cases and any(not _looks_like_structured_case(c) for c in raw_cases):
        try:
            summarizer = make_summarizer(model_name)
        except Exception as e:
            print(
                f"[!] Warning: failed to load summarizer model '{model_name}': "
                f"{e}. Falling back to heuristic summarizer."
            )
            summarizer = None

    results: List[Dict[str, Any]] = []

    for i, raw_case in enumerate(raw_cases, start=1):
        # Decide if this is a structured clinical case or plain text
        is_structured = _looks_like_structured_case(raw_case)

        if is_structured and isinstance(raw_case, dict):
            # Structured clinical summary path
            raw_text = (
                raw_case.get("text_snippet")
                or raw_case.get("text")
                or clean_text_for_model(raw_case)
            )
            summary = _build_clinical_summary_from_structured(raw_case, index=i)
            if not summary:
                # Fallback if we couldn't build a nice structured summary
                summary = _heuristic_short_summary(raw_text, max_words=30)
            # Classification: either legacy fraud mode or simple noop
            meta = (
                detect_flags_and_category(raw_text)
                if classify
                else {"category": None, "flags": {}, "risk_score": 0}
            )
        else:
            # Unstructured text path (Option A)
            if isinstance(raw_case, str):
                raw_text = raw_case
            elif isinstance(raw_case, dict):
                raw_text = raw_case.get("text") or clean_text_for_model(raw_case)
            else:
                raw_text = clean_text_for_model(raw_case)

            text = clean_text_for_model(raw_text)
            if not text:
                summary = ""
                meta = {"category": "Empty", "flags": {}, "risk_score": 0}
            else:
                if len(text.split()) < 12:
                    summary = text
                else:
                    if summarizer is not None:
                        try:
                            summary = abstractive_summary(
                                summarizer, text, requested_max=max_len
                            )
                            if not summary:
                                summary = _heuristic_short_summary(
                                    text, max_words=25
                                )
                        except Exception:
                            summary = _heuristic_short_summary(text, max_words=25)
                    else:
                        summary = _heuristic_short_summary(text, max_words=25)
                meta = (
                    detect_flags_and_category(text)
                    if classify
                    else {"category": None, "flags": {}, "risk_score": 0}
                )

        entry: Dict[str, Any] = {
            "case_index": i,
            "text": raw_text,
            "summary": summary,
        }
        if classify:
            entry.update(
                {
                    "category": meta["category"],
                    "flags": meta["flags"],
                    "risk_score": meta["risk_score"],
                }
            )

        results.append(entry)
        print(f"  - case {i}: summary_length={len(summary.split())}, classified={classify}")

    # Write output JSON
    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(results, fh, ensure_ascii=False, indent=2)
    print(f"[+] Wrote {len(results)} entries to {output_path}")


# ------------------- CLI -------------------


def cli() -> None:
    p = argparse.ArgumentParser(
        description=(
            "Summarize cases. Automatically uses structured clinical summaries "
            "when given segment_structured.json; falls back to model/heuristic "
            "for plain text. Add --classify to include legacy category/flags/risk."
        )
    )
    p.add_argument(
        "cases_file", help="Path to cases.json or segment_structured.json"
    )
    p.add_argument(
        "--out",
        default="summaries.json",
        help="Output file (default summaries.json)",
    )
    p.add_argument(
        "--model",
        default="google/flan-t5-base",
        help="Summarization model (default google/flan-t5-base)",
    )
    p.add_argument(
        "--max_len",
        type=int,
        default=None,
        help="Optional max length for summaries (tokens)",
    )
    p.add_argument(
        "--classify",
        action="store_true",
        help="Include category/flags/risk in output (optional / legacy)",
    )
    args = p.parse_args()

    process_cases(
        args.cases_file,
        args.out,
        model_name=args.model,
        max_len=args.max_len,
        classify=args.classify,
    )


if __name__ == "__main__":
    cli()
