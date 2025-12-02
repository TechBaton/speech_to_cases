# Segment/postprocess.py
"""
Production-ready postprocessing for segmented case texts.

API:
 - parse_case_text(text) -> Dict[str,Any]
 - normalize_case(case) -> Dict[str,Any]
 - enrich_case(case, roster=None) -> Dict[str,Any]
 - postprocess_cases(case_texts, roster=None) -> List[Dict]
 - write_structured_cases(path, structured_cases) -> None

Notes:
 - Designed to be conservative and auditable. Confidence is additive and capped at 1.0.
 - Fuzzy name matching uses difflib.get_close_matches (no external services).
"""

from __future__ import annotations
import re
import json
import logging
from typing import Dict, Any, List, Optional
from difflib import get_close_matches

logger = logging.getLogger("postprocess")
if not logger.handlers:
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] [%(levelname)s] %(message)s")

# -------------------------
# Regexes (cover many clinical phrasings)
# -------------------------
# Name patterns:
# - "The name is Mr Rajesh Kumar", "named Mrs. X", "this is John", "patient name is ..."
_NAME_RE = re.compile(r"\b(?:name is|named|this is|patient name is|patient's name is)\s+([A-Z][a-zA-Z\.\-'\s]{1,80})", re.I)
_NAME_RE_ALT = re.compile(r"\b(Mr|Mrs|Ms|Miss|Dr)\.?\s+([A-Z][a-zA-Z\.\-'\s]{1,80})", re.I)

# Age patterns:
_AGE_RE = re.compile(r"\b(age|aged)\s*(?:is|:)?\s*(\d{1,3})\b", re.I)
_AGE_RE_ALT = re.compile(r"\b(\d{1,2})\s*(?:years old|yo|y/o)\b", re.I)

# Blood pressure:
_BP_RE = re.compile(r"\b(?:blood pressure|bp)\s*(?:[:\-]|\s)?\s*(\d{2,3})\s*(?:/|over|o?v?)\s*(\d{2,3})\b", re.I)
_BP_RE_ALT = re.compile(r"\b(\d{2,3})\s*(?:over)\s*(\d{2,3})\b", re.I)

# Oxygen:
_OXY_RE = re.compile(r"\b(?:oxygen|o2|o2 saturation|oxygen saturation|sat)\b[^\d]*(\d{2,3})\s*%?", re.I)

# Pulse / HR:
_PULSE_RE = re.compile(r"\b(?:pulse|heart rate|hr)\b[^\d]*(\d{2,3})\b", re.I)

# Temperature (F or C)
_TEMP_F_RE = re.compile(r"(\d{2,3}\.?\d?)\s*(?:°?\s?f|fahrenheit)\b", re.I)
_TEMP_C_RE = re.compile(r"(\d{2,3}\.?\d?)\s*(?:°?\s?c|celsius)\b", re.I)

# Priority phrases
_PRIORITY_HIGH_RE = re.compile(r"\b(urgent|priority\s*high|priority:\s*high|immediate|priority high)\b", re.I)
_PRIORITY_MED_RE = re.compile(r"\b(priority\s*medium|priority:\s*medium|priority medium|priority moderate|priority: moderate)\b", re.I)
_PRIORITY_LOW_RE = re.compile(r"\b(priority\s*low|priority:\s*low|low priority)\b", re.I)

# Tests / imaging
_TESTS_RE = re.compile(r"\b(ecg|troponin|cbc|urine test|urine|blood culture|blood test|glucose)\b", re.I)
_IMAGING_RE = re.compile(r"\b(ct scan|ct|city scan|c t scan|scan of the head|x-?ray|xray|ultrasound|usg|ct head|chest x-?ray|chest xray)\b", re.I)

# Departments mapping heuristics
_DEPT_MAP = {
    "cardiology": [r"\bcardiology\b", r"\bcardiac\b", r"\becg\b", r"\btroponin\b"],
    "orthopedics": [r"\borthopedic\b", r"\borthopaedic\b", r"\bfracture\b", r"\bx-?ray\b", r"\bleft arm\b"],
    "pediatrics": [r"\bpediatric\b", r"\bbaby\b", r"\bchild\b", r"\bpaediatric\b"],
    "radiology": [r"\bradiology\b", r"\bct\b", r"\bx-?ray\b", r"\bscan\b", r"\bultrasound\b", r"\busg\b"],
    "general_med": [r"\bgeneral\b", r"\badmission\b", r"\bmedicine\b", r"\bacute\b"]
}

# Simple vocab map for common ASR misspellings (expandable)
VOCAB_MAP = {
    "carvedol": "carvedilol",
    "aspiriin": "aspirin",
    "city scan": "ct scan",
    "gal stones": "gallstones",
    "bp132 or 88": "132/88",
}

# -------------------------
# Helpers
# -------------------------
def _apply_vocab_map(text: str) -> str:
    out = text
    for wrong, right in VOCAB_MAP.items():
        out = re.sub(re.escape(wrong), right, out, flags=re.I)
    return out

def _first_cap(s: Optional[str]) -> Optional[str]:
    if not s:
        return s
    return s.strip().title()

# -------------------------
# Core parsing
# -------------------------
def parse_case_text(text: str) -> Dict[str, Any]:
    """
    Parse free-text case into structured dict.
    Returns fields: name, age, sex, vitals (bp_systolic, bp_diastolic, oxygen, pulse, temp_f/temp_c),
    priority, recommended_tests (list), departments (list), text_snippet, confidence (0..1).
    """
    t = (text or "").strip()
    t = _apply_vocab_map(t)
    out: Dict[str, Any] = {
        "text_snippet": t,
        "name": None,
        "age": None,
        "sex": None,
        "vitals": {},
        "priority": None,
        "recommended_tests": [],
        "departments": [],
        "confidence": 0.0,
    }

    # Name detection (try a few patterns)
    m = _NAME_RE.search(t)
    if m:
        candidate = m.group(1).strip()
        out["name"] = _first_cap(candidate)
        out["confidence"] += 0.2
    else:
        m2 = _NAME_RE_ALT.search(t)
        if m2:
            candidate = f"{m2.group(1)} {m2.group(2)}".strip()
            out["name"] = _first_cap(candidate)
            out["confidence"] += 0.18

    # Age detection
    m = _AGE_RE.search(t)
    if m:
        try:
            out["age"] = int(m.group(2))
            out["confidence"] += 0.08
        except Exception:
            pass
    else:
        m = _AGE_RE_ALT.search(t)
        if m:
            try:
                out["age"] = int(m.group(1))
                out["confidence"] += 0.06
            except Exception:
                pass

    # Sex / gender heuristics
    if re.search(r"\bbaby\b.*\b(male|female)\b", t, re.I):
        g = re.search(r"\bbaby\b.*\b(male|female)\b", t, re.I).group(1)
        out["sex"] = g.lower()
        out["confidence"] += 0.04
    else:
        if re.search(r"\bmr\b|\bmr\.", t, re.I):
            out["sex"] = "male"
            out["confidence"] += 0.03
        elif re.search(r"\bmiss\b|\bms\b|\bmrs\b", t, re.I):
            out["sex"] = "female"
            out["confidence"] += 0.03

    # BP detection
    m = _BP_RE.search(t)
    if m:
        try:
            s = int(m.group(1)); d = int(m.group(2))
            out["vitals"]["bp_systolic"] = s
            out["vitals"]["bp_diastolic"] = d
            out["vitals"]["bp_raw"] = f"{s}/{d}"
            out["confidence"] += 0.12
        except Exception:
            pass
    else:
        m = _BP_RE_ALT.search(t)
        if m:
            try:
                s = int(m.group(1)); d = int(m.group(2))
                out["vitals"]["bp_systolic"] = s
                out["vitals"]["bp_diastolic"] = d
                out["vitals"]["bp_raw"] = f"{s}/{d}"
                out["confidence"] += 0.08
            except Exception:
                pass

    # Oxygen
    m = _OXY_RE.search(t)
    if m:
        try:
            out["vitals"]["oxygen"] = int(m.group(1))
            out["confidence"] += 0.08
        except Exception:
            pass

    # Pulse
    m = _PULSE_RE.search(t)
    if m:
        try:
            out["vitals"]["pulse"] = int(m.group(1))
            out["confidence"] += 0.07
        except Exception:
            pass

    # Temperature
    m = _TEMP_F_RE.search(t)
    if m:
        try:
            out["vitals"]["temp_f"] = float(m.group(1))
            out["confidence"] += 0.06
        except Exception:
            pass
    else:
        m = _TEMP_C_RE.search(t)
        if m:
            try:
                out["vitals"]["temp_c"] = float(m.group(1))
                out["confidence"] += 0.06
            except Exception:
                pass

    # Priority
    if _PRIORITY_HIGH_RE.search(t):
        out["priority"] = "high"
        out["confidence"] += 0.05
    elif _PRIORITY_MED_RE.search(t):
        out["priority"] = "medium"
        out["confidence"] += 0.04
    elif _PRIORITY_LOW_RE.search(t):
        out["priority"] = "low"
        out["confidence"] += 0.03

    # Tests & imaging: collect unique items
    tests = set()
    for m in _TESTS_RE.finditer(t):
        tests.add(m.group(1).lower())
    for m in _IMAGING_RE.finditer(t):
        tests.add(m.group(0).lower())
    out["recommended_tests"] = sorted(list(tests))
    if tests:
        out["confidence"] += 0.05

    # Departments mapping heuristics
    depts = set()
    for dept, patterns in _DEPT_MAP.items():
        for patt in patterns:
            if re.search(patt, t, re.I):
                depts.add(dept)
                break
    out["departments"] = sorted(list(depts))
    if depts:
        out["confidence"] += 0.03

    # final confidence clamp
    out["confidence"] = round(min(1.0, out["confidence"]), 3)
    return out

# -------------------------
# Normalization / validation
# -------------------------
def normalize_case(case: Dict[str, Any]) -> Dict[str, Any]:
    vit = case.get("vitals", {})
    # convert temp_f -> temp_c (if present)
    if "temp_f" in vit and "temp_c" not in vit:
        try:
            tf = float(vit.pop("temp_f"))
            vit["temp_c"] = round((tf - 32.0) * 5.0 / 9.0, 1)
            case["vitals"] = vit
        except Exception:
            pass
    # sanitize blood pressure ordering
    try:
        if "bp_systolic" in vit and "bp_diastolic" in vit:
            if vit["bp_systolic"] < vit["bp_diastolic"]:
                # ASR may invert numbers; swap if clearly wrong
                vit["bp_systolic"], vit["bp_diastolic"] = vit["bp_diastolic"], vit["bp_systolic"]
            vit["bp_raw"] = f"{vit['bp_systolic']}/{vit['bp_diastolic']}"
            case["vitals"] = vit
    except Exception:
        pass

    # normalize name formatting
    if case.get("name"):
        case["name"] = case["name"].strip()
    return case

# -------------------------
# Enrichment (optional)
# -------------------------
def enrich_case(case: Dict[str, Any], roster: Optional[List[str]] = None) -> Dict[str, Any]:
    """Optionally fuzzy-match names against roster (list of canonical names)."""
    if roster and case.get("name"):
        try:
            matches = get_close_matches(case["name"], roster, n=1, cutoff=0.75)
            if matches:
                case["matched_name"] = matches[0]
                # small boost to confidence
                case["confidence"] = round(min(1.0, case.get("confidence", 0.0) + 0.03), 3)
        except Exception:
            pass
    return case

# -------------------------
# Batch pipeline
# -------------------------
def postprocess_cases(case_texts: List[str], roster: Optional[List[str]] = None) -> List[Dict[str, Any]]:
    out = []
    for txt in case_texts:
        try:
            parsed = parse_case_text(txt)
            normalized = normalize_case(parsed)
            enriched = enrich_case(normalized, roster=roster)
            out.append(enriched)
        except Exception as e:
            logger.exception("Failed to postprocess case text: %s", e)
            out.append({
                "text_snippet": txt,
                "name": None,
                "age": None,
                "sex": None,
                "vitals": {},
                "priority": None,
                "recommended_tests": [],
                "departments": [],
                "confidence": 0.0
            })
    return out

# -------------------------
# Safe writer
# -------------------------
def write_structured_cases(path: str, structured_cases: List[Dict[str, Any]]) -> None:
    try:
        with open(path, "w", encoding="utf-8") as fh:
            json.dump({"cases": structured_cases}, fh, ensure_ascii=False, indent=2)
        logger.info("Wrote structured cases to %s", path)
    except Exception as e:
        logger.exception("Failed to write structured cases to %s: %s", path, e)
