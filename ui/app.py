#!/usr/bin/env python3
"""
Streamlit front-end for the Speech→Cases pipeline.

Features added / fixed:
 - Robust session_state usage (persists df, audio path, pipeline output)
 - Option to run pipeline via Docker (default) OR run local python pipeline script (dev)
 - Play uploaded audio in-browser
 - Prev / Next buttons for quick case navigation (dialog-like switching)
 - Select case by dropdown or numeric input
 - Download buttons for JSON / CSV outputs
 - Resilient loading of pipeline_output.json + fallback keys (summary_clean / summary)
 - Better error messages and logging shown to the user
"""
from __future__ import annotations
import json
import subprocess
from pathlib import Path
import shutil
import sys
import tempfile
import os
import logging
from typing import Optional

import pandas as pd
import streamlit as st

# ========== CONFIG (EDIT IF NEEDED) ====================
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_HF_CACHE_DIR = r"C:\Users\isode\hf_cache"
DOCKER_IMAGE = "whisper-pipeline"
PIPELINE_SCRIPT = "Pipeline/pipeline.py"  # relative to PROJECT_ROOT
UPLOADS_DIR = PROJECT_ROOT / "uploads"
PIPELINE_OUTPUT_PATH = PROJECT_ROOT / "pipeline_output.json"
# =======================================================

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s %(message)s")
logger = logging.getLogger("app")

def ensure_uploads_dir() -> None:
    UPLOADS_DIR.mkdir(parents=True, exist_ok=True)

def _abs_path_for_docker(host_path: Path) -> str:
    """
    Return an absolute path suitable for Docker - make best effort for Windows.
    On Windows Docker Desktop accepts normal Windows paths, but escaping colon when building
    the -v argument as a single string prevents shell interpretation issues.
    """
    p = str(host_path.resolve())
    # On Windows, docker on some setups prefers /c/...; we keep host path but return as-is.
    return p

def _check_docker_available() -> bool:
    return shutil.which("docker") is not None

def run_docker_pipeline(relative_audio_path: str, cache_dir: str) -> Path:
    """
    Run pipeline inside Docker. Returns path to pipeline_output.json.
    Raises RuntimeError on failure.
    """
    if not _check_docker_available():
        raise RuntimeError("Docker executable not found on PATH. Install Docker or choose 'Local Python (dev)' run method.")

    # remove old output if present
    if PIPELINE_OUTPUT_PATH.exists():
        try:
            PIPELINE_OUTPUT_PATH.unlink()
        except Exception:
            logger.debug("Could not delete old pipeline output, continuing.")

    project_vol = f"{_abs_path_for_docker(PROJECT_ROOT)}:/app"
    cache_host = Path(cache_dir).expanduser().resolve()
    cache_host.mkdir(parents=True, exist_ok=True)
    cache_vol = f"{_abs_path_for_docker(cache_host)}:/root/.cache/huggingface"

    cmd = [
        "docker",
        "run",
        "--rm",
        "-v",
        project_vol,
        "-v",
        cache_vol,
        DOCKER_IMAGE,
        "python",
        PIPELINE_SCRIPT,
        relative_audio_path,
    ]

    logger.info("Running docker command: %s", " ".join(cmd))
    completed = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    if completed.returncode != 0:
        logger.error("Docker pipeline failed. stdout=%s\nstderr=%s", completed.stdout, completed.stderr)
        raise RuntimeError(
            f"Docker pipeline failed (rc={completed.returncode}).\n\nSTDOUT:\n{completed.stdout}\n\nSTDERR:\n{completed.stderr}"
        )

    if not PIPELINE_OUTPUT_PATH.exists():
        raise FileNotFoundError(f"Pipeline completed but {PIPELINE_OUTPUT_PATH} not found.")

    return PIPELINE_OUTPUT_PATH

def run_local_pipeline(relative_audio_path: str) -> Path:
    """
    Run pipeline locally by invoking python Pipeline/pipeline.py
    Useful during dev when Docker isn't available.
    """
    if not (PROJECT_ROOT / PIPELINE_SCRIPT).exists():
        raise FileNotFoundError(f"Local pipeline script not found: {PIPELINE_SCRIPT}")

    # remove old output
    if PIPELINE_OUTPUT_PATH.exists():
        try:
            PIPELINE_OUTPUT_PATH.unlink()
        except Exception:
            logger.debug("Could not delete old pipeline output, continuing.")

    cmd = [sys.executable, str(PROJECT_ROOT / PIPELINE_SCRIPT), relative_audio_path]
    logger.info("Running local pipeline: %s", " ".join(cmd))
    completed = subprocess.run(cmd, cwd=PROJECT_ROOT, capture_output=True, text=True)
    if completed.returncode != 0:
        logger.error("Local pipeline failed. stdout=%s\nstderr=%s", completed.stdout, completed.stderr)
        raise RuntimeError(f"Local pipeline failed.\n\nSTDOUT:\n{completed.stdout}\n\nSTDERR:\n{completed.stderr}")

    if not PIPELINE_OUTPUT_PATH.exists():
        raise FileNotFoundError(f"Local pipeline completed but {PIPELINE_OUTPUT_PATH} not found.")

    return PIPELINE_OUTPUT_PATH

def load_pipeline_output(path: Path) -> pd.DataFrame:
    """Load pipeline_output.json into a DataFrame and normalize columns."""
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if isinstance(data, dict) and "cases" in data and isinstance(data["cases"], list):
        data = data["cases"]

    if not isinstance(data, list):
        raise ValueError("pipeline_output.json must be a list of objects (or {'cases':[...]}).")

    df = pd.DataFrame(data)

    # Ensure expected columns exist and prefer cleaned summary if present
    if "summary_clean" in df.columns:
        df["summary_display"] = df["summary_clean"].fillna("")
    else:
        df["summary_display"] = df.get("summary", "").fillna("")

    if "text_clean" in df.columns:
        df["text_display"] = df["text_clean"].fillna("")
    else:
        df["text_display"] = df.get("text", df.get("text", "")).fillna("")

    # Ensure case_index exists and is numeric
    if "case_index" not in df.columns:
        df["case_index"] = range(1, len(df) + 1)
    # coerce to numeric and fill missing with forward fill then ints
    df["case_index"] = pd.to_numeric(df["case_index"], errors="coerce")
    if df["case_index"].isna().any():
        df["case_index"] = df["case_index"].fillna(method="ffill").fillna(1)
    df["case_index"] = df["case_index"].astype(int)

    df = df.sort_values("case_index").reset_index(drop=True)
    return df

def save_uploaded_file(uploaded, dest_dir: Path) -> Path:
    """Save Streamlit uploaded file to uploads directory and return path."""
    sanitized = Path(uploaded.name).name  # basic sanitization
    dest = dest_dir / sanitized
    with dest.open("wb") as f:
        f.write(uploaded.getbuffer())
    return dest

# -----------------------------
# Streamlit App
# -----------------------------
def main():
    st.set_page_config(page_title="Speech-to-Cases Dashboard", layout="wide")
    st.title("📊 Speech-to-Cases Dashboard")
    st.caption("Upload a call recording, run the pipeline (Docker or local), and inspect segments + summaries.")

    # Initialize session state
    if "df" not in st.session_state:
        st.session_state["df"] = None
    if "audio_path" not in st.session_state:
        st.session_state["audio_path"] = None
    if "pipeline_output_path" not in st.session_state:
        st.session_state["pipeline_output_path"] = None
    if "selected_case" not in st.session_state:
        st.session_state["selected_case"] = 1
    if "hf_cache_path" not in st.session_state:
        st.session_state["hf_cache_path"] = DEFAULT_HF_CACHE_DIR

    # Sidebar controls
    with st.sidebar:
        st.header("Controls")

        uploaded_file = st.file_uploader("Upload audio (.wav, .mp3, .m4a, .ogg)", type=["wav", "mp3", "m4a", "ogg"])
        st.markdown("---")
        st.markdown("**Run method**")
        run_method = st.radio("Choose how to run the pipeline", ("Docker (recommended)", "Local Python (dev)"), index=0)
        st.markdown("---")
        hf_cache = st.text_input("HF cache path (host)", value=st.session_state.get("hf_cache_path", DEFAULT_HF_CACHE_DIR), key="hf_cache_path")
        st.markdown("---")
        run_button = st.button("▶ Run pipeline")
        st.button("🔁 Reload last output", on_click=reload_pipeline_output)

    ensure_uploads_dir()

    # If a file uploaded, show audio preview and save to uploads
    if uploaded_file is not None:
        try:
            audio_saved = save_uploaded_file(uploaded_file, UPLOADS_DIR)
            st.session_state["audio_path"] = audio_saved
            st.info(f"Saved uploaded audio to {audio_saved}")
            # make playable (always read bytes from file to be consistent)
            try:
                with audio_saved.open("rb") as fh:
                    audio_bytes = fh.read()
                st.audio(audio_bytes)
            except Exception as e:
                st.warning(f"Couldn't render audio preview: {e}")
        except Exception as e:
            st.error(f"Failed saving uploaded file: {e}")
            return

    # Run the pipeline when button clicked
    if run_button:
        if st.session_state["audio_path"] is None:
            st.error("Please upload an audio file first.")
            return

        audio_path: Path = st.session_state["audio_path"]
        # compute relative path from PROJECT_ROOT for pipeline
        try:
            relative_audio_path = audio_path.relative_to(PROJECT_ROOT).as_posix()
            tmp_copied = False
        except Exception:
            # if uploads dir is not inside PROJECT_ROOT, copy temporarily
            tmp_dest = PROJECT_ROOT / "uploads" / audio_path.name
            try:
                shutil.copyfile(audio_path, tmp_dest)
                relative_audio_path = tmp_dest.relative_to(PROJECT_ROOT).as_posix()
                tmp_copied = True
            except Exception as e:
                st.error(f"Failed to copy audio into project uploads: {e}")
                return

        # run
        with st.spinner("Running pipeline (ASR → segmentation → summarization)..."):
            try:
                cache_dir = Path(st.session_state.get("hf_cache_path") or hf_cache or DEFAULT_HF_CACHE_DIR).expanduser().resolve()
                cache_dir.mkdir(parents=True, exist_ok=True)
                if run_method.startswith("Docker"):
                    out_path = run_docker_pipeline(relative_audio_path, str(cache_dir))
                else:
                    out_path = run_local_pipeline(relative_audio_path)
                st.success("Pipeline finished successfully.")
                st.session_state["pipeline_output_path"] = out_path
            except Exception as e:
                # show error and the logs if available
                st.error(f"Pipeline run failed: {e}")
                logger.exception("Pipeline execution error")
                st.session_state["pipeline_output_path"] = None
                return
            finally:
                # cleanup tmp copy if we created it
                if 'tmp_copied' in locals() and tmp_copied:
                    try:
                        tmp_dest.unlink()
                    except Exception:
                        pass

        # load df
        try:
            df = load_pipeline_output(st.session_state["pipeline_output_path"])
            st.session_state["df"] = df
            # set selected case to first
            if not df.empty:
                st.session_state["selected_case"] = int(df.iloc[0]["case_index"])
        except Exception as e:
            st.error(f"Failed to load pipeline output: {e}")
            logger.exception("Failed to load pipeline output")
            return

    # If state has df, show results
    if st.session_state["df"] is not None:
        show_results(st.session_state["df"])
    else:
        st.info("No processed results yet. Upload audio and run the pipeline.")


def reload_pipeline_output():
    """Attempt to reload existing pipeline_output.json into session_state."""
    if not PIPELINE_OUTPUT_PATH.exists():
        st.error(f"No pipeline output found at {PIPELINE_OUTPUT_PATH}")
        return
    try:
        df = load_pipeline_output(PIPELINE_OUTPUT_PATH)
        st.session_state["df"] = df
        st.session_state["pipeline_output_path"] = PIPELINE_OUTPUT_PATH
        if not df.empty:
            st.session_state["selected_case"] = int(df.iloc[0]["case_index"])
        st.success("Reloaded pipeline_output.json")
    except Exception as e:
        st.error(f"Failed to reload pipeline_output.json: {e}")
        logger.exception("reload_pipeline_output failed")


def show_results(df: pd.DataFrame) -> None:
    st.subheader("Segments overview")

    # search box
    query = st.text_input("Search (text/summary)", value="", placeholder="e.g. withdrawal, verification, payment...", key="search_query2")

    # filtering
    filtered = df.copy()
    if query:
        mask = (
            df["text_display"].str.contains(query, case=False, na=False)
            | df["summary_display"].str.contains(query, case=False, na=False)
        )
        filtered = df[mask].reset_index(drop=True)

    st.write(f"Showing {len(filtered)} of {len(df)} segments")

    # show table of case_index + summary
    st.dataframe(filtered[["case_index", "summary_display"]].rename(columns={"summary_display": "summary"}), use_container_width=True, height=220)

    st.subheader("Segment details")

    if filtered.empty:
        st.info("No segments match the current search.")
        return

    # navigation controls: Prev / Next / dropdown / numeric input
    cols = st.columns([1, 1, 2, 2, 2])
    with cols[0]:
        if st.button("← Prev"):
            current = st.session_state.get("selected_case", int(filtered.iloc[0]["case_index"]))
            idx = _case_index_to_pos(filtered, current)
            newpos = max(0, idx - 1)
            st.session_state["selected_case"] = int(filtered.iloc[newpos]["case_index"])
    with cols[1]:
        if st.button("Next →"):
            current = st.session_state.get("selected_case", int(filtered.iloc[0]["case_index"]))
            idx = _case_index_to_pos(filtered, current)
            newpos = min(len(filtered) - 1, idx + 1)
            st.session_state["selected_case"] = int(filtered.iloc[newpos]["case_index"])
    with cols[2]:
        # Dropdown selection (dialog-like)
        try:
            start_index = _case_index_to_pos(filtered, st.session_state.get("selected_case", int(filtered.iloc[0]["case_index"])))
        except Exception:
            start_index = 0
        selected_case = st.selectbox(
            "Select segment",
            options=filtered["case_index"].tolist(),
            index=start_index,
            key="select_case_dropdown",
        )
        st.session_state["selected_case"] = int(selected_case)
    with cols[3]:
        # quick numeric input
        min_case = int(filtered["case_index"].min())
        max_case = int(filtered["case_index"].max())
        num = st.number_input("Go to case #", min_value=min_case, max_value=max_case, value=int(st.session_state.get("selected_case", min_case)), step=1, key="goto_case_num")
        if int(num) != int(st.session_state.get("selected_case", num)):
            st.session_state["selected_case"] = int(num)
    with cols[4]:
        # actions: download JSON/CSV (unique labels)
        if st.button("📥 Download JSON (filtered)"):
            _download_processed_json(filtered)
        if st.button("📥 Download CSV (filtered)"):
            _download_processed_csv(filtered)

    # clamp selected_case to available ones
    sel_idx = int(st.session_state.get("selected_case", int(filtered.iloc[0]["case_index"])))
    if sel_idx not in filtered["case_index"].tolist():
        # pick nearest
        sel_idx = int(filtered.iloc[0]["case_index"])
        st.session_state["selected_case"] = sel_idx

    selected_row = filtered[filtered["case_index"] == sel_idx].iloc[0]

    st.markdown(f"### Segment #{sel_idx}")
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Summary**")
        st.write(selected_row.get("summary_display", ""))

        # additional metadata
        meta = {k: v for k, v in selected_row.to_dict().items() if k not in ("summary_display", "text_display")}
        with st.expander("Metadata"):
            st.json(meta)

    with col2:
        st.markdown("**Full Text (segmented transcript)**")
        st.write(selected_row.get("text_display", ""))

    # raw JSON row
    with st.expander("🔍 Raw JSON row"):
        st.json(selected_row.to_dict())

    # Provide a link to the pipeline output path (if available)
    if st.session_state.get("pipeline_output_path"):
        try:
            st.markdown(f"**Pipeline output file:** `{st.session_state['pipeline_output_path']}`")
        except Exception:
            pass


def _case_index_to_pos(df: pd.DataFrame, case_index: int) -> int:
    """Return positional index in df for a given case_index; clamp to valid range."""
    try:
        pos = int(df.index[df["case_index"] == int(case_index)][0])
    except Exception:
        # default to first row
        pos = 0
    return max(0, min(pos, len(df) - 1))

def _download_processed_json(df: pd.DataFrame):
    records = df.to_dict(orient="records")
    json_str = json.dumps(records, ensure_ascii=False, indent=2)
    st.download_button("Download JSON file", data=json_str, file_name="pipeline_output_filtered.json", mime="application/json")

def _download_processed_csv(df: pd.DataFrame):
    csv_buf = df.to_csv(index=False).encode("utf-8")
    st.download_button("Download CSV file", data=csv_buf, file_name="pipeline_output_filtered.csv", mime="text/csv")

if __name__ == "__main__":
    main()
