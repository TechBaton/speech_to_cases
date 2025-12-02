# 🏥 Speech-to-Cases Clinical Pipeline  

_From raw audio → ASR → clinical case segmentation → structured extraction → medical-grade summaries_

This repository provides a **production-grade, end-to-end medical documentation pipeline** that transforms raw call audio from a hospital/coordination desk into:

- 📜 **Full transcript**  
- 🧩 **Segmented clinical cases** (SBAR-style)  
- 🏥 **Structured patient data** (name, age, vitals, complaints, tests, departments)  
- 📝 **Professional medical summaries** (template-based, no hallucinations)  
- 📦 **Final pipeline output (JSON + Excel + CSV)**  

Designed for hospitals, patient coordination desks, triage teams, EMR automation, and AI-assisted medical handovers.

---

# 🚀 Pipeline Overview

### **1. ASR (Speech → Text)**  
Using Whisper-small (CPU), the audio is:  
✔ cleaned  
✔ voice-activity-detected  
✔ chunked  
✔ transcribed  

Output:  
pipeline_outputs/asr_output.json
pipeline_outputs/asr.txt


---

### **2. Case Segmentation (ML)**  
The transcript is split into **medical cases** using a transformer-based segmenter.

Output:  
pipeline_outputs/cases.json


---

### **3. Post-Processing → Structured Clinical Cases**  
Converts text into structured SBAR-style fields:

- name, age, sex  
- primary complaint  
- vitals (BP, SpO₂, HR, Temp)  
- recommended tests  
- likely departments  

Output:  
pipeline_outputs/segment_structured.json


---

### **4. Summarization (Clinical-Aware, Deterministic)**  
Unlike normal AI summarization, this uses a **template-based medical logic**:

- Zero hallucinations  
- No model needed for structured cases  
- Consistent clinical format  

Output:  
pipeline_outputs/summaries.json


---

### **5. Final Pipeline Output**  
A combined export containing:  
- ASR transcript  
- All cases  
- Structured fields  
- Summaries  

Exported to:  
pipeline_outputs/pipeline_output.json
pipeline_outputs/pipeline_output.xlsx
pipeline_outputs/pipeline_output.csv


---

# 📂 Project Structure

```text
speech_to_cases/
├── ASR/
│   └── transcribe.py                    # Audio → transcript + chunk-level ASR
│
├── Segment/
│   ├── segment_cases_ml.py              # ML-based segmentation
│   └── postprocess.py                   # Clinical entity extraction (SBAR)
│
├── Summary/
│   └── summarize_cases.py               # Medical summarizer (template-first)
│
├── Pipeline/
│   └── pipeline.py                      # End-to-end runner
│
├── ui/
│   └── app.py                           # (Optional) Streamlit UI
│
├── pipeline_outputs/                    # All generated results
│
├── uploads/
│   └── patient sample 1.wav             # Input audio
│
├── Dockerfile                           # Production-grade Docker (CPU)
├── Makefile                             # Convenient automation
├── requirements-dev.txt
└── README.md                            # This file

🛠️ Installing & Running with Docker (Recommended)

1️⃣ Build the Docker Image
Run from the project root:
make build
(or directly)
docker build -t speech_to_cases .

2️⃣ Run the Full Pipeline
make pipeline
Equivalent raw Docker command:

docker run --rm -it `
  -v "${PWD}:/app" `
  -v C:\Users\isode\hf_cache:/home/appuser/.cache/huggingface `
  -w /app `
  speech_to_cases `
  python Pipeline/pipeline.py "uploads/patient sample 1.wav" --out-dir pipeline_outputs
After the run, expect:

pipeline_outputs/
├── asr.txt
├── asr_output.json
├── cases.json
├── segment_structured.json
├── summaries.json
├── pipeline_output.json
├── pipeline_output.xlsx
└── pipeline_output.csv

🔧 Running Steps Manually

ASR Only
make asr

Segmentation Only
make segment

Postprocess (Structured Extraction)
make postprocess

Summaries Only
make summarize

Full Pipeline
make pipeline

Cleanup
make clean

📤 Example Output (Summaries)

{
  "case_index": 2,
  "text": "First patient... chest pain...",
  "summary": "Case 2: Mr Rajesh Kumar, 58-year-old male. Presenting with chest pain and shortness of breath. Vitals: BP 168/102, SpO₂ 89%, HR 112. Priority: high. Plan: chest x-ray, ecg, troponin. Destination: cardiology."
}

🧪 Dev Notes
Run any script directly inside Docker:

docker run --rm -it -v "${PWD}:/app" speech_to_cases python Summary/summarize_cases.py
Or locally (not recommended):
pip install -r requirements-dev.txt
python Pipeline/pipeline.py ...


🧭 Roadmap

 GPU Dockerfile
 Real-time streaming ASR
 FHIR export for hospital EMR
 Streamlit dashboard improvements


❤️ Credits
Developed by Devansh Kumar, focusing on:
✔ medical accuracy
✔ reproducibility
✔ zero-hallucination pipeline design