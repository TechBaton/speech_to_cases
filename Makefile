.RECIPEPREFIX = >

# Image name
IMAGE = speech_to_cases

# HF cache location on host (Windows path escaped)
HF_CACHE = C:/Users/isode/hf_cache

# Base docker run command (run as appuser, mount repo & HF cache)
DOCKER_RUN = docker run --rm -it \
        -v "$(CURDIR):/app" \
        -v $(HF_CACHE):/home/appuser/.cache/huggingface \
        -w /app \
        $(IMAGE)

# ------------------------------
# Build Image
# ------------------------------
build:
> docker build -t $(IMAGE) .

# ------------------------------
# Individual Steps
# ------------------------------

# 1) ASR
asr:
> $(DOCKER_RUN) python ASR/transcribe.py "uploads/patient sample 1.wav" --out pipeline_outputs/asr_output.json

# 2) Segmentation (ML)
segment:
> $(DOCKER_RUN) python Segment/segment_cases_ml.py pipeline_outputs/asr_output.json --out pipeline_outputs/cases.json

# 3) Postprocess to structured cases
postprocess:
> $(DOCKER_RUN) python Segment/postprocess.py pipeline_outputs/cases.json --out pipeline_outputs/segment_structured.json

# 4) Summaries
summarize:
> $(DOCKER_RUN) python Summary/summarize_cases.py pipeline_outputs/segment_structured.json --out pipeline_outputs/summaries.json

# ------------------------------
# FULL PIPELINE
# ------------------------------
pipeline:
> $(DOCKER_RUN) python Pipeline/pipeline.py "uploads/patient sample 1.wav" --out-dir pipeline_outputs

# ------------------------------
# Clean
# ------------------------------
clean:
> del /Q pipeline_outputs\\asr_output.json 2>nul || true
> del /Q pipeline_outputs\\cases.json 2>nul || true
> del /Q pipeline_outputs\\segment_structured.json 2>nul || true
> del /Q pipeline_outputs\\summaries.json 2>nul || true
> del /Q pipeline_outputs\\pipeline_output.json 2>nul || true
> del /Q pipeline_outputs\\asr.txt 2>nul || true
