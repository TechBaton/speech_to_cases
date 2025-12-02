# tests/test_segment_ml.py
import json
from unittest import mock
import numpy as np
from Segment import segment as seg

def test_split_and_ml_flow_with_mocked_embedder(monkeypatch):
    # create a synthetic transcript of 10 sentences where a boundary should exist in the middle
    sentences = [f"Sentence number {i} about patient details." for i in range(10)]
    # make a transcript dict with 'sentences' so timestamps are absent and merging is allowed
    transcript = {"sentences": sentences}

    # prepare a fake embedder that returns embeddings with a low similarity at position 4->5
    class DummyEmbedder:
        def get_sentence_embedding_dimension(self):
            return 4
        def encode(self, batch, show_progress_bar=False, convert_to_numpy=True):
            # produce embeddings: first half similar among themselves, second half similar among themselves
            out = []
            for s in batch:
                idx = int(s.split()[2])  # crude index extraction
                if idx < 5:
                    out.append(np.array([1.0, 0.0, 0.0, 0.0], dtype=float))
                else:
                    out.append(np.array([0.0, 1.0, 0.0, 0.0], dtype=float))
            return np.vstack(out)

    dummy = DummyEmbedder()
    # monkeypatch get_embedder and batch_encode to use dummy
    monkeypatch.setattr(seg, "get_embedder", lambda model_name, device=None: dummy)
    monkeypatch.setattr(seg, "batch_encode", lambda embedder, sents, batch_size=32: seg.batch_encode(dummy, sents, batch_size=32) if hasattr(seg, "batch_encode") else np.zeros((len(sents), 4)))

    # call segmentation with small min_segment_words so split allowed
    out = seg.segment_transcript(transcript, merge_min_words=1, min_segment_words=3, embed_model="dummy")
    assert isinstance(out, list)
    # Expect at least 2 segments due to our synthetic embedding split
    assert len(out) >= 2
