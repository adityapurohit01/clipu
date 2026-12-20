"""Stage 6b: Language-Aware Per-Clip Phoneme Alignment (EN wav2vec2, HI xlsr-hindi, Hinglish passthrough)."""

from __future__ import annotations

import logging
import subprocess
from pathlib import Path

from worker.manifest import CaptionWord
from worker.transcribe import TranscriptWord

logger = logging.getLogger(__name__)

HINDI_WAV2VEC2_MODEL = "theainerd/Wav2Vec2-large-xlsr-hindi"


def _extract_clip_wav_16k(clip_path: Path, wav_path: Path) -> bool:
    proc = subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            str(clip_path),
            "-vn",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "wav",
            str(wav_path),
        ],
        capture_output=True,
        timeout=60,
    )
    return proc.returncode == 0 and wav_path.exists()


def _is_emphasis_word(word: str) -> bool:
    stripped = word.strip(".,!?;:\"'।")
    if not stripped:
        return False
    if any(ch.isdigit() for ch in stripped) or "%" in word or "$" in word:
        return True
    if len(stripped) >= 3 and stripped.isupper():
        return True
    return False


def _ctc_force_align_english(
    wav_path: Path,
    words: list[TranscriptWord],
) -> list[CaptionWord] | None:
    """English wav2vec2 forced alignment ONLY when locally cached."""
    try:
        import torch
        import torchaudio

        bundle = torchaudio.pipelines.WAV2VEC2_ASR_BASE_960H
        cache_dir = Path(torch.hub.get_dir()) / "checkpoints"
        if not list(cache_dir.glob("*wav2vec2*")):
            return None

        model = bundle.get_model().to("cpu")
        model.eval()
        waveform, sr = torchaudio.load(str(wav_path))
        if sr != bundle.sample_rate:
            waveform = torchaudio.functional.resample(waveform, sr, bundle.sample_rate)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        with torch.inference_mode():
            emissions, _ = model(waveform)
            emissions = torch.log_softmax(emissions, dim=-1)

        labels = bundle.get_labels()
        dictionary = {c: i for i, c in enumerate(labels)}
        transcript_clean = "|".join(
            "".join(ch for ch in w.word.upper() if ch in dictionary) for w in words
        )
        if not transcript_clean.strip("|"):
            return None

        tokens = [dictionary[c] for c in transcript_clean if c in dictionary]
        if not tokens:
            return None

        emission = emissions[0].cpu()
        targets = torch.tensor([tokens], dtype=torch.int32)
        alignments, scores = torchaudio.functional.forced_align(emission.unsqueeze(0), targets, blank=0)
        token_spans = torchaudio.functional.merge_tokens(alignments[0], scores[0])
        ratio = waveform.shape[1] / bundle.sample_rate / max(1, emission.shape[0])

        aligned: list[CaptionWord] = []
        cursor = 0
        for idx, w in enumerate(words):
            clean = "".join(ch for ch in w.word.upper() if ch in dictionary)
            n_chars = len(clean)
            if n_chars == 0 or cursor + n_chars > len(token_spans):
                aligned.append(
                    CaptionWord(
                        id=f"w{idx + 1}",
                        word=w.word,
                        start=round(w.start, 3),
                        end=round(max(w.start + 0.06, w.end), 3),
                        emphasis=_is_emphasis_word(w.word),
                        confidence=round(max(0.0, min(1.0, float(getattr(w, "confidence", 1.0)))), 2),
                    )
                )
                continue
            span_slice = token_spans[cursor : cursor + n_chars]
            cursor += n_chars
            s_t = round(float(span_slice[0].start) * ratio, 3)
            e_t = round(max(s_t + 0.06, float(span_slice[-1].end) * ratio), 3)
            aligned.append(
                CaptionWord(
                    id=f"w{idx + 1}",
                    word=w.word,
                    start=s_t,
                    end=e_t,
                    emphasis=_is_emphasis_word(w.word),
                    confidence=round(max(0.0, min(1.0, float(getattr(w, "confidence", 1.0)))), 2),
                )
            )
        return aligned
    except Exception as exc:
        logger.info("English wav2vec2 alignment skipped (%s)", exc)
        return None


def _ctc_force_align_hindi(
    wav_path: Path,
    words: list[TranscriptWord],
) -> list[CaptionWord] | None:
    """Pure Devanagari Hindi alignment using theainerd/Wav2Vec2-large-xlsr-hindi if locally cached."""
    try:
        import torch
        import torchaudio
        from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor

        processor = Wav2Vec2Processor.from_pretrained(HINDI_WAV2VEC2_MODEL, local_files_only=True)
        model = Wav2Vec2ForCTC.from_pretrained(HINDI_WAV2VEC2_MODEL, local_files_only=True).to("cpu")
        model.eval()

        waveform, sr = torchaudio.load(str(wav_path))
        if sr != 16000:
            waveform = torchaudio.functional.resample(waveform, sr, 16000)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        inputs = processor(waveform.squeeze(0).numpy(), sampling_rate=16000, return_tensors="pt")
        with torch.inference_mode():
            logits = model(inputs.input_values).logits
            emissions = torch.log_softmax(logits, dim=-1)[0].cpu()

        vocab = processor.tokenizer.get_vocab()
        blank_id = processor.tokenizer.pad_token_id or 0
        token_ids: list[int] = []
        word_char_counts: list[int] = []
        for w in words:
            ids = [vocab[ch] for ch in w.word if ch in vocab]
            token_ids.extend(ids)
            word_char_counts.append(len(ids))

        if not token_ids:
            return None

        targets = torch.tensor([token_ids], dtype=torch.int32)
        alignments, scores = torchaudio.functional.forced_align(
            emissions.unsqueeze(0), targets, blank=blank_id
        )
        spans = torchaudio.functional.merge_tokens(alignments[0], scores[0])
        ratio = waveform.shape[1] / 16000.0 / max(1, emissions.shape[0])

        aligned: list[CaptionWord] = []
        cursor = 0
        for idx, (w, n_chars) in enumerate(zip(words, word_char_counts), start=1):
            if n_chars == 0 or cursor + n_chars > len(spans):
                aligned.append(
                    CaptionWord(
                        id=f"w{idx}",
                        word=w.word,
                        start=round(w.start, 3),
                        end=round(max(w.start + 0.06, w.end), 3),
                        emphasis=_is_emphasis_word(w.word),
                        confidence=round(max(0.0, min(1.0, float(getattr(w, "confidence", 1.0)))), 2),
                    )
                )
                continue
            s_slice = spans[cursor : cursor + n_chars]
            cursor += n_chars
            s_t = round(float(s_slice[0].start) * ratio, 3)
            e_t = round(max(s_t + 0.06, float(s_slice[-1].end) * ratio), 3)
            aligned.append(
                CaptionWord(
                    id=f"w{idx}",
                    word=w.word,
                    start=s_t,
                    end=e_t,
                    emphasis=_is_emphasis_word(w.word),
                    confidence=round(max(0.0, min(1.0, float(getattr(w, "confidence", 1.0)))), 2),
                )
            )
        return aligned
    except Exception as exc:
        logger.info("Hindi wav2vec2 alignment skipped (%s); using OpenRouter timestamps", exc)
        return None


def align_clip_words(
    clip_path: Path,
    clip_words: list[TranscriptWord],
    language: str = "en",
    use_wav2vec2: bool = True,
    device: str = "auto",
) -> tuple[list[CaptionWord], str]:
    """Language-aware alignment: skip heavy CPU wav2vec2 forced alignment when running on CPU."""
    if not clip_words:
        return [], "whisper_verbose_json"

    lang_norm = (language or "en").strip().lower()
    if device == "cpu":
        use_wav2vec2 = False

    # Code-switched Hinglish or other languages trust OpenRouter word timestamps directly
    if use_wav2vec2 and lang_norm in ("en", "hi"):
        wav_path = clip_path.parent / "_align_16k.wav"
        try:
            if _extract_clip_wav_16k(clip_path, wav_path):
                if lang_norm == "en":
                    aligned = _ctc_force_align_english(wav_path, clip_words)
                    if aligned:
                        return aligned, "wav2vec2_en_forced_align"
                elif lang_norm == "hi":
                    aligned = _ctc_force_align_hindi(wav_path, clip_words)
                    if aligned:
                        return aligned, "wav2vec2_hi_xlsr_forced_align"
        finally:
            wav_path.unlink(missing_ok=True)

    out: list[CaptionWord] = []
    for idx, w in enumerate(clip_words, start=1):
        start = round(max(0.0, w.start), 3)
        end = round(max(start + 0.06, w.end), 3)
        if out and start < out[-1].end:
            start = out[-1].end
            if end <= start:
                end = round(start + 0.06, 3)
        out.append(
            CaptionWord(
                id=f"w{idx}",
                word=w.word,
                start=start,
                end=end,
                emphasis=_is_emphasis_word(w.word),
                confidence=round(max(0.0, min(1.0, float(getattr(w, "confidence", 1.0)))), 2),
            )
        )
    return out, "openrouter_word_timestamps"
