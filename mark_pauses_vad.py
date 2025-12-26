import argparse
import os
from typing import List, Tuple

import numpy as np
import torch
import whisperx
from whisperx.audio import SAMPLE_RATE
from tqdm import tqdm


PAUSE_UNIT_MS = 40.0
MIN_PAUSE_MS = 40.0

FRAME_MS = 10.0
VAD_PERCENTILE = 20.0
MIN_SILENCE_MS = 150.0


def detect_silences_energy(audio, sample_rate = SAMPLE_RATE, frame_ms = FRAME_MS, vad_percentile = VAD_PERCENTILE, min_silence_ms = MIN_SILENCE_MS):
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    frame_len = int(sample_rate * frame_ms / 1000.0)
    if frame_len <= 0 or len(audio) < frame_len:
        return []

    num_frames = len(audio) // frame_len
    audio = audio[: num_frames * frame_len]
    frames = audio.reshape(num_frames, frame_len)
    rms = np.sqrt((frames ** 2).mean(axis=1) + 1e-12)

    thr = np.percentile(rms, vad_percentile)

    silent_mask = rms < thr

    silences = []
    start = None
    for i, is_silent in enumerate(silent_mask):
        if is_silent and start is None:
            start = i
        elif not is_silent and start is not None:
            silences.append((start, i))
            start = None
    if start is not None:
        silences.append((start, len(silent_mask)))

    result = []
    for s, e in silences:
        dur_ms = (e - s) * frame_ms
        if dur_ms >= min_silence_ms:
            start_sec = s * frame_ms / 1000.0
            end_sec = e * frame_ms / 1000.0
            result.append((start_sec, end_sec))

    return result


def align_words_ru(audio_path, text, align_model, align_metadata, device):
    audio = whisperx.load_audio(audio_path)
    duration = len(audio) / SAMPLE_RATE

    segments = [
        {
            "start": 0.0,
            "end": duration,
            "text": text,
        }
    ]

    aligned = whisperx.align(
        segments,
        align_model,
        align_metadata,
        audio,
        device,
        return_char_alignments=False,
        interpolate_method="nearest",
    )

    words: List[dict] = []
    for seg in aligned["segments"]:
        for w in seg.get("words", []):
            if "start" in w and "end" in w:
                words.append(
                    {
                        "text": w.get("word", "").strip(),
                        "start": float(w["start"]),
                        "end": float(w["end"]),
                    }
                )

    return words, audio


def build_gaps_from_alignment(words: List[dict], num_boundaries: int) -> List[float]:
    gaps = [0.0] * num_boundaries
    if len(words) < 2:
        return gaps

    n = min(num_boundaries, len(words) - 1)
    for i in range(n):
        w_curr = words[i]
        w_next = words[i + 1]
        gap_ms = max(0.0, (w_next["start"] - w_curr["end"]) * 1000.0)
        gaps[i] = gap_ms
    return gaps


def build_gaps_from_vad(words, silences, num_boundaries):
    gaps = [0.0] * num_boundaries
    if not silences or not words:
        return gaps

    centers = [0.5 * (w["start"] + w["end"]) for w in words]

    for (s_start, s_end) in silences:
        mid = 0.5 * (s_start + s_end)
        idx = None
        for i, c in enumerate(centers):
            if c <= mid:
                idx = i
            else:
                break
        if idx is None:
            continue
        if idx >= num_boundaries:
            continue

        silence_ms = (s_end - s_start) * 1000.0
        gaps[idx] = max(gaps[idx], silence_ms)

    return gaps


def insert_pauses_into_text(text, gaps_ms):
    tokens = text.split(" ")
    if len(tokens) <= 1:
        return text

    num_boundaries = len(tokens) - 1
    assert len(gaps_ms) == num_boundaries

    parts = [tokens[0]]

    for i in range(num_boundaries):
        gap_ms = gaps_ms[i]

        if gap_ms < MIN_PAUSE_MS:
            sep = " "
        else:
            n_dashes = max(1, int(round(gap_ms / PAUSE_UNIT_MS)))
            sep = " " + ("-" * n_dashes) + " "

        parts.append(sep)
        parts.append(tokens[i + 1])

    return "".join(parts)


def process_utterance(audio_path, text, align_model, align_metadata, device):
    words, audio = align_words_ru(audio_path, text, align_model, align_metadata, device)
    silences = detect_silences_energy(audio)
    tokens = text.split(" ")
    num_boundaries = max(0, len(tokens) - 1)
    gaps_align = build_gaps_from_alignment(words, num_boundaries)
    gaps_vad = build_gaps_from_vad(words, silences, num_boundaries)
    final_gaps = [max(a, v) for a, v in zip(gaps_align, gaps_vad)]

    return insert_pauses_into_text(text, final_gaps)


def main():
    parser = argparse.ArgumentParser(
        description="Разметка пауз в тексте по аудио (whisperX alignment + VAD)."
    )
    parser.add_argument("--metadata", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = args.device

    print(f"Loading alignment model for 'ru' on {device}...")
    align_model, align_metadata = whisperx.load_align_model(
        language_code="ru",
        device=device,
    )

    with open(args.metadata, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    with open(args.output, "w", encoding="utf-8") as f_out:
        for line in tqdm(lines, desc="Processing", unit="utt"):
            if "|" not in line:
                print(f"[WARN] Пропускаю строку без '|': {line}")
                continue

            audio_path, text = line.split("|", 1)
            audio_path = audio_path.strip()
            text = text.strip()

            if not os.path.isfile(audio_path):
                print(f"[WARN] Нет файла: {audio_path}, пропускаю.")
                continue

            try:
                new_text = process_utterance(
                    audio_path, text, align_model, align_metadata, device
                )
            except Exception as e:
                print(f"[ERROR] Ошибка при обработке {audio_path}: {e}")
                new_text = text

            f_out.write(f"{audio_path}|{new_text}\n")

    print(f"Результат сохранен в {args.output}")


if __name__ == "__main__":
    main()
