#!/usr/bin/env python3
"""Transcribe real speech with Cohere Nano on CPU; fail if it gets worse.

73 LibriSpeech clips (CC BY 4.0), 1,150 words. Accuracy is the gate. Speed is
printed, and only fails when slower than the speech itself: runners vary.
"""
import argparse
import hashlib
import io
import os
import re
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLIPS_URL = ('https://huggingface.co/datasets/hf-internal-testing/librispeech_asr_dummy/resolve/'
             '5be91486e11a2d616f4ec5db8d3fd248585ac07a/clean/validation-00000-of-00001.parquet')
CLIPS_SHA256 = '4e69a06fa5edc90921e5e7e39a7084881f8b3ed9c805c574f4f39c6fde27c603'
MODEL = '2.0-nano'
MAX_WER = 0.05  # 0.037-0.038 on a Ryzen 9 9950X


def words(text):
    return re.sub(r"[^A-Z0-9' ]", ' ', text.upper()).split()


def word_errors(expected, heard):
    """Fewest word insertions, deletions and substitutions between two lists."""
    row = list(range(len(heard) + 1))
    for i, word in enumerate(expected, 1):
        previous, row = row, [i]
        for j, other in enumerate(heard, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (word != other)))
    return row[-1]


def load_clips(path=None):
    import pandas
    data = Path(path).read_bytes() if path else urllib.request.urlopen(CLIPS_URL, timeout=60).read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != CLIPS_SHA256:
        raise SystemExit(f'Clips changed: sha256 {digest}')
    frame = pandas.read_parquet(io.BytesIO(data), columns=['audio', 'text'])
    return [(audio['bytes'], text) for audio, text in zip(frame['audio'], frame['text'])]


def load_manager():
    """hyprwhspr's own manager and defaults, on a throwaway configuration."""
    sys.path.insert(0, str(ROOT / 'lib' / 'src'))
    from backend_utils import COHERE_DOWNLOAD_IGNORE, COHERE_MODELS
    from config_manager import ConfigManager
    from huggingface_hub import snapshot_download
    from whisper_manager import WhisperManager

    repo, revision = COHERE_MODELS[MODEL][:2]
    snapshot_download(repo, revision=revision, ignore_patterns=list(COHERE_DOWNLOAD_IGNORE))
    config = ConfigManager(verbose=False)
    for key, value in (('transcription_backend', 'cohere-transcribe'), ('cohere_transcribe_model', MODEL),
                       ('cohere_transcribe_device', 'cpu'), ('language', 'en')):
        config.set_setting(key, value)
    manager = WhisperManager(config_manager=config)
    if not manager.initialize():
        raise SystemExit('Cohere Nano did not load')
    return manager


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--clips', help='local copy of the clips')
    parser.add_argument('--max-wer', type=float, default=MAX_WER)
    args = parser.parse_args()

    import soundfile
    clips = load_clips(args.clips)
    errors = total = 0
    speech = spent = 0.0
    with tempfile.TemporaryDirectory() as home:
        # Set before hyprwhspr's paths module reads it.
        for name in ('CONFIG', 'DATA', 'STATE', 'RUNTIME'):
            os.environ[f'XDG_{name}_DIR' if name == 'RUNTIME' else f'XDG_{name}_HOME'] = home
        manager = load_manager()
        try:
            for audio, expected in clips:
                samples, rate = soundfile.read(io.BytesIO(audio), dtype='float32')
                started = time.monotonic()
                heard = manager.transcribe_audio(samples, sample_rate=rate)
                spent += time.monotonic() - started
                speech += len(samples) / rate
                missed = word_errors(words(expected), words(heard))
                errors += missed
                total += len(words(expected))
                if missed:
                    print(f'  {missed} wrong: {heard.strip()}')
        finally:
            manager.cleanup()

    wer = errors / total
    print(f'\n{len(clips)} clips, {speech:.0f}s of speech in {spent:.0f}s ({speech / spent:.1f}x real time)')
    print(f'{errors} of {total} words wrong: {wer:.2%}, limit {args.max_wer:.2%}')
    if wer > args.max_wer:
        raise SystemExit('Accuracy dropped')
    if spent > speech:
        raise SystemExit('Slower than the speech itself')


if __name__ == '__main__':
    main()
