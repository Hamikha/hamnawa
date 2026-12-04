# Hamnawa Ears: Pakistani Urdu speech recognition that stays silent on non-speech

Training and evaluation code for **Hamnawa Ears v4**, a fine-tune of `openai/whisper-large-v3-turbo` for Pakistani Urdu and Urdu-English code-switching. It is the speech-recognition part of Hamnawa (ہمنوا), a Pakistani Urdu voice assistant.

- **Model:** https://huggingface.co/Hami23/hamnawa-ears-urdu-v4
- **Results, limitations and data licences:** see the model card. This README covers the code.

| | Stock whisper-large-v3-turbo | Hamnawa Ears v4 |
|---|---|---|
| FLEURS ur_pk test, WER | 21.95% | **16.18%** |
| Conversational plain Urdu, WER (excluding clips where stock looped) | 24.87% | **15.13%** |
| Coughs, laughs, sighs (VocalSound test speakers): clips where text is produced | 99.75% | **0.17%** |
| Everyday sounds never seen in training (ESC-50): clips where text is produced | 99.90% | **7.15%** |

The non-speech result needs two things together:

- training on non-speech clips with an empty transcript;
- letting the decoder end immediately, i.e. removing the end-of-text token from Whisper's `begin_suppress_tokens`.

Neither works alone. The idea follows Calm-Whisper (arXiv:2505.12969); this repo applies it to Pakistani Urdu and measures each part separately.

## Repository layout

```
hamnawa/
  text/normalize.py     Urdu text normalisation used for every WER/CER number (normalize_urdu_for_wer)
  ears/data.py          dataset loading and mixing, FLEURS test-sentence leak filter, Devanagari filter
  ears/noise.py         non-speech (empty-target) training clips: real VocalSound + synthetic noise
  ears/train.py         LoRA fine-tuning and merge into a standalone model
  ears/decode.py        model loading and transcription, including the "allow silence" switch
  ears/evaluate.py      evaluation suite: WER/CER, paired bootstrap CIs, non-speech output rates
  ears/audio.py, microphone.py, files.py, runtime.py   audio I/O and environment helpers
scripts/
  fetch_vocalsound.py   downloads VocalSound and writes train/test manifests (split by speaker)
  fetch_esc50.py        downloads ESC-50 for the real-noise evaluation
configs/
  ears_v4.json          the exact v4 training recipe
tests/                  small CPU tests (no downloads)
```

## Install

Install PyTorch for your platform first (https://pytorch.org). v4 was trained with `torch 2.11` and CUDA 12.8. Then:

```bash
pip install -r requirements.txt
```

`requirements.txt` pins the versions used for training. Loading or decoding audio from a file path needs FFmpeg; `imageio-ffmpeg` provides a copy.

Run every command from the repository root. Data, caches, checkpoints and results go to `data/`, `cache/`, `checkpoints/` and `outputs/` under the current directory. Change them with `--data-dir`, `--cache-dir` and `--out-dir`.

## Use the released model

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="Hami23/hamnawa-ears-urdu-v4")
print(asr("clip.wav")["text"])   # "" when the clip contains no speech
```

The released `generation_config.json` already allows silence and makes Urdu the default language.

## Reproduce the evaluation

```bash
python scripts/fetch_vocalsound.py
python scripts/fetch_esc50.py

python -m hamnawa.ears.evaluate \
  --models stock_turbo=openai/whisper-large-v3-turbo ears_v4=Hami23/hamnawa-ears-urdu-v4 \
  --frontend-models none \
  --allow-empty-models stock_turbo,ears_v4 \
  --ref-model stock_turbo \
  --sets fleurs,bench,vocal,realnoise,nonspeech \
  --latency-n 0 --tag stock_vs_v4
```

**Evaluation sets:**

| `--sets` name | Data | Source |
|---|---|---|
| `fleurs` | FLEURS ur_pk test | downloaded from the Hub |
| `bench` | UrduSpeech benchmark test split | downloaded from the Hub |
| `vocal` | VocalSound, test speakers only | `fetch_vocalsound.py` |
| `realnoise` | ESC-50 | `fetch_esc50.py` |
| `nonspeech` | synthetic noise | generated |

**What the suite reports:**
- Corpus-level WER and CER after `normalize_urdu_for_wer`.
- Paired bootstrap 95% CIs: 2,000 resamples, seed 1234 for intervals and 4321 for differences.
- The share of non-speech clips where the model outputs any text.

`--allow-empty-models` runs each listed model with silence allowed. The released model already allows silence by default. To reproduce the "v4 without allow-silence" column of the model card, first set `begin_suppress_tokens` back to `[220, 50257]` in a local copy of the model.

## Retrain v4

```bash
python scripts/fetch_vocalsound.py          # real non-speech clips (training speakers only)
python -m hamnawa.ears.train --config configs/ears_v4.json
```

**What the recipe does:**
- LoRA r=64 / alpha=128 on whisper-large-v3-turbo, learning rate 1.5e-4, 9,600 steps, effective batch size 32.
- FLEURS ur_pk train ×3, UrduSpeech and `abidanoaman/unified-urdu-speech-asr`.
- 8% of items are non-speech with an empty target, half of them real VocalSound clips.
- Labels containing Devanagari are dropped.
- Any training sentence that matches a FLEURS validation or test sentence is removed.

The run writes `checkpoints/<run_name>/lora_best` and the merged model to `checkpoints/<run_name>/merged_best`. v4 was trained on a single 32 GB GPU.

Command-line flags override the config, e.g. `--max-steps 400` for a quick trial. See `python -m hamnawa.ears.train --help`.

## Tests

```bash
python -m unittest discover tests
```

## Verification of this code release

This repository was reorganised from the original research scripts by moving code without changing its logic. Before release, it was checked against the originals:

- Every moved function was compared structurally with the original.
- The normaliser gave identical output on 31,000+ reference and hypothesis strings.
- Rescoring the saved per-utterance outputs reproduced every published number to two decimals. This includes FLEURS 21.95 / 16.18 and the benchmark 82.07 / 16.81.
- Decoding the same audio with old and new code gave identical transcripts.

## Status and scope

- **Research code.** It was developed on Windows with a single GPU; Linux should work but has not been tested.
- **The rest of the assistant is not here yet.** The full Hamnawa voice assistant (the language-model "brain" and the speech-synthesis "voice") will be released separately.

## Licence

- **Code:** Apache-2.0 (see `LICENSE`).
- **Model weights:** CC-BY-SA-4.0, on Hugging Face.
- **Models and datasets this code downloads:** each keeps its own licence; see `THIRD_PARTY.md`.

## Citation

```bibtex
@misc{hamnawa_ears_v4,
  title  = {Hamnawa Ears v4: Pakistani Urdu Whisper-turbo that stays silent on non-speech},
  author = {Hammad Ahmad},
  year   = {2026},
  url    = {https://huggingface.co/Hami23/hamnawa-ears-urdu-v4}
}
```

Please also cite Calm-Whisper (arXiv:2505.12969), whose idea of training on non-speech this work builds on.
