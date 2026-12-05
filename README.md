# Hamnawa (ہمنوا): a Pakistani Urdu speech-to-speech assistant

Speak Urdu to it and it answers in spoken Urdu. Hamnawa runs fully on your own GPU and has three parts:

| Part | Model | What it does |
|---|---|---|
| Ears | [Hamnawa Ears v4](https://huggingface.co/Hami23/hamnawa-ears-urdu-v4), a Whisper-turbo fine-tune | Turns Pakistani Urdu speech into text, and stays silent on coughs, laughs and background noise |
| Brain | Gemma 4 26B-A4B (Q4_0), served by llama.cpp | Writes the reply. Arithmetic, prices and times are computed directly, without the language model |
| Mouth | Urdu OmniVoice | Speaks the reply. Numbers, dates and English words are first rewritten as spoken Urdu |

## Quick start

**Requirements:**
- An NVIDIA GPU with about 24 GB of memory. The measured peak was about 19 GB: 13.8 GB for Gemma plus 4–5 GB for the ears and mouth.
- About 20 GB of disk space.
- Windows (tested). Linux should work, but `hamnawa setup` cannot fetch llama.cpp for it; see below.

```bash
git clone https://github.com/Hamikha/hamnawa.git
cd hamnawa
python -m venv .venv
```

Activate the environment for your shell:

| Shell | Command |
|---|---|
| Windows Command Prompt | `.venv\Scripts\activate.bat` |
| Windows PowerShell | `.\.venv\Scripts\Activate.ps1` (if blocked: `Set-ExecutionPolicy -Scope Process Bypass`) |
| Linux | `source .venv/bin/activate` |

Your prompt should now start with `(.venv)`. Then:

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128    # or the CUDA build for your system
pip install .
hamnawa setup
hamnawa talk
```

`hamnawa setup` downloads everything once:
- llama.cpp build b12927;
- Gemma 4 26B-A4B Q4_0 (14.4 GB);
- the ears, the mouth and the mouth's audio tokenizer.

`hamnawa setup --dry-run` shows what it will download without downloading it. Files go to `~/.hamnawa`; set `HAMNAWA_HOME` to use another folder. If Hugging Face asks you to accept a model licence, setup prints the page to visit. Then run `hf auth login` and run setup again.

`hamnawa talk` listens on your default microphone. Speak, pause, and Hamnawa answers.

The first `hamnawa talk` takes about a minute to load; later starts take about 15 s. Use a local microphone or headset: Remote Desktop audio adds delay and lowers recognition quality. Add `--verbose` before the command (`hamnawa --verbose talk`) to see third-party logs.

**Useful options:**

```bash
hamnawa talk --list-mics                      # show microphones
hamnawa talk --mic 2                          # choose one
hamnawa talk --ptt                            # press Enter to talk instead of hands-free
hamnawa talk --save-session my_session        # keep the audio and transcripts (off by default)
hamnawa reply --wav question.wav --out answer.wav   # one turn from a file, no microphone needed
hamnawa reply --json --wav question.wav --out answer.wav   # same, with full timings as JSON
hamnawa talk --voice clip.wav                 # speak in another voice (a 5–10 s clean clip)
```

On Linux, or to reuse files you already have: `--llama-server PATH` and `--gguf PATH`.

**Voice:** Hamnawa speaks with a bundled default voice, a public-domain (CC0) Common Voice recording. `--voice` copies the voice of any short clip; the ears transcribe the clip automatically. Only use voices you have permission to use.

## Speed

These were measured on one RTX 5090, replaying recorded test turns through the full pipeline over four runs. The time runs from the end of the user's turn to the first sound of the reply:

| | Typical (median) | Slow turns (95th percentile) |
|---|---|---|
| All turns | 0.65–0.78 s | 0.86–1.07 s |

Live use adds the pause Hamnawa waits for to decide you have finished speaking (0.75 s by default; `--silence-sec` changes it). Calculation turns skip the language model, so they are faster.

**Current limitations:**
- **Half-duplex:** you cannot interrupt while it speaks.
- **Short memory:** it remembers the last two exchanges.
- **Fixed facts:** its built-in facts card was checked on 2 Dec 2026.

## How it fits together

```
hamnawa/
  assistant/   live loop: microphone, end-of-turn detection, playback, default voice
  ears/        speech recognition: decoding with the "allow silence" switch, plus training and evaluation
  brain/       llama.cpp server control, streaming chat, system prompt, setup downloads
  mouth/       OmniVoice synthesis and audio clean-up
  text/        Urdu text: WER normaliser, numbers to words, spoken-text normaliser, arithmetic
  cli.py       the `hamnawa` command
scripts/       dataset downloads for the ears evaluation
configs/       ears_v4.json, the exact ears training recipe
tests/         CPU tests (no downloads)
```

## The ears

Hamnawa Ears v4 fine-tunes `openai/whisper-large-v3-turbo` for Pakistani Urdu and Urdu-English code-switching. The [model card](https://huggingface.co/Hami23/hamnawa-ears-urdu-v4) has the full results and limitations.

| | Stock whisper-large-v3-turbo | Hamnawa Ears v4 |
|---|---|---|
| FLEURS ur_pk test, WER | 21.95% | **16.18%** |
| Conversational plain Urdu, WER (excluding clips where stock looped) | 24.87% | **15.13%** |
| Coughs, laughs, sighs (VocalSound test speakers): clips where text is produced | 99.75% | **0.17%** |
| Everyday sounds never seen in training (ESC-50): clips where text is produced | 99.90% | **7.15%** |

The non-speech result needs two things together:
- training on non-speech clips with an empty transcript;
- letting the decoder stop at once, i.e. removing the end-of-text token from Whisper's `begin_suppress_tokens`.

Neither works alone. The idea follows Calm-Whisper (arXiv:2505.12969); this repo applies it to Pakistani Urdu and measures each part separately.

### Use the ears on their own

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="Hami23/hamnawa-ears-urdu-v4")
print(asr("clip.wav")["text"])   # "" when the clip contains no speech
```

### Reproduce the evaluation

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

| `--sets` name | Data |
|---|---|
| `fleurs` | FLEURS ur_pk test |
| `bench` | UrduSpeech benchmark test split |
| `vocal` | VocalSound, test speakers |
| `realnoise` | ESC-50 |
| `nonspeech` | synthetic noise |

**What the suite reports:**
- Corpus-level WER and CER after `normalize_urdu_for_wer`.
- Paired bootstrap 95% CIs: 2,000 resamples, seed 1234 for intervals and 4321 for differences.
- The share of non-speech clips where the model outputs any text.

The released model already allows silence by default. To reproduce the model card's "v4 without allow-silence" column, set `begin_suppress_tokens` back to `[220, 50257]` in a local copy of the model.

Data, caches and results go to `data/`, `cache/` and `outputs/` under the current directory (`--data-dir`, `--cache-dir`, `--out-dir`).

### Retrain the ears

```bash
python scripts/fetch_vocalsound.py
python -m hamnawa.ears.train --config configs/ears_v4.json
```

**What the recipe does:**
- LoRA r=64 / alpha=128 on whisper-large-v3-turbo, learning rate 1.5e-4, 9,600 steps, effective batch size 32, on one 32 GB GPU.
- **Data:**
  - FLEURS ur_pk train ×3, UrduSpeech and `abidanoaman/unified-urdu-speech-asr`.
  - 8% of items are non-speech with an empty target, half of them real VocalSound clips.
  - Labels containing Devanagari are dropped.
  - Training sentences matching a FLEURS validation or test sentence are removed.

Command-line flags override the config (e.g. `--max-steps 400`).

## How this release was checked

The code was reorganised from the original research scripts by moving it, not rewriting it, and then checked against the originals.

**Ears:**
- Every moved function was compared structurally with the original.
- The WER normaliser gave identical output on 31,000+ strings.
- Rescoring the saved outputs reproduced every published number to two decimals.
- Decoding gave identical transcripts.

**Assistant:**
- On CPU, the spoken-text normaliser, number verbaliser and arithmetic gave identical results on more than 3,000 inputs.
- On an RTX 5090, 20 recorded turns (chat, calculations, dates) went through the original and the packaged assistant. Transcripts, routing, brain replies, spoken text and audio length were identical on all 20.

## Tests

```bash
python -m unittest discover tests
```

## Licence

- **Code:** Apache-2.0 (`LICENSE`).
- **Ears weights:** CC-BY-SA-4.0.
- **The mouth model is non-commercial (CC-BY-NC)**, so the assistant as a whole is for research and personal use only.

`THIRD_PARTY.md` lists every model, dataset and the default voice, with their licences.

## Citation

```bibtex
@misc{hamnawa_2026,
  title  = {Hamnawa: a Pakistani Urdu speech-to-speech assistant},
  author = {Hammad Ahmad},
  year   = {2026},
  url    = {https://huggingface.co/Hami23/hamnawa-ears-urdu-v4}
}
```

Please also cite Calm-Whisper (arXiv:2505.12969), whose idea of training on non-speech the ears build on.
