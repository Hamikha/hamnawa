# Third-party models and datasets

The code downloads the models and evaluation data from their original sources, and each keeps its own licence. The bundled reference clip is described below. Check the original pages before any use, especially commercial use.

| Resource | Used for | Licence |
|---|---|---|
| [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | Base model | MIT |
| [google/fleurs](https://huggingface.co/datasets/google/fleurs) (ur_pk) | Training (train split), evaluation (test split) | CC-BY-4.0 |
| [ASLP-lab/UrduSpeech](https://huggingface.co/datasets/ASLP-lab/UrduSpeech) | Training (train splits), evaluation (benchmark test split) | CC-BY-4.0 |
| [abidanoaman/unified-urdu-speech-asr](https://huggingface.co/datasets/abidanoaman/unified-urdu-speech-asr) | Training | CC-BY-4.0, as stated by the uploader; mixed origin |
| [VocalSound](https://github.com/YuanGongND/vocalsound) | Non-speech training (training speakers), evaluation (test speakers) | CC BY-SA 4.0 |
| [ESC-50](https://github.com/karolpiczak/ESC-50) | Evaluation only | CC BY-NC 3.0 (non-commercial) |
| [Silero VAD](https://github.com/snakers4/silero-vad) | Optional voice-activity front end in the evaluation suite | MIT |

**Licence of the released weights:** they are CC-BY-SA-4.0 because VocalSound clips were used in training under a share-alike licence. ESC-50 was used only to measure results, never for training.

Python packages listed in `requirements.txt` are under their own licences.


## Assistant models and default voice

| Resource | Used for | Licence |
|---|---|---|
| [Gemma 4 26B-A4B IT QAT Q4_0 GGUF](https://huggingface.co/google/gemma-4-26B-A4B-it-qat-q4_0-gguf) | Brain (language model) | Apache-2.0 |
| [llama.cpp b12927](https://github.com/ggml-org/llama.cpp/releases/tag/b12927) | Runs the brain (llama-server) | MIT |
| [mlwithabdullah/omnivoice-urdu-6000](https://huggingface.co/mlwithabdullah/omnivoice-urdu-6000) | Mouth (speech synthesis) | Built on OmniVoice, which is **CC-BY-NC (non-commercial)** because of its Emilia training data. The Urdu fine-tune cannot remove that restriction |
| Hamnawa Ears v4 | Ears (speech recognition) | CC-BY-SA-4.0 |

**Because the mouth is non-commercial, the assistant as a whole may be used for research and personal purposes only.** The code itself is Apache-2.0.
- The packaged default voice, warm_02, is a 24 kHz WAV with its Urdu transcript. Source metadata identifies [Mozilla Common Voice 17.0 Urdu](https://commonvoice.mozilla.org/en/datasets), clip common_voice_ur_31777660.mp3, under CC0 1.0, via the [Common Voice Urdu mirror](https://huggingface.co/datasets/mehmoodsheikh/common-voice-17-ur-merged).
