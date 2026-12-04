# Third-party models and datasets

This repository contains only code; nothing below is redistributed here. The code downloads these resources from their original sources, and each keeps its own licence. Check the original pages before any use, especially commercial use.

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
