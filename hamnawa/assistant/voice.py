from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from hamnawa.ears.audio import load_audio_16k
from hamnawa.paths import hamnawa_home


def resolve_anchor_spec(
    anchor_json: str | Path | None = None,
    anchor_wav: str | Path | None = None,
    anchor_text: str | None = None,
    home: Path | None = None,
) -> dict[str, Any]:
    if anchor_wav:
        wp = Path(anchor_wav).expanduser().resolve()
        if not wp.is_file():
            raise FileNotFoundError(f"Anchor WAV not found: {wp}")
        return {
            "anchor_id": wp.stem,
            "wav_path": wp,
            "ref_text": str(anchor_text or '').strip(),
            "source": "cli_wav",
        }

    active = (home or hamnawa_home()) / 'voices' / 'active.json'
    chosen_json: Path | None = None
    if anchor_json:
        chosen_json = Path(anchor_json).expanduser().resolve()
        if not chosen_json.is_file():
            raise FileNotFoundError(f"Anchor JSON not found: {chosen_json}")
    elif active.is_file():
        chosen_json = active
    else:
        wav = Path(__file__).parent / "default_voice" / "warm_02.wav"
        return {
            "anchor_id": wav.stem,
            "wav_path": wav,
            "ref_text": wav.with_suffix(".txt").read_text(encoding="utf-8-sig").strip(),
            "source": "packaged",
        }

    meta = json.loads(chosen_json.read_text(encoding="utf-8"))
    if meta.get("wav_path"):
        wp = Path(str(meta["wav_path"]))
        if not wp.is_absolute():
            wp = (chosen_json.parent / wp).resolve()
    elif meta.get("wav_rel"):
        wp = (chosen_json.parent / str(meta["wav_rel"])).resolve()
    else:
        raise ValueError(f"Anchor JSON {chosen_json} missing 'wav_path' or 'wav_rel'.")
    if not wp.is_file():
        raise FileNotFoundError(f"Anchor WAV referenced by {chosen_json} not found: {wp}")
    ref_text = str(meta.get("ref_text") or "").strip()
    if not ref_text:
        raise ValueError(f"Anchor JSON {chosen_json} missing 'ref_text'.")
    return {
        "anchor_id": str(meta.get("anchor_id") or meta.get("candidate_id") or wp.stem),
        "wav_path": wp,
        "ref_text": ref_text,
        "source": str(chosen_json),
    }


def fill_voice_text(spec: dict[str, Any], ears: Any) -> dict[str, Any]:
    if spec["ref_text"]:
        return spec
    text = str(ears.transcribe(load_audio_16k(spec["wav_path"])).get("text") or "").strip()
    if not text:
        raise ValueError("Ears could not transcribe this voice clip. Supply its transcript with --voice-text.")
    return {**spec, "ref_text": text}
