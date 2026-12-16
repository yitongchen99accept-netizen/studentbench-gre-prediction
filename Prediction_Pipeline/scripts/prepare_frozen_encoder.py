#!/usr/bin/env python3
"""Pin/check the exact executed sentence encoder before any download or encoding."""
import hashlib
import json
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]


def main():
    pin=json.loads((BASE/"docs/FROZEN_ENCODER_PIN.json").read_text(encoding="utf-8"))
    folder=BASE/".runtime/frozen_minilm"
    folder.mkdir(parents=True,exist_ok=True)
    target=folder/"PINNED_MODEL_REVISION.json"
    if target.exists():
        actual=json.loads(target.read_text(encoding="utf-8"))
        if any(actual.get(key)!=pin[key] for key in ("model","revision")):
            raise RuntimeError("Existing encoder revision differs from the executed research pin; no files overwritten")
    else:
        target.write_text(json.dumps({key:pin[key] for key in ("model","revision")},indent=2),encoding="utf-8")
    weight=folder/pin["weight_file"]
    if weight.exists() and hashlib.sha256(weight.read_bytes()).hexdigest()!=pin["weight_sha256"]:
        raise RuntimeError("Encoder safetensors SHA256 mismatch")
    manifest=BASE/"outputs/advanced/embedding_manifest.json"
    if manifest.exists() and json.loads(manifest.read_text(encoding="utf-8")).get("revision")!=pin["revision"]:
        raise RuntimeError("Cached encodings belong to a different pretrained revision")
    print(json.dumps({"model":pin["model"],"revision":pin["revision"],"existing_weight_verified":weight.exists()}))


if __name__=="__main__":
    main()
