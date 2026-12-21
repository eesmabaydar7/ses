import json
import unicodedata
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import load_dataset

ROOT = Path("data/prepared")
NEW = Path("data/expanded")

def normalize(text, lang):
    text = unicodedata.normalize("NFC", text)
    if lang == "tr":
        text = text.replace("I", "ı").replace("İ", "i")
    text = text.lower()
    text = "".join(
        c if not unicodedata.category(c).startswith("P") else " "
        for c in text
    )
    return " ".join(text.split())

def read_manifest(folder):
    p = folder / "manifest.json"
    return json.loads(p.read_text(encoding="utf-8"))

def save_manifest(folder, rows):
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / "manifest.json"
    tmp = folder / "manifest.tmp"
    tmp.write_text(
        json.dumps(rows, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    tmp.replace(p)

def extend(lang, config, split, output, rows, target, blocked):
    output.mkdir(parents=True, exist_ok=True)

    seen = {str(r["id"]) for r in rows}
    texts = {normalize(r["text"], lang) for r in rows}

    if len(rows) >= target:
        return rows

    ds = load_dataset(
        "google/fleurs",
        config,
        split=split,
        streaming=True,
        trust_remote_code=True
    ).shuffle(seed=42, buffer_size=256)

    for item in ds:
        uid = str(item["id"])
        text = item["transcription"].strip()
        key = normalize(text, lang)

        if not key or uid in seen or key in blocked or key in texts:
            continue

        audio = item["audio"]
        x = np.asarray(audio["array"], dtype=np.float32)
        sr = audio["sampling_rate"]

        if sr != 16000 or x.ndim != 1:
            continue

        if not 0 < len(x) <= 30 * sr:
            continue

        if not np.isfinite(x).all():
            continue

        path = output / f"extra_{len(rows):05d}.wav"
        sf.write(path, x, sr, subtype="FLOAT")

        rows.append(dict(
            path=path.as_posix(),
            text=text,
            lang=lang,
            id=uid,
            seconds=len(x)/sr
        ))

        seen.add(uid)
        texts.add(key)

        if len(rows) % 25 == 0:
            save_manifest(output, rows)
            print(lang, output.name, len(rows), "/", target, flush=True)

        if len(rows) >= target:
            break

    save_manifest(output, rows)

    print(
        lang, output.name,
        "TOTAL:", len(rows),
        "TARGET:", target,
        flush=True
    )

    return rows

for lang, config in [("tr", "tr_tr"), ("en", "en_us")]:

    original = {
        split: read_manifest(ROOT / lang / split)
        for split in ["train", "validation", "test"]
    }

    keys = {
        split: {normalize(r["text"], lang) for r in rows}
        for split, rows in original.items()
    }

    dest = NEW / lang
    dest.mkdir(parents=True, exist_ok=True)

    for split in ["validation", "test"]:
        save_manifest(dest / split, original[split])

    train_dir = dest / "train"
    fresh_dir = dest / "fresh_test"

    train = (
        read_manifest(train_dir)
        if (train_dir / "manifest.json").exists()
        else list(original["train"])
    )

    fresh = (
        read_manifest(fresh_dir)
        if (fresh_dir / "manifest.json").exists()
        else []
    )

    train_keys = {normalize(r["text"], lang) for r in train}

    fresh = extend(
        lang, config, "test", fresh_dir, fresh, 100,
        train_keys | keys["validation"] | keys["test"]
    )

    fresh_keys = {normalize(r["text"], lang) for r in fresh}

    train = extend(
        lang, config, "train", train_dir, train, 1000,
        keys["validation"] | keys["test"] | fresh_keys
    )

    groups = {
        "train": train,
        "validation": original["validation"],
        "test": original["test"],
        "fresh_test": fresh
    }

    names = list(groups)

    for i, a in enumerate(names):
        for b in names[i+1:]:
            ka = {normalize(r["text"], lang) for r in groups[a]}
            kb = {normalize(r["text"], lang) for r in groups[b]}
            overlap = len(ka & kb)

            print(lang, a, b, "text_overlap:", overlap)

            if overlap:
                raise RuntimeError("Reference text overlap detected")

    print(lang, "FINAL COUNTS:", {
        k: len(v) for k, v in groups.items()
    }, flush=True)

print("DATA EXPANSION COMPLETED")
