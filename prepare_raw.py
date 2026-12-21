import json
from pathlib import Path
from datasets import load_dataset, Audio

ROOT = Path("data/expanded")
OUTPUT = Path("data/expanded_raw")

for lang, config in [
    ("tr", "tr_tr"),
    ("en", "en_us")
]:
    for split in ["train", "validation"]:

        print(
            "\nProcessing:", lang, split,
            flush=True
        )

        source = ROOT / lang / split / "manifest.json"

        rows = json.loads(
            source.read_text(encoding="utf-8")
        )

        wanted = {
            (str(r["id"]), r["text"].strip())
            for r in rows
        }

        found = {}

        ds = load_dataset(
            "google/fleurs",
            config,
            split=split,
            streaming=True,
            trust_remote_code=True
        )

        ds = ds.cast_column(
            "audio", Audio(decode=False)
        )

        for item in ds:

            key = (
                str(item["id"]),
                item["transcription"].strip()
            )

            if key not in wanted:
                continue

            raw = item["raw_transcription"].strip()

            if not raw:
                continue

            if key not in found:
                found[key] = raw

                if len(found) % 50 == 0:
                    print(
                        lang, split,
                        len(found), "/", len(wanted),
                        flush=True
                    )

            if len(found) == len(wanted):
                break

        missing = wanted - set(found)

        if missing:
            raise RuntimeError(
                f"{lang}/{split}: "
                f"{len(missing)} unmatched records"
            )

        updated = []

        for row in rows:

            key = (
                str(row["id"]),
                row["text"].strip()
            )

            updated.append({
                **row,
                "raw_text": found[key]
            })

        folder = OUTPUT / lang / split

        folder.mkdir(
            parents=True,
            exist_ok=True
        )

        (folder / "manifest.json").write_text(
            json.dumps(
                updated,
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        changed = sum(
            r["text"] != r["raw_text"]
            for r in updated
        )

        print("Matched:", len(updated))
        print("Different transcripts:", changed)

        for r in updated[:3]:
            print("NORMALIZED:", r["text"])
            print("RAW:", r["raw_text"])
            print("---")

print("\nRAW TRANSCRIPTION PREPARATION COMPLETED")
