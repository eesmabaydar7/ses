r"""SpeechLabAI - depodaki manifest'lerden ses dosyalarini (FLEURS) geri olusturur.

Ses dosyalari (.wav, ~3,9 GB) depoda yoktur; yalnizca manifest.json dosyalari vardir. Bu betik her
manifest satirindaki kaydi Hugging Face `google/fleurs` (tr_tr, en_us) icinden FLEURS id + transkripsiyon
+ ornek sayisi ile bulur ve manifest'teki yola ayni bicimde (16 kHz, float32 WAV) yazar. Satirda sha256
varsa (data/full_raw) ses ozeti de dogrulanir. Var olan dosyalara dokunulmaz.

Kullanim:
  python restore_data.py                          # tum kumeler (~3,9 GB, uzun surer)
  python restore_data.py --only full_raw/tr/holdout full_raw/en/holdout   # yalnizca Test-2 (uygulama icin yeterli)
  python restore_data.py --check                  # indirmeden eksik dosyalari listeler
"""
import argparse, hashlib, json
from collections import defaultdict
from pathlib import Path

import numpy as np

p = argparse.ArgumentParser()
p.add_argument('--only', nargs='*', default=[], help="manifest yolu bu parcalardan birini iceriyorsa (or. full_raw/tr/holdout)")
p.add_argument('--out', default='.', help='yazma koku (test icin farkli bir klasor verilebilir)')
p.add_argument('--check', action='store_true', help='yalnizca eksik dosyalari say, indirme yapma')
a = p.parse_args()

SR = 16000
CONFIG = {'tr': 'tr_tr', 'en': 'en_us'}
SPLIT = {'train': 'train', 'validation': 'validation', 'test': 'test', 'fresh_test': 'test', 'holdout': 'test'}
out = Path(a.out)

def digest(x): return hashlib.sha256(np.asarray(x, dtype='<f4').tobytes()).hexdigest()

# (lang, fleurs split) -> (id, text, samples) -> {"paths": set, "sha256": str|None}
wanted = defaultdict(dict)
manifests = sorted(Path('data').glob('**/manifest.json'))
manifests = [m for m in manifests if not a.only or any(s in m.as_posix() for s in a.only)]
for m in manifests:
    for r in json.loads(m.read_text(encoding='utf-8')):
        path = Path(r['path'])
        if (out / path).exists(): continue
        split = SPLIT[path.parent.name]
        key = (str(r['id']), r['text'].strip(), round(r['seconds'] * SR))
        entry = wanted[(r['lang'], split)].setdefault(key, dict(paths=set(), sha256=None))
        entry['paths'].add(path.as_posix())
        entry['sha256'] = entry['sha256'] or r.get('sha256')

missing = sum(len(e['paths']) for g in wanted.values() for e in g.values())
print(f'{len(manifests)} manifest, eksik ses dosyasi: {missing}')
for (lang, split), group in sorted(wanted.items()):
    print(f'  {lang}/{split}: {sum(len(e["paths"]) for e in group.values())} dosya')
if a.check or not missing: raise SystemExit(0)

import soundfile as sf
from datasets import load_dataset

failed = 0
for (lang, split), group in sorted(wanted.items()):
    print(f'\n{lang}/{split}: FLEURS {CONFIG[lang]} {split} taraniyor ({len(group)} kayit)...', flush=True)
    ds = load_dataset('google/fleurs', CONFIG[lang], split=split, streaming=True, trust_remote_code=True)
    done = 0
    for item in ds:
        x = np.asarray(item['audio']['array'], dtype=np.float32)
        key = (str(item['id']), item['transcription'].strip(), len(x))
        entry = group.get(key)
        if entry is None or entry.get('done'): continue
        if item['audio']['sampling_rate'] != SR: continue
        if entry['sha256'] and digest(x) != entry['sha256']: continue
        for path in entry['paths']:
            target = out / path; target.parent.mkdir(parents=True, exist_ok=True)
            sf.write(target, x, SR, subtype='FLOAT')
        entry['done'] = True; done += 1
        if done % 100 == 0: print(f'  {done}/{len(group)}', flush=True)
        if done == len(group): break
    left = [k for k, e in group.items() if not e.get('done')]
    failed += len(left)
    print(f'  {lang}/{split}: {done}/{len(group)} bulundu' + (f', bulunamayan: {left[:5]}' if left else ''))

print('\nTAMAMLANDI' if not failed else f'\n{failed} kayit bulunamadi')
raise SystemExit(1 if failed else 0)
