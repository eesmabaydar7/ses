r"""SpeechLabAI - teslim ZIP dosyasini olusturur (yalnizca okur; proje dosyalarini degistirmez).

Kullanim (SpeechLabAI klasorunde):
  python make_submission.py --name 2026123456_EsmaBaydar
  -> 2026123456_EsmaBaydar.zip  (var olan bir ZIP'in uzerine yazmaz)

Pakete girenler : kok klasordeki .py/.md/.txt dosyalari, requirements ve .gitignore, tum manifestler,
                  deney ciktilari (JSON/CSV/PNG/TXT), E5/E6/E7 LoRA adaptorleri, grafikler, V3 raporu ve
                  dogrulama ciktisi, configs/src/tests/notebooks altindaki kod dosyalari.
Pakete girmeyenler: .venv, models, logs (mikrofon kayitlari), __pycache__, ses dosyalari (.wav vb.),
                  gecersiz Vosk denemeleri (vosk_fresh_test, _v2, _v3, _final), smoke testleri, ara checkpoint'ler.
"""
import argparse, fnmatch, zipfile
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--name', required=True, help='ZIP adi, ornek: ogrenciNo_AdSoyad')
a = p.parse_args()
ROOT = Path('.').resolve()
OUT = ROOT / f'{a.name}.zip'
if OUT.exists(): raise SystemExit(f'{OUT.name} zaten var; silmeden veya baska ad vermeden devam edilmez.')

SKIP_DIRS = {'.venv', 'venv', 'models', 'logs', '__pycache__', '.git', '.ipynb_checkpoints'}
SKIP_RUNS = {'vosk_fresh_test', 'vosk_fresh_test_v2', 'vosk_fresh_test_v3', 'vosk_fresh_test_final'}
AUDIO = ('.wav', '.flac', '.mp3', '.ogg', '.m4a')
ADAPTERS = {'advanced_raw_r32_lr1e5_v2', 'v3_full_r32_lr1e5', 'v3_noise_r32_lr1e5'}
REPORT_PATTERNS = ['SpeechLabAI_Rapor_V3*', 'dogrulama_sonucu_v3.txt', 'video_konusma_metni.md']
CODE_EXT = {'.py', '.json', '.yaml', '.yml', '.toml', '.md', '.txt', '.ipynb', '.cfg', '.ps1'}

def wanted(rel: Path) -> bool:
    parts = rel.parts
    if any(x in SKIP_DIRS for x in parts) or rel.suffix.lower() in AUDIO or rel.suffix == '.zip' or rel.suffix == '.tmp':
        return False
    top = parts[0]
    if len(parts) == 1:
        return rel.suffix in {'.py', '.md', '.txt'} or rel.name in {'.gitignore', 'requirements.txt'}
    if top == 'data':
        return rel.name in {'manifest.json', 'summary.json'}
    if top == 'experiments':
        run = parts[1]
        if run in SKIP_RUNS or 'smoke' in run or any(x.startswith('checkpoint') for x in parts): return False
        if 'adapter' in parts: return run in ADAPTERS
        return rel.suffix.lower() in {'.json', '.csv', '.png', '.txt'}
    if top == 'figures':
        return rel.suffix.lower() == '.png'
    if top == 'reports':
        return len(parts) == 2 and any(fnmatch.fnmatch(rel.name, pat) for pat in REPORT_PATTERNS)
    if top in {'configs', 'src', 'tests', 'notebooks'}:
        return rel.suffix.lower() in CODE_EXT
    return False

files = sorted(f for f in ROOT.rglob('*') if f.is_file() and wanted(f.relative_to(ROOT)))
need = ['final_eval_v3.py', 'train_noise.py', 'app.py', 'verify_report_v3.py', 'experiments/v3_final_holdout/holdout_results.json',
        'experiments/v3_noise_r32_lr1e5/adapter/adapter_model.safetensors', 'experiments/v3_full_r32_lr1e5/adapter/adapter_model.safetensors',
        'experiments/advanced_raw_r32_lr1e5_v2/adapter/adapter_model.safetensors']
missing = [n for n in need if not (ROOT / n).exists()]
if missing: print('UYARI - eksik dosyalar:', *missing, sep='\n  ')
if not any(f.parent.name == 'reports' and f.suffix == '.pdf' for f in files): print('UYARI - reports/ altinda V3 raporu (pdf) bulunamadi.')

with zipfile.ZipFile(OUT, 'w', zipfile.ZIP_DEFLATED, compresslevel=6) as z:
    for f in files: z.write(f, Path(a.name) / f.relative_to(ROOT))
size = sum(f.stat().st_size for f in files)
groups = {}
for f in files:
    k = f.relative_to(ROOT).parts[0] if len(f.relative_to(ROOT).parts) > 1 else '(kok)'
    groups[k] = groups.get(k, 0) + 1
print('Olusturuldu:', OUT.name)
print(f'{len(files)} dosya, sikistirilmamis {size / 1048576:.1f} MB, ZIP {OUT.stat().st_size / 1048576:.1f} MB')
for k, n in sorted(groups.items()): print(f'  {k:12s} {n:4d} dosya')
