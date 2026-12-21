"""SpeechLabAI - Gradio arayuzu: canli test, hazir ornekler, sonuclar.

Kullanim (SpeechLabAI klasorunde, .venv aktif):
  python app.py            -> http://127.0.0.1:7860

Sekmeler
  1) Canli test     : mikrofon/dosya -> hazir Whisper ve secilen ince ayarli model (E5/E6/E7) yan yana; istege bagli gurultu;
                      okunacak cumle secilirse dogru metin otomatik dolar, WER hesaplanir ve logs/mic_test_v3.csv'ye EKLENIR.
  2) Hazir ornekler : Bagimsiz Test-2 kumesinden secilmis kayitlar, final_eval_v3.py ile AYNI gurultu.
  3) Sonuclar       : Test-2 ozet tablolari, grafikler, mikrofon testi ozeti.

Varsayilan ince ayarli model E7'dir (gurultu artirimli egitim). Bu bir kullanim tercihidir; Test-2 sonuclari
gorulduktan sonra yapilmistir ve raporlanan test sonuclarini etkilemez.
GPU belleginde ayni anda hazir model ve tek bir ince ayarli model tutulur; model degistirilince digeri bosaltilir.
"""
import csv, json, os, time, unicodedata, zlib
from datetime import datetime
from pathlib import Path
import numpy as np
import soundfile as sf
import librosa
import jiwer
import gradio as gr
import gradio_client.utils as _gcu

# Gradio 5.x + yeni pydantic hatasi: API semasinda additionalProperties=True (bool) gelince
# "argument of type 'bool' is not iterable" ile sayfa acilmiyor. Bool semalari "Any" olarak ele al.
_orig_schema = _gcu._json_schema_to_python_type
def _safe_schema(schema, defs=None):
    if isinstance(schema, bool):
        return 'Any'
    return _orig_schema(schema, defs)
_gcu._json_schema_to_python_type = _safe_schema
_orig_get_type = _gcu.get_type
_gcu.get_type = lambda schema: 'Any' if isinstance(schema, bool) else _orig_get_type(schema)
os.environ.setdefault('NO_PROXY', 'localhost,127.0.0.1')
os.environ.setdefault('no_proxy', 'localhost,127.0.0.1')

ADAPTERS = {
    'E7 · 5.120 kayıt + gürültü artırımı': 'experiments/v3_noise_r32_lr1e5/adapter',
    'E6 · 5.120 kayıt': 'experiments/v3_full_r32_lr1e5/adapter',
    'E5 · 2.000 kayıt': 'experiments/advanced_raw_r32_lr1e5_v2/adapter',
}
ADAPTERS = {k: v for k, v in ADAPTERS.items() if os.environ.get('SPEECHLAB_NO_MODELS') or Path(v, 'adapter_model.safetensors').exists()}
DEFAULT_FT = next(iter(ADAPTERS))
SHORT = {k: k.split(' ')[0] for k in ADAPTERS}
HOLD = Path('experiments/v3_final_holdout')
VOSK = Path('experiments/vosk_fresh_test_laptop')
FIGS = [Path('figures/v3'), Path('figures/final')]
LOG = Path('logs/mic_test_v3.csv')
MAX_SEC = 30
LANG = {'Türkçe': 'tr', 'İngilizce': 'en'}
NOISE = {'Yok (temiz)': None, '20 dB': 20, '10 dB': 10, '5 dB': 5, '0 dB': 0}

# ---------------- modeller ----------------
if os.environ.get('SPEECHLAB_NO_MODELS'):          # sadece arayuz testi icin
    BASE = None
    def get_ft(name): return name
    def run(model, x, lang): return f'[test] {lang} {len(x)/16000:.1f} sn', 0.0
else:
    import torch
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    from peft import PeftModel
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    proc = WhisperProcessor.from_pretrained('openai/whisper-small')
    def load(adapter=None):
        m = WhisperForConditionalGeneration.from_pretrained('openai/whisper-small', use_safetensors=True)
        m.generation_config.forced_decoder_ids = None; m.config.forced_decoder_ids = None
        if adapter: m = PeftModel.from_pretrained(m, adapter).merge_and_unload()   # final_eval_v3.py gibi birlestirilmis
        return m.cuda().eval()
    _FT = {}
    def get_ft(name):
        """Secilen ince ayarli modeli yukler; GPU'da ayni anda yalnizca bir ince ayarli model tutulur."""
        if name not in _FT:
            for k in list(_FT): del _FT[k]
            torch.cuda.empty_cache()
            print('Yükleniyor:', name, flush=True)
            _FT[name] = load(ADAPTERS[name])
        return _FT[name]
    print('Modeller yükleniyor...', flush=True)
    BASE = load(); get_ft(DEFAULT_FT)
    def run(model, x, lang):  # final_eval.py ile ayni uretim ayarlari
        f = proc.feature_extractor(x, sampling_rate=16000, return_attention_mask=True, return_tensors='pt')
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.inference_mode(), torch.autocast('cuda', dtype=dtype):
            ids = model.generate(input_features=f.input_features.cuda().float(), attention_mask=f.attention_mask.cuda().long(),
                                 language=lang, task='transcribe', max_new_tokens=225, num_beams=1, do_sample=False)
        torch.cuda.synchronize()
        return proc.batch_decode(ids, skip_special_tokens=True)[0].strip(), time.perf_counter() - t0

# ---------------- yardimcilar ----------------
def norm(s, lang):  # train_advanced.py ile ayni
    s = unicodedata.normalize('NFC', s)
    if lang == 'tr': s = s.replace('I', '\u0131').replace('\u0130', 'i').replace('i\u0307', 'i')
    return ' '.join(''.join(c if not unicodedata.category(c).startswith('P') else ' ' for c in s.lower()).split())

def to16k(audio):
    sr, x = audio
    dt = x.dtype; x = x.astype(np.float32)
    if np.issubdtype(dt, np.integer): x /= np.iinfo(dt).max
    if x.ndim == 2: x = x.mean(axis=1)
    if sr != 16000: x = librosa.resample(x, orig_sr=sr, target_sr=16000)
    return x

def add_noise(x, snr, key):
    if snr is None: return x
    rng = np.random.default_rng(zlib.crc32(key.encode()))
    p = float(np.mean(x ** 2)) + 1e-12
    return (x + rng.normal(0.0, np.sqrt(p / 10 ** (snr / 10)), x.shape)).astype(np.float32)

def max_repeat(words, max_n=6):
    """Ayni n-gramin (n=1..6) art arda en fazla kac kez tekrarlandigi."""
    best = 1
    for n in range(1, max_n + 1):
        for i in range(0, max(0, len(words) - n + 1)):
            g = words[i:i + n]; k = 1
            while words[i + k * n:i + (k + 1) * n] == g: k += 1
            best = max(best, k)
    return best

def is_loop(text, lang):
    return max_repeat(norm(text, lang).split()) >= 4

def compare(x, lang, ref, noise_name, ft_name=None):
    ft_name = ft_name if ft_name in ADAPTERS else DEFAULT_FT; ft = SHORT[ft_name]
    tb, sb = run(BASE, x, lang)
    tl, sl = run(get_ft(ft_name), x, lang)
    info = f'Ses: {len(x)/16000:.1f} sn · Gürültü: {noise_name} · Model: {ft_name} · İşlem süresi hazır/{ft}: {sb:.2f} / {sl:.2f} sn'
    scores = None
    if ref and norm(ref, lang):
        r = norm(ref, lang); n = len(r.split())
        wb, wl = jiwer.wer(r, norm(tb, lang)), jiwer.wer(r, norm(tl, lang))
        cb, cl = jiwer.cer(r, norm(tb, lang)), jiwer.cer(r, norm(tl, lang))
        scores = (wb, wl, cb, cl, n)
        info += f'\nWER hazır: %{100*wb:.1f}   ·   WER {ft}: %{100*wl:.1f}   ·   CER hazır: %{100*cb:.1f}   ·   CER {ft}: %{100*cl:.1f}'
    for name, t in (('Hazır model', tb), (ft, tl)):
        if is_loop(t, lang): info += f'\n⚠ {name}: aynı ifade art arda ≥4 kez tekrarlandı — tekrar döngüsü (halüsinasyon)'
    return tb, tl, info, scores

# ---------------- 1) canli test ----------------
SENTENCES = {
    'tr': ['Bugün hava çok güzel, parka yürüyüşe çıkmayı düşünüyorum.',
           'Yapay zekâ modelleri konuşmayı metne dönüştürmede giderek daha başarılı oluyor.',
           'Istanbul Boğazı üzerindeki köprüler şehrin iki yakasını birbirine bağlar.',
           'Öğrenciler dönem sonu projelerini yirmi iki Aralık tarihine kadar teslim edecek.',
           'Çay demlenirken ışıkları kapatıp pencereyi açtım.',
           'Ses işleme dersinde Whisper modelini Türkçe için ince ayar yaptık.',
           'Kütüphanede sessizce çalışan öğrencilerin sayısı her geçen gün artıyor.',
           'Ankara ile İzmir arasındaki hızlı tren seferleri yakında başlayacak.',
           'Şirket yeni ürününü gelecek ay düzenlenecek fuarda tanıtacak.',
           'Gürültülü ortamlarda konuşma tanıma sistemlerinin hata oranı yükselir.'],
    'en': ['The weather is lovely today, so I am planning to take a walk in the park.',
           'Speech recognition systems convert spoken language into written text.',
           'Our project compares a fine tuned model with the original Whisper model.',
           'The train to the city centre leaves every fifteen minutes.',
           'Please remember to submit the final report before the deadline.',
           'Background noise makes automatic transcription much more difficult.',
           'She bought fresh bread, cheese and olives from the local market.',
           'Low rank adaptation updates only a small fraction of the model parameters.',
           'The museum will be closed on Monday for maintenance work.',
           'Machine learning models need carefully prepared training data.'],
}

def sentence_choices(lang_name):
    return gr.update(choices=['(serbest konuşma)'] + SENTENCES[LANG[lang_name]], value='(serbest konuşma)')

def pick_sentence(s):
    return '' if s == '(serbest konuşma)' else s

def live(audio, lang_name, noise_name, ref, ft_name):
    if audio is None:
        return '', '', 'Önce mikrofondan kaydedin veya bir ses dosyası yükleyin.'
    lang = LANG[lang_name]; snr = NOISE[noise_name]
    x = to16k(audio); note = ''
    if len(x) > MAX_SEC * 16000:
        note = f' (ilk {MAX_SEC} sn işlendi)'; x = x[:MAX_SEC * 16000]
    x = add_noise(x, snr, f'live|{len(x)}|{snr}')
    ref = (ref or '').strip()
    tb, tl, info, scores = compare(x, lang, ref, noise_name, ft_name)
    info += note
    if scores:
        wb, wl, cb, cl, n = scores
        LOG.parent.mkdir(exist_ok=True); new = not LOG.exists()
        with LOG.open('a', newline='', encoding='utf-8') as fh:
            w = csv.writer(fh)
            if new: w.writerow(['time', 'model', 'lang', 'noise', 'seconds', 'reference', 'baseline', 'finetuned',
                                'wer_baseline', 'wer_finetuned', 'cer_baseline', 'cer_finetuned', 'ref_words'])
            w.writerow([datetime.now().isoformat(timespec='seconds'), SHORT.get(ft_name, ft_name), lang, noise_name, round(len(x) / 16000, 2),
                        ref, tb, tl, round(wb, 4), round(wl, 4), round(cb, 4), round(cl, 4), n])
        info += f'\n→ Kaydedildi: {LOG}'
    return tb, tl, info

# ---------------- 2) hazir ornekler ----------------
def manifest(lang):
    p = Path('data/full_raw') / lang / 'holdout' / 'manifest.json'   # Bagimsiz Test-2
    return {r['id']: r for r in json.loads(p.read_text(encoding='utf-8'))} if p.exists() else {}
MAN = {l: manifest(l) for l in ('tr', 'en')}
EXAMPLES = {  # etiket: (dil, FLEURS id, onerilen gurultu) -- Test-2 kayitlari
    'TR · normal cümle (temiz)': ('tr', '1678', 'Yok (temiz)'),
    'TR · özel isimler (5 dB)': ('tr', '1929', '5 dB'),
    'TR · tekrar döngüsü vakası (0 dB)': ('tr', '1954', '0 dB'),
    'EN · sayılar içeren cümle (5 dB)': ('en', '1776', '5 dB'),
    'EN · tekrar döngüsü vakası (10 dB)': ('en', '1859', '10 dB'),
    'EN · tekrar döngüsü vakası (0 dB)': ('en', '1824', '0 dB'),
}
EXAMPLES = {k: v for k, v in EXAMPLES.items() if v[1] in MAN[v[0]]}

def load_example(label):
    lang, i, noise = EXAMPLES[label]; r = MAN[lang][i]
    return r['path'], r['text'], noise, ('Türkçe' if lang == 'tr' else 'İngilizce')

def run_example(label, noise_name, ft_name):
    lang, i, _ = EXAMPLES[label]; r = MAN[lang][i]
    x, sr = sf.read(r['path'], dtype='float32')
    snr = NOISE[noise_name]
    x = add_noise(x, snr, f"42|{lang}|{i}|{snr}") if snr is not None else x   # final_eval_v3.py ile ayni gurultu
    tb, tl, info, _ = compare(x, lang, r['text'], noise_name, ft_name)
    return tb, tl, info

# ---------------- 3) sonuclar ----------------
def read_csv(p):
    if not p.exists(): return [['(dosya bulunamadı: ' + str(p) + ')']], None
    rows = list(csv.reader(p.open(encoding='utf-8')))
    return rows[1:], rows[0]

MODELS = ['baseline', 'E5', 'E6', 'E7']
MNAME = {'baseline': 'Hazır', 'E5': 'E5', 'E6': 'E6', 'E7': 'E7'}
CONDS = [('clean', 'Temiz'), ('20', '20 dB'), ('10', '10 dB'), ('5', '5 dB'), ('0', '0 dB')]

def holdout_table():
    """Test-2: genel WER/CER (%) — summary.csv'den, satir: kosul, sutun: model."""
    p = HOLD / 'summary.csv'
    if not p.exists(): return [['(dosya bulunamadı: ' + str(p) + ')']], ['Not']
    S = {(r['model'], r['condition'], r['lang']): r for r in csv.DictReader(p.open(encoding='utf-8'))}
    head = ['Koşul'] + [f'WER {MNAME[m]}' for m in MODELS] + [f'CER {MNAME[m]}' for m in MODELS]
    rows = [[name] + [f"{100*float(S[(m, c, 'all')]['wer']):.2f}" for m in MODELS] + [f"{100*float(S[(m, c, 'all')]['cer']):.2f}" for m in MODELS]
            for c, name in CONDS if all((m, c, 'all') in S for m in MODELS)]
    return rows, head

def comparison_table():
    """Test-2: genel WER farki (puan) ve Bonferroni duzeltmeli aralik (30 karsilastirma)."""
    p = HOLD / 'comparisons.csv'
    if not p.exists(): return [['(dosya bulunamadı: ' + str(p) + ')']], ['Not']
    rows = []
    for r in csv.DictReader(p.open(encoding='utf-8')):
        if r['lang'] != 'all': continue
        lo, hi = json.loads(r['bonferroni_ci'].replace("'", '"')) if r['bonferroni_ci'].startswith('[') else (None, None)
        sig = lo is not None and (lo > 0 or hi < 0)
        rows.append([f"{MNAME[r['left']]} → {MNAME[r['right']]}", dict(CONDS)[r['condition']], f"{100*float(r['absolute_improvement']):.2f}",
                     f'{100*lo:.2f} / {100*hi:.2f}' if lo is not None else '', 'evet' if sig else 'hayır'])
    return rows, ['Karşılaştırma', 'Koşul', 'Δ WER (puan)', 'Bonferroni aralık', 'Anlamlı']

def results_tables():
    hr, hh = holdout_table()
    cr, ch = comparison_table()
    vr, vh = read_csv(VOSK / 'karsilastirma.csv')
    return gr.update(value=hr, headers=hh), gr.update(value=cr, headers=ch), gr.update(value=vr, headers=vh)

def figures():
    figs = [f for d in FIGS if d.exists() for f in sorted(d.glob('*.png'))]
    if (VOSK / '09_whisper_vs_vosk.png').exists(): figs.append(VOSK / '09_whisper_vs_vosk.png')
    return [str(f) for f in figs]

def mic_summary():
    if not LOG.exists(): return 'Henüz mikrofon testi kaydı yok. "Canlı test" sekmesinde doğru metinle kayıt yapın.'
    rows = list(csv.DictReader(LOG.open(encoding='utf-8')))
    out = [f'Toplam {len(rows)} kayıt\n']
    for lang in ('tr', 'en', None):
        for noise in sorted({r['noise'] for r in rows}):
            rr = [r for r in rows if (lang is None or r['lang'] == lang) and r['noise'] == noise]
            if not rr: continue
            n = sum(int(r['ref_words']) for r in rr)
            wb = sum(float(r['wer_baseline']) * int(r['ref_words']) for r in rr) / n
            wl = sum(float(r['wer_finetuned']) * int(r['ref_words']) for r in rr) / n
            name = {'tr': 'Türkçe', 'en': 'İngilizce', None: 'Genel'}[lang]
            models = '/'.join(sorted({r['model'] for r in rr}))
            out.append(f'{name:9s} | {noise:12s} | {len(rr):3d} kayıt | WER hazır %{100*wb:5.1f} | WER {models} %{100*wl:5.1f}')
    out.append('\nNot: tek/az konuşmacılı ön test; kelime sayısına göre ağırlıklı WER.')
    return '\n'.join(out)

# ---------------- ozet istatistikler (baslik kartlari) ----------------
def headline():
    s = {}
    try:
        S = {(r['model'], r['condition'], r['lang']): r for r in csv.DictReader((HOLD / 'summary.csv').open(encoding='utf-8'))}
        s['clean'] = (100 * float(S[('baseline', 'clean', 'all')]['wer']), 100 * float(S[('E7', 'clean', 'all')]['wer']))
        s['zero'] = (100 * float(S[('baseline', '0', 'all')]['wer']), 100 * float(S[('E7', '0', 'all')]['wer']))
        loops = lambda m: sum(int(S[(m, c, 'all')]['repeated_ngram']) for c, _ in CONDS)
        s['loops'] = (loops('baseline'), loops('E7'))
    except Exception:
        pass
    def card(title, a, b, unit, sub):
        return (f'<div class="stat"><div class="stat-t">{title}</div>'
                f'<div class="stat-v"><span class="old">{a}{unit}</span><span class="arrow">→</span>'
                f'<span class="new">{b}{unit}</span></div><div class="stat-s">{sub}</div></div>')
    cards = []
    if 'clean' in s: cards.append(card('WER · temiz ses', f"{s['clean'][0]:.2f}", f"{s['clean'][1]:.2f}", '%', 'Test-2 · hazır → E7 · fark anlamlı değil'))
    if 'zero' in s: cards.append(card('WER · 0 dB gürültü', f"{s['zero'][0]:.1f}", f"{s['zero'][1]:.1f}", '%', 'Test-2 · hazır → E7 · sentetik beyaz gürültü'))
    if 'loops' in s: cards.append(card('Tekrar döngüsü', s['loops'][0], s['loops'][1], '', 'Hazır → E7 · 5 koşul × 200 kayıt'))
    cards.append('<div class="stat"><div class="stat-t">Eğitilen parametre</div><div class="stat-v"><span class="new">%1,44</span></div>'
                 '<div class="stat-s">LoRA r32 · 3,5 M / 245 M · RTX 4050 6 GB</div></div>')
    return ('<div class="hero"><div class="hero-top"><div class="logo">◉</div><div>'
            '<div class="hero-title">SpeechLab<span>AI</span></div>'
            '<div class="hero-sub">Whisper Small + LoRA ile Türkçe / İngilizce konuşma tanıma — '
            'aynı ses, hazır model ve seçilen ince ayarlı model (E5 / E6 / E7) tarafından eş zamanlı çözülür.</div></div></div>'
            '<div class="chips"><span class="chip">openai/whisper-small</span><span class="chip">LoRA · rank 32</span><span class="chip">E7 · gürültü artırımı</span>'
            '<span class="chip">FLEURS tr_tr + en_us</span><span class="chip">bf16 · greedy</span></div>'
            f'<div class="stats">{"".join(cards)}</div></div>')

# ---------------- tema ----------------
ACC1, ACC2 = '#8b5cf6', '#22d3ee'
theme = gr.themes.Base(
    primary_hue=gr.themes.colors.violet, secondary_hue=gr.themes.colors.cyan, neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont('Inter'), 'Segoe UI', 'system-ui', 'sans-serif'],
    font_mono=[gr.themes.GoogleFont('JetBrains Mono'), 'Consolas', 'monospace'],
    radius_size=gr.themes.sizes.radius_lg,
)
_dark = dict(
    body_background_fill='#070b14', body_text_color='#e2e8f0', body_text_color_subdued='#94a3b8',
    background_fill_primary='#0d1424', background_fill_secondary='#111a2e',
    block_background_fill='rgba(17, 26, 46, 0.72)', block_border_color='rgba(148, 163, 184, 0.12)',
    block_border_width='1px', block_shadow='0 10px 30px -12px rgba(0,0,0,0.65), 0 0 0 1px rgba(255,255,255,0.02) inset',
    block_label_background_fill='rgba(139, 92, 246, 0.14)', block_label_text_color='#c4b5fd',
    block_label_border_color='rgba(139, 92, 246, 0.25)', block_title_text_color='#e2e8f0',
    input_background_fill='#0a1120', input_border_color='rgba(148, 163, 184, 0.16)',
    input_border_color_focus=ACC1, input_shadow_focus=f'0 0 0 3px rgba(139, 92, 246, 0.25)',
    border_color_primary='rgba(148, 163, 184, 0.14)', border_color_accent=ACC1,
    color_accent=ACC1, color_accent_soft='rgba(139, 92, 246, 0.18)',
    checkbox_background_color='#0a1120', checkbox_background_color_selected=ACC1,
    checkbox_label_background_fill='#0f1729', checkbox_label_background_fill_selected='rgba(139, 92, 246, 0.22)',
    checkbox_label_border_color='rgba(148, 163, 184, 0.14)', checkbox_label_border_color_selected=ACC1,
    checkbox_label_text_color_selected='#ffffff',
    button_primary_background_fill=f'linear-gradient(135deg, {ACC1} 0%, #6366f1 50%, {ACC2} 100%)',
    button_primary_background_fill_hover=f'linear-gradient(135deg, #a78bfa 0%, #818cf8 50%, #67e8f9 100%)',
    button_primary_text_color='#ffffff', button_primary_border_color='transparent',
    button_primary_shadow='0 8px 24px -6px rgba(139, 92, 246, 0.55)',
    button_secondary_background_fill='#131c31', button_secondary_background_fill_hover='#1a2540',
    button_secondary_text_color='#e2e8f0', button_secondary_border_color='rgba(148, 163, 184, 0.18)',
    panel_background_fill='transparent', panel_border_color='transparent',
    table_even_background_fill='#0f1729', table_odd_background_fill='#0b1222',
    table_border_color='rgba(148, 163, 184, 0.10)', table_row_focus='rgba(139, 92, 246, 0.12)',
    shadow_drop='0 10px 30px -12px rgba(0,0,0,0.7)', shadow_drop_lg='0 20px 50px -20px rgba(0,0,0,0.8)',
)
import inspect as _inspect
_ok = set(_inspect.signature(theme.set).parameters)
theme = theme.set(**{k: v for k, v in _dark.items() if k in _ok},
                  **{k + '_dark': v for k, v in _dark.items() if k + '_dark' in _ok})

CSS = f"""
.gradio-container {{ max-width: 1320px !important; margin: auto !important;
  background: radial-gradient(1200px 600px at 10% -10%, rgba(139,92,246,0.18), transparent 60%),
              radial-gradient(900px 500px at 100% 0%, rgba(34,211,238,0.12), transparent 60%), #070b14 !important; }}
footer {{ display: none !important; }}
.hero {{ position: relative; padding: 28px 30px 24px; border-radius: 22px; margin-bottom: 8px;
  background: linear-gradient(160deg, rgba(23,32,58,0.95), rgba(11,17,32,0.95));
  border: 1px solid rgba(148,163,184,0.14);
  box-shadow: 0 30px 80px -30px rgba(0,0,0,0.9), 0 0 0 1px rgba(139,92,246,0.10), inset 0 1px 0 rgba(255,255,255,0.05); overflow: hidden; }}
.hero::before {{ content: ''; position: absolute; inset: -1px; border-radius: 22px; padding: 1px; pointer-events: none;
  background: linear-gradient(120deg, rgba(139,92,246,0.7), transparent 35%, transparent 65%, rgba(34,211,238,0.6));
  -webkit-mask: linear-gradient(#000 0 0) content-box, linear-gradient(#000 0 0); -webkit-mask-composite: xor; mask-composite: exclude; }}
.hero-top {{ display: flex; gap: 16px; align-items: center; }}
.logo {{ width: 52px; height: 52px; border-radius: 16px; display: grid; place-items: center; font-size: 26px; color: white;
  background: linear-gradient(135deg, {ACC1}, {ACC2}); box-shadow: 0 10px 30px -6px rgba(139,92,246,0.7); }}
.hero-title {{ font-size: 30px; font-weight: 800; letter-spacing: -0.02em; color: #f8fafc; line-height: 1.1; }}
.hero-title span {{ background: linear-gradient(90deg, {ACC1}, {ACC2}); -webkit-background-clip: text; background-clip: text; color: transparent; }}
.hero-sub {{ color: #94a3b8; font-size: 14.5px; margin-top: 4px; max-width: 760px; }}
.chips {{ display: flex; flex-wrap: wrap; gap: 8px; margin: 16px 0 18px; }}
.chip {{ font-family: 'JetBrains Mono', Consolas, monospace; font-size: 12px; color: #c4b5fd; padding: 5px 10px; border-radius: 999px;
  background: rgba(139,92,246,0.10); border: 1px solid rgba(139,92,246,0.28); }}
.stats {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 14px; }}
@media (max-width: 900px) {{ .stats {{ grid-template-columns: repeat(2, minmax(0, 1fr)); }} }}
.stat {{ padding: 16px 18px; border-radius: 16px; background: rgba(7,11,20,0.55); border: 1px solid rgba(148,163,184,0.12);
  box-shadow: 0 12px 30px -14px rgba(0,0,0,0.8), inset 0 1px 0 rgba(255,255,255,0.04); }}
.stat-t {{ font-size: 12px; text-transform: uppercase; letter-spacing: 0.08em; color: #94a3b8; font-weight: 600; }}
.stat-v {{ margin-top: 8px; display: flex; align-items: baseline; gap: 8px; font-variant-numeric: tabular-nums; }}
.stat-v .old {{ font-size: 17px; color: #64748b; text-decoration: line-through; text-decoration-color: rgba(100,116,139,0.6); }}
.stat-v .arrow {{ color: #475569; }}
.stat-v .new {{ font-size: 28px; font-weight: 800; background: linear-gradient(90deg, #c4b5fd, {ACC2}); -webkit-background-clip: text; background-clip: text; color: transparent; }}
.stat-s {{ margin-top: 4px; font-size: 12px; color: #64748b; }}
button[role="tab"] {{ font-weight: 600 !important; color: #94a3b8 !important; border-radius: 10px 10px 0 0 !important; }}
button[role="tab"][aria-selected="true"] {{ color: #f8fafc !important; border-bottom: 2px solid {ACC2} !important;
  background: linear-gradient(180deg, transparent, rgba(34,211,238,0.08)) !important; }}
.card {{ border-radius: 18px !important; padding: 6px !important; background: rgba(13,20,36,0.6) !important;
  border: 1px solid rgba(148,163,184,0.10) !important; box-shadow: 0 24px 60px -28px rgba(0,0,0,0.9) !important; }}
.out-base textarea, .out-lora textarea {{ font-size: 15.5px !important; line-height: 1.55 !important; min-height: 120px; }}
.out-base {{ border-top: 3px solid #64748b !important; }}
.out-lora {{ border-top: 3px solid {ACC2} !important; box-shadow: 0 18px 50px -22px rgba(34,211,238,0.45) !important; }}
.out-lora label span, .out-lora .block-label {{ color: #67e8f9 !important; }}
.info textarea {{ font-family: 'JetBrains Mono', Consolas, monospace !important; font-size: 13px !important; color: #a5b4fc !important; }}
.run-btn {{ height: 52px !important; font-size: 16px !important; font-weight: 700 !important; letter-spacing: 0.01em;
  transition: transform .12s ease, box-shadow .2s ease !important; }}
.run-btn:hover {{ transform: translateY(-1px); box-shadow: 0 14px 34px -8px rgba(139,92,246,0.75) !important; }}
.section-note {{ color: #94a3b8; font-size: 13.5px; }}
.section-note strong {{ color: #e2e8f0; }}
.vs {{ display: flex; align-items: center; justify-content: center; gap: 10px; color: #64748b; font-size: 12px;
  text-transform: uppercase; letter-spacing: 0.14em; margin: 2px 0 -4px; }}
.vs::before, .vs::after {{ content: ''; height: 1px; flex: 1; background: linear-gradient(90deg, transparent, rgba(148,163,184,0.25), transparent); }}
"""
FORCE_DARK = "() => { document.body.classList.add('dark'); document.documentElement.style.colorScheme = 'dark'; }"

# ---------------- arayuz ----------------
with gr.Blocks(title='SpeechLabAI', theme=theme, css=CSS, js=FORCE_DARK) as demo:
    gr.HTML(headline())
    with gr.Tab('🎙  Canlı test'):
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes='card'):
                lang = gr.Radio(list(LANG), value='Türkçe', label='Dil')
                sent = gr.Dropdown(['(serbest konuşma)'] + SENTENCES['tr'], value='(serbest konuşma)',
                                   label='Okunacak cümle — seçince doğru metin otomatik dolar')
                audio = gr.Audio(sources=['microphone', 'upload'], type='numpy', label='Ses · mikrofon veya dosya')
                noise = gr.Radio(list(NOISE), value='Yok (temiz)', label='Yapay gürültü (SNR)')
                ft = gr.Dropdown(list(ADAPTERS), value=DEFAULT_FT, label='İnce ayarlı model · hazır modelle karşılaştırılır')
                ref = gr.Textbox(label='Doğru metin · WER hesaplanır ve kaydedilir', lines=2)
                btn = gr.Button('▶  Metne dönüştür', variant='primary', elem_classes='run-btn')
            with gr.Column(scale=6, elem_classes='card'):
                ob = gr.Textbox(label='Hazır Whisper Small', lines=5, elem_classes='out-base', show_copy_button=True)
                gr.HTML('<div class="vs">karşılaştırma</div>')
                ol = gr.Textbox(label='İnce ayarlı model (seçilen)', lines=5, elem_classes='out-lora', show_copy_button=True)
                oi = gr.Textbox(label='Ölçümler', lines=4, elem_classes='info')
        lang.change(sentence_choices, lang, sent)
        sent.change(pick_sentence, sent, ref)
        btn.click(live, [audio, lang, noise, ref, ft], [ob, ol, oi])

    with gr.Tab('🧪  Hazır örnekler'):
        gr.HTML('<div class="section-note">Bağımsız Test-2 kümesinden seçilmiş kayıtlar. Gürültü, değerlendirmedeki ile '
                '<strong>birebir aynı</strong> şekilde eklenir — tekrar döngüsü vakalarında hazır modelin aynı ifadeyi yinelediği görülür.</div>')
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes='card'):
                ex = gr.Dropdown(list(EXAMPLES), value=next(iter(EXAMPLES), None), label='Örnek kayıt')
                ex_audio = gr.Audio(type='filepath', label='Kayıt (temiz hali)', interactive=False)
                with gr.Row():
                    ex_lang = gr.Textbox(label='Dil', interactive=False, scale=1)
                    ex_noise = gr.Radio(list(NOISE), value='Yok (temiz)', label='Gürültü', scale=4)
                ex_ref = gr.Textbox(label='Doğru metin', lines=3, interactive=False)
                ex_ft = gr.Dropdown(list(ADAPTERS), value=DEFAULT_FT, label='İnce ayarlı model')
                ex_btn = gr.Button('▶  Çalıştır', variant='primary', elem_classes='run-btn')
            with gr.Column(scale=6, elem_classes='card'):
                eb = gr.Textbox(label='Hazır Whisper Small', lines=6, elem_classes='out-base')
                gr.HTML('<div class="vs">karşılaştırma</div>')
                el = gr.Textbox(label='İnce ayarlı model (seçilen)', lines=6, elem_classes='out-lora')
                ei = gr.Textbox(label='Ölçümler', lines=4, elem_classes='info')
        ex.change(load_example, ex, [ex_audio, ex_ref, ex_noise, ex_lang])
        ex_btn.click(run_example, [ex, ex_noise, ex_ft], [eb, el, ei])
        demo.load(load_example, ex, [ex_audio, ex_ref, ex_noise, ex_lang])

    with gr.Tab('📊  Sonuçlar'):
        with gr.Column(elem_classes='card'):
            gr.HTML('<div class="section-note"><strong>Bağımsız Test-2 (200 kayıt)</strong> — dört model, gürültü koşullarına göre genel WER/CER (%).</div>')
            t1 = gr.Dataframe(interactive=False, wrap=True)
        with gr.Column(elem_classes='card'):
            gr.HTML('<div class="section-note"><strong>Model karşılaştırmaları</strong> — genel WER farkı (puan; pozitif: sağdaki model daha iyi) ve '
                    '30 karşılaştırma için Bonferroni düzeltmeli bootstrap aralığı.</div>')
            t3 = gr.Dataframe(interactive=False, wrap=True)
        with gr.Row(equal_height=False):
            with gr.Column(scale=5, elem_classes='card'):
                gr.HTML('<div class="section-note"><strong>Whisper vs Vosk</strong> — temiz, Bağımsız Test-1 (Test-2 ile karşılaştırılmaz)</div>')
                t2 = gr.Dataframe(interactive=False)
            with gr.Column(scale=5, elem_classes='card'):
                gr.HTML('<div class="section-note"><strong>Mikrofon testi</strong> — logs/mic_test_v3.csv</div>')
                ms = gr.Textbox(lines=8, show_label=False, elem_classes='info')
                gr.Button('↻  Yenile', variant='secondary').click(mic_summary, None, ms).then(results_tables, None, [t1, t3, t2])
        with gr.Column(elem_classes='card'):
            gr.Gallery(value=figures(), label='Grafikler', columns=3, height='auto', object_fit='contain')
        demo.load(results_tables, None, [t1, t3, t2]).then(mic_summary, None, ms)

demo.launch(server_name='127.0.0.1', server_port=7860, inbrowser=True)
