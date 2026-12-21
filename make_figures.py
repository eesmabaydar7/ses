"""SpeechLabAI - rapor ve video icin grafikler. Sadece mevcut JSON dosyalarini okur.

Kullanim:
  python make_figures.py --fresh experiments/final_fresh_test --out figures/final
--fresh verilmezse sadece egitim/hiperparametre grafikleri cizilir.
"""
import argparse, json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

p = argparse.ArgumentParser()
p.add_argument('--fresh', default=None)
p.add_argument('--out', default='figures/final')
a = p.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
E = Path('experiments')
J = lambda f: json.loads(Path(f).read_text(encoding='utf-8'))
def savefig(name):
    plt.tight_layout(); plt.savefig(out / name, dpi=200); plt.close(); print('->', out / name)

base = J(E / 'advanced_baseline/baseline.json')['metrics']
runs = {  # etiket: (klasor, rank)
    'Raw r8 LR1e-5': ('advanced_raw_r8_lr1e5_v2', 8),
    'Raw r16 LR1e-5': ('advanced_raw_r16_lr1e5', 16),
    'Raw r16 LR5e-6': ('advanced_raw_r16_lr5e6', 16),
    'Normalized r16 LR1e-5': ('advanced_normalized_r16_lr1e5', 16),
    'Raw r32 LR1e-5': ('advanced_raw_r32_lr1e5_v2', 32),
}
hist = {k: J(E / d / 'training_history.json') for k, (d, _) in runs.items()}
best = {k: J(E / d / 'best_validation.json') for k, (d, _) in runs.items()}

# 1) Secilen model: epoch bazinda loss ve validation WER
h = hist['Raw r32 LR1e-5']; ep = [x['epoch'] for x in h]
fig, ax = plt.subplots(1, 2, figsize=(11, 4))
ax[0].plot(ep, [x['train_loss'] for x in h], 'o-', label='Train loss')
ax[0].plot(ep, [x['validation_loss'] for x in h], 's-', label='Validation loss')
ax[0].set_xlabel('Epoch'); ax[0].set_ylabel('Loss'); ax[0].set_title('LoRA r32 (raw, LR 1e-5): kayıp'); ax[0].legend()
ax[1].plot(ep, [100 * x['metrics']['all']['wer'] for x in h], 'o-', color='C2', label='LoRA r32')
ax[1].axhline(100 * base['all']['wer'], ls='--', color='gray', label='Baseline (eğitimsiz)')
b = best['Raw r32 LR1e-5']['epoch']
ax[1].scatter([b], [100 * best['Raw r32 LR1e-5']['metrics']['all']['wer']], s=120, facecolors='none', edgecolors='red', label=f'Seçilen (E{b})')
ax[1].set_xlabel('Epoch'); ax[1].set_ylabel('Validation WER (%)'); ax[1].set_title('Validation WER (80 kayıt)'); ax[1].legend()
savefig('01_r32_loss_wer_epoch.png')

# 2) Tum gelismis deneylerde epoch-WER
plt.figure(figsize=(7.5, 4.5))
for k, hh in hist.items():
    plt.plot([x['epoch'] for x in hh], [100 * x['metrics']['all']['wer'] for x in hh], 'o-', ms=3, label=k)
plt.axhline(100 * base['all']['wer'], ls='--', color='gray', label='Baseline')
plt.xlabel('Epoch'); plt.ylabel('Validation WER (%)'); plt.title('Hiperparametre deneyleri: epoch bazında WER'); plt.legend(fontsize=8)
savefig('02_tum_deneyler_epoch_wer.png')

# 3) En iyi validation WER/CER karsilastirmasi (baseline dahil)
labels = ['Baseline'] + list(runs)
wers = [100 * base['all']['wer']] + [100 * best[k]['metrics']['all']['wer'] for k in runs]
cers = [100 * base['all']['cer']] + [100 * best[k]['metrics']['all']['cer'] for k in runs]
fig, ax = plt.subplots(figsize=(10, 4.5)); x = range(len(labels)); w = 0.38
b1 = ax.bar([i - w/2 for i in x], wers, w, label='WER'); b2 = ax.bar([i + w/2 for i in x], cers, w, label='CER')
ax.bar_label(b1, fmt='%.2f', fontsize=7); ax.bar_label(b2, fmt='%.2f', fontsize=7)
ax.set_xticks(list(x)); ax.set_xticklabels(labels, rotation=20, ha='right', fontsize=8)
ax.set_ylabel('%'); ax.set_title('En iyi epoch validation sonuçları (düşük = iyi)'); ax.legend()
savefig('03_validation_karsilastirma.png')

# 4) Rank: egitilebilir parametre vs validation WER (Whisper Small q/v: 72 modul x 1536 x r)
ranks = [('Raw r8 LR1e-5', 8), ('Raw r16 LR1e-5', 16), ('Raw r32 LR1e-5', 32)]
params = [72 * 1536 * r for _, r in ranks]
fig, ax1 = plt.subplots(figsize=(6, 4))
ax1.bar([str(r) for _, r in ranks], [p_ / 1e6 for p_ in params], color='C0', alpha=.6)
ax1.set_xlabel('LoRA rank'); ax1.set_ylabel('Eğitilebilir parametre (milyon)')
ax2 = ax1.twinx(); ax2.plot([str(r) for _, r in ranks], [100 * best[k]['metrics']['all']['wer'] for k, _ in ranks], 'o-', color='C3')
ax2.set_ylabel('En iyi validation WER (%)', color='C3'); ax1.set_title('LoRA rank etkisi')
savefig('04_rank_parametre_wer.png')

# 5) Raw vs normalized hedef metin (dil bazinda)
fig, ax = plt.subplots(figsize=(6, 4)); langs = ['tr', 'en', 'all']; w = 0.38
r_ = [100 * best['Raw r16 LR1e-5']['metrics'][l]['wer'] for l in langs]
n_ = [100 * best['Normalized r16 LR1e-5']['metrics'][l]['wer'] for l in langs]
ax.bar_label(ax.bar([i - w/2 for i in range(3)], n_, w, label='Normalized'), fmt='%.2f', fontsize=8)
ax.bar_label(ax.bar([i + w/2 for i in range(3)], r_, w, label='Raw'), fmt='%.2f', fontsize=8)
ax.set_xticks(range(3)); ax.set_xticklabels(['Türkçe', 'İngilizce', 'Genel']); ax.set_ylabel('Validation WER (%)')
ax.set_title('Eğitim hedef metni: raw vs normalized (r16, LR 1e-5)'); ax.legend()
savefig('05_raw_vs_normalized.png')

if a.fresh:
    F = J(Path(a.fresh) / 'fresh_test_results.json'); R, B = F['results'], F['bootstrap']
    conds = [c for c in R['baseline'] if c != 'peak_allocated_mib']
    # 6) Fresh test temiz: dil bazinda WER + bootstrap %95 GA
    if 'clean' in conds:
        fig, ax = plt.subplots(figsize=(6.5, 4)); w = 0.38
        for j, (kind, name) in enumerate([('baseline', 'Baseline'), ('lora', 'LoRA r32')]):
            vals = [100 * R[kind]['clean']['metrics'][l]['wer'] for l in langs]
            ci = [B['clean'][l][f'{kind}_wer_ci95'] for l in langs]
            err = [[v - 100 * c[0] for v, c in zip(vals, ci)], [100 * c[1] - v for v, c in zip(vals, ci)]]
            bars = ax.bar([i + (j - .5) * w for i in range(3)], vals, w, yerr=err, capsize=4, label=name)
            ax.bar_label(bars, fmt='%.2f', fontsize=8, padding=8)
        ax.set_xticks(range(3)); ax.set_xticklabels(['Türkçe', 'İngilizce', 'Genel']); ax.set_ylabel('WER (%)')
        ax.set_title('Bağımsız fresh test (200 kayıt), %95 bootstrap GA'); ax.legend()
        savefig('06_fresh_test_wer.png')
    # 7) Gurultu: SNR'ye gore WER
    noise = [c for c in ['clean', '20', '10', '5', '0'] if c in conds]
    if len(noise) > 1:
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        xl = ['Temiz' if c == 'clean' else f'{c} dB' for c in noise]
        for i, l in enumerate(['tr', 'en']):
            for kind, name, st in [('baseline', 'Baseline', 'o--'), ('lora', 'LoRA r32', 's-')]:
                ax[i].plot(xl, [100 * R[kind][c]['metrics'][l]['wer'] for c in noise], st, label=name)
            ax[i].set_title(('Türkçe' if l == 'tr' else 'İngilizce') + ': SNR’ye göre WER'); ax[i].set_xlabel('Gürültü (beyaz Gauss, SNR)')
            ax[i].set_ylabel('WER (%)'); ax[i].legend()
        savefig('07_gurultu_snr_wer.png')
    # 8) RTF
    if 'clean' in conds:
        fig, ax = plt.subplots(figsize=(5.5, 4))
        vals = [R[k]['clean']['metrics']['all']['rtf_generation'] for k in ('baseline', 'lora')]
        ax.bar_label(ax.bar(['Baseline', 'LoRA r32 (merged)'], vals, color=['C0', 'C1']), fmt='%.4f')
        ax.set_ylabel('RTF (yalnız generation)'); ax.set_title('Hız: Real-Time Factor (düşük = hızlı)')
        savefig('08_rtf.png')
