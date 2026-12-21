# SpeechLabAI — Whisper Small + LoRA ile Türkçe–İngilizce Konuşma Tanıma

Ses İşleme Projeleri 2026–2027 (Lisansüstü), Proje 3: Konuşma Tanıma (Speech-to-Text).
Yazarlar: Esma Baydar, Muhammed Mustafa Özcan (Gazi Üniversitesi) · Danışman: Dr. Saadin Oyucu

OpenAI Whisper Small modeli, LoRA ile Türkçe ve İngilizce için 6 GB VRAM'li bir dizüstü GPU'da
(RTX 4050) ince ayardan geçirilmiştir. Veri miktarının ve gürültü artırımlı eğitimin etkisi,
seçimde kullanılmamış iki bağımsız test kümesinde ölçülmüştür. Ayrıntılar: `reports/` altındaki V3 raporu.

## Modeller

| Model | Eğitim verisi | Gürültü artırımı | Adaptör |
|---|---|---|---|
| Hazır | – | – | `openai/whisper-small` |
| E5 | 2.000 kayıt (6,1 sa) | yok | `experiments/advanced_raw_r32_lr1e5_v2/adapter` |
| E6 | 5.120 kayıt (15,7 sa) | yok | `experiments/v3_full_r32_lr1e5/adapter` |
| E7 | 5.120 kayıt (15,7 sa) | %50 kayıt, 5–20 dB AWGN | `experiments/v3_noise_r32_lr1e5/adapter` |

Tümü LoRA r32 (q_proj, v_proj), α = 64, LR 1e-5, ham transkripsiyon; 3.538.944 eğitilebilir parametre (%1,44).

## Nihai sonuçlar (Bağımsız Test-2, 200 kayıt, genel WER %)

| Koşul | Hazır | E5 | E6 | E7 |
|---|---:|---:|---:|---:|
| Temiz | 11,29 | 11,01 | 11,15 | 11,03 |
| 20 dB | 14,00 | 13,76 | 14,03 | 13,31 |
| 10 dB | 27,70 | 22,04 | 22,85 | 21,68 |
| 5 dB | 35,25 | 35,32 | 35,11 | 32,95 |
| 0 dB | 64,27 | 54,00 | 55,20 | 50,98 |

Temiz seste farklar anlamlı değildir. Gürültü artırımı (E6→E7) 5 dB ve 0 dB'de, 30 karşılaştırma için
Bonferroni düzeltmeli bootstrap aralıklarına göre anlamlıdır. Gürültü sentetik beyaz Gauss gürültüsüdür.

## Kurulum

Python 3.11, CUDA destekli GPU (değerlendirme ve eğitim için).

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
```

## Veri seti (FLEURS)

Veri: Google FLEURS, Hugging Face `google/fleurs`, yapılandırmalar `tr_tr` ve `en_us` (CC BY 4.0).
Tüm kayıtlar 16 kHz, tek kanal, en fazla 30 sn; float32 WAV olarak saklanır.

Depoda **yalnızca manifest dosyaları** vardır (`data/**/manifest.json`); ses dosyaları (~3,9 GB) GitHub
sınırları nedeniyle depoda yoktur. Her manifest satırı şu alanları içerir:

| Alan | Açıklama |
|---|---|
| `path` | WAV dosyasının depo içindeki yolu |
| `text` | FLEURS `transcription` (küçük harfli, noktalamasız) |
| `raw_text` | FLEURS `raw_transcription` (büyük harf ve noktalamalı; ham eğitimde kullanılan) — `expanded_raw`, `full_raw` |
| `lang`, `id` | dil (`tr`/`en`) ve FLEURS cümle kimliği |
| `seconds` | süre (sn) |
| `sha256` | float32 ses dizisinin özeti — yalnızca `full_raw` |

### Sesleri geri yükleme

Ses dosyalarını manifest'lerdeki yollara birebir aynı içerikle indirmek için (FLEURS id + metin + örnek
sayısı ile eşlenir, `full_raw` kayıtları sha256 ile doğrulanır; var olan dosyalara dokunulmaz):

```powershell
python restore_data.py --check                                         # eksikleri listeler, indirmez
python restore_data.py --only full_raw/tr/holdout full_raw/en/holdout  # yalnızca Test-2 (uygulama ve final_eval_v3 için yeterli)
python restore_data.py --only expanded/tr/fresh_test expanded/en/fresh_test  # Test-1 (final_eval, vosk_eval)
python restore_data.py                                                 # tüm kümeler (~3,9 GB; eğitimleri yeniden çalıştırmak için)
```

Hugging Face erişimi gerekir (ilk çalıştırmada FLEURS arşivleri indirilir). `prepare_*.py` / `expand_data.py`
betikleri veri kümelerini ilk kez oluşturan betiklerdir; manifest'ler zaten depoda olduğu için yeniden
çalıştırılmaları gerekmez (`prepare_full.py`, `data/full_raw` varsa çalışmayı reddeder).

### Kümeler

| Klasör | Dil başına kayıt (tr / en) | Kullanım |
|---|---|---|
| `data/prepared/{lang}/{train,validation,test}` | 300 / 40 / 100 | ilk deneyler (lora_v1–v6) |
| `data/expanded/{lang}/train` | 1.000 | Aşama 1 eğitimi (E5: iki dil, 2.000 kayıt, 6,1 sa) |
| `data/expanded/{lang}/validation`, `test` | 40, 100 | Aşama 1 doğrulama ve eski test (`prepared` ile aynı) |
| `data/expanded/{lang}/fresh_test` | 100 | **Bağımsız Test-1** (200 kayıt; Whisper vs Vosk) |
| `data/expanded_raw/{lang}/{train,validation}` | 1.000 / 40 | `expanded` + `raw_text` (ham transkripsiyonla eğitim) |
| `data/full_raw/{lang}/train` | 2.524 / 2.596 | Aşama 2 eğitimi (E6, E7: 5.120 kayıt, 15,7 sa) |
| `data/full_raw/{lang}/validation` | 40 / 40 | Aşama 2 doğrulama |
| `data/full_raw/{lang}/holdout` | 100 / 100 | **Bağımsız Test-2** (200 kayıt; nihai sonuçlar) |

Test-1 ve Test-2 FLEURS `test` bölümünden, eğitim kümeleri `train` bölümünden alınmıştır. Kümeler arasında
normalize metin örtüşmesi yoktur (`expand_data.py`, `prepare_full.py` bunu denetler); `full_raw` ayrıca ses
özeti (sha256) ile yinelenen kayıtları dışlar. Özet: `data/full_raw/summary.json`.

## Vosk modelleri

Karşılaştırma için kullanılan Vosk (Kaldi tabanlı) small modelleri depodadır, ayrıca indirmeye gerek yoktur:

| Dil | Klasör | Boyut |
|---|---|---|
| Türkçe | `models/vosk-model-small-tr-0.3` | 56 MB |
| İngilizce | `models/vosk-model-small-en-us-0.15` | 68 MB |

Kaynak: https://alphacephei.com/vosk/models (Apache 2.0). Vosk CPU'da çalışır (`pip install vosk`,
`requirements.txt` içinde). `vosk_eval.py` bu yolları varsayılan kullanır (`--tr_model`, `--en_model` ile
değiştirilebilir) ve Test-1 seslerini gerektirir:

```powershell
python restore_data.py --only expanded/tr/fresh_test expanded/en/fresh_test
python vosk_eval.py --run vosk_fresh_test_yeni --whisper experiments/final_fresh_test
```

Raporda kullanılan Vosk sonuçları `experiments/vosk_fresh_test_laptop` altındadır (uygulamanın "Whisper vs
Vosk" sekmesi buradan okur). Not: Vosk sayıları kelimeyle yazar (45 → "forty five"); referansta rakam varsa
Vosk WER'i bir miktar cezalandırılır.

## Çalıştırma sırası

| Adım | Komut | Çıktı |
|---|---|---|
| Aşama 1 verisi | `prepare_data.py` → `expand_data.py` → `prepare_raw.py` (sırasıyla) | `data/expanded`, `data/expanded_raw` |
| Aşama 1 eğitimleri (E5 dahil) | `python train_advanced.py --mode train --run advanced_raw_r32_lr1e5_v2 --text raw --rank 32 --lr 0.00001` | `experiments/advanced_*` |
| Test-1 değerlendirmesi | `python final_eval.py --run final_fresh_test` | `experiments/final_fresh_test` |
| Vosk (Test-1) | `python vosk_eval.py --run vosk_fresh_test_laptop --whisper experiments/final_fresh_test` | `experiments/vosk_fresh_test_laptop` |
| Aşama 2 verisi | `python prepare_full.py` | `data/full_raw` |
| E6 | `python train_v3.py --mode train --run v3_full_r32_lr1e5 --text raw --batch 4 --rank 32 --precision bf16 --lr 0.00001 --epochs 15 --patience 4` | `experiments/v3_full_r32_lr1e5` |
| E7 | `python train_noise.py --mode train --run v3_noise_r32_lr1e5 --text raw --batch 4 --rank 32 --precision bf16 --lr 0.00001 --epochs 15 --patience 4` | `experiments/v3_noise_r32_lr1e5` |
| Test-2 (4 model) | `python final_eval_v3.py --run v3_final_holdout --bootstrap 20000` | `experiments/v3_final_holdout` |
| Grafikler | `python make_figures.py --fresh experiments/final_fresh_test`, `python make_figures_v3.py` | `figures/final`, `figures/v3` |
| Rapor doğrulama | `python verify_report_v3.py` | `reports/dogrulama_sonucu_v3.txt` |
| Uygulama | `python app.py` | http://127.0.0.1:7860 |

Deney klasörleri üzerine yazılmaz (`exist_ok=False`); var olan bir klasör adıyla eğitim başlatılmaz.

## Doğrulama

`verify_report_v3.py`, rapordaki sayısal değerleri JSON/CSV/manifest dosyalarından yeniden hesaplar ve
rapordaki değerlerle karşılaştırır (bootstrap aralıkları aynı tohumla yeniden üretilir). Hiçbir deney
dosyasını değiştirmez. Beklenen çıktı: `TOPLAM: 630 kontrol, 630 doğru, 0 hatalı`.

## Uygulama

`python app.py` — Gradio arayüzü: canlı test (mikrofon/dosya), Test-2'den hazır örnekler ve sonuçlar.
Hazır model ile seçilen ince ayarlı model (varsayılan E7) aynı sesi çözer. Mikrofon testleri
`logs/mic_test_v3.csv` dosyasına eklenir. Model olmadan arayüzü denemek için: `$env:SPEECHLAB_NO_MODELS=1; python app.py`.

## Lisanslar ve veri

- FLEURS: CC BY 4.0, Hugging Face `google/fleurs` (tr_tr, en_us). Ses dosyaları depoda yoktur; `restore_data.py` ile indirilir.
- Whisper: MIT lisansı (OpenAI).
- Vosk modelleri (`models/vosk-model-small-*`): Apache 2.0, alphacephei.com/vosk/models.

## Klasör yapısı

```
data/prepared/*/*/manifest.json     ilk kümeler (300/40/100, lora_v1–v6)
data/expanded/*/*/manifest.json     Aşama 1 kümeleri (eğitim, doğrulama, eski test, Test-1)
data/full_raw/*/*/manifest.json     Aşama 2 kümeleri (eğitim 5.120, doğrulama, Test-2)
data/expanded_raw/*/*/manifest.json Aşama 1 eğitim/doğrulama + raw_text
models/vosk-model-small-*           Vosk karşılaştırma modelleri (tr, en)
restore_data.py                     ses dosyalarını FLEURS'tan manifest yollarına geri yükler
experiments/                        eğitim geçmişleri, en iyi doğrulama sonuçları, adaptörler, test çıktıları
figures/final, figures/v3           rapor grafikleri
reports/                            rapor (docx/pdf), doğrulama çıktısı, video konuşma metni
```
