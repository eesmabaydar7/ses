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

- FLEURS: CC BY 4.0, Hugging Face `google/fleurs` (tr_tr, en_us). Ses dosyaları depoda/teslim paketinde yoktur.
- Whisper: MIT lisansı (OpenAI).
- Vosk modelleri: alphacephei.com/vosk/models adresindeki lisans koşullarıyla.

## Klasör yapısı

```
data/expanded/*/*/manifest.json     Aşama 1 kümeleri (eğitim, doğrulama, eski test, Test-1)
data/full_raw/*/*/manifest.json     Aşama 2 kümeleri (eğitim 5.120, doğrulama, Test-2)
experiments/                        eğitim geçmişleri, en iyi doğrulama sonuçları, adaptörler, test çıktıları
figures/final, figures/v3           rapor grafikleri
reports/                            rapor (docx/pdf), doğrulama çıktısı, video konuşma metni
```
