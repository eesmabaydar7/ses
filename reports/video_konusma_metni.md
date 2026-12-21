# SpeechLabAI — 10 dakikalık video: konuşma metni ve demo akışı

Toplam süre ≈ 10 dk. Köşeli parantez içindeki süreler yaklaşıktır. Sayılar V3 raporundaki ve `verify_report_v3.py` ile doğrulanmış değerlerdir.
Konuşmacılar: **E** = Esma Baydar, **M** = Muhammed Mustafa Özcan (dağılımı isteğinize göre değiştirin).

---

## 1. Giriş ve problem [0:00–1:00] — E

> Merhaba, biz Gazi Üniversitesi’nden Esma Baydar ve Muhammed Mustafa Özcan. Ses İşleme dersinin 3. projesinde konuşma tanıma üzerine çalıştık.
> Whisper gibi çok dilli modeller İngilizcede çok iyi, ama Türkçede hata oranı yaklaşık iki katı: ilk test kümemizde hazır Whisper Small Türkçede yüzde 15,2, İngilizcede yüzde 7,6 kelime hata oranı verdi.
> Bunun nedeni yalnızca Türkçenin eklemeli yapısı değil; Whisper'ın eğitim verisinde İngilizce için yaklaşık 438 bin saat, Türkçe için yaklaşık 4,3 bin saat var.
> Amacımız şuydu: tek bir dizüstü bilgisayarın 6 GB'lık ekran kartıyla Whisper'ı Türkçe ve İngilizce için iyileştirebilir miyiz, ve bunu abartmadan, doğru ölçebilir miyiz?

**Ekran:** Raporun başlık sayfası → Giriş'teki araştırma soruları.

## 2. Yöntem [1:00–3:00] — M

> Whisper Small modelini LoRA ile ince ayardan geçirdik. LoRA'da ana ağırlıklar donuk kalıyor; yalnızca dikkat katmanlarına eklenen küçük matrisleri eğitiyoruz. Rank 32'de bu, modelin yüzde 1,44'ü — 3,5 milyon parametre.
> Veri olarak Google FLEURS'un Türkçe ve İngilizce bölümlerini kullandık. Çalışma iki aşamalı:
> Birinci aşamada 2.000 kayıtla rank, öğrenme oranı ve hedef metin biçimini denedik. Ham metinle, yani büyük harf ve noktalama korunarak eğitmek yüzde 5 daha iyi sonuç verdi. Seçtiğimiz modele E5 diyoruz.
> İkinci aşamada iki soru sorduk: veriyi 5.120 kayda çıkarmak işe yarar mı — bu E6; ve aynı verinin yaklaşık yarısına 5 ile 20 dB arası beyaz gürültü ekleyerek eğitmek gürültüye dayanıklılığı artırır mı — bu E7. E6 ile E7 arasındaki tek fark gürültü artırımı.
> Model seçimini yalnızca 80 kayıtlık doğrulama kümesiyle yaptık. Sonuçları, hiçbir seçimde kullanmadığımız iki ayrı 200 kayıtlık test kümesinde raporladık. Farkların anlamlılığını eşleştirilmiş bootstrap ve 30 karşılaştırma için Bonferroni düzeltmesiyle test ettik.

**Ekran:** Şekil 1 (mimari) → Tablo 4 (E5/E6/E7) → Şekil 2 (veri dağılımı).

## 3. Sonuçlar [3:00–6:30] — E ve M

**3a. Temiz ses [3:00–3:45] — E**
> Temiz seste dört modelin hata oranı yüzde 11,0 ile 11,3 arasında. Fark küçük ve istatistiksel olarak anlamlı değil. Bunu açıkça söylüyoruz: temiz seste iyileşme gösterdiğimizi iddia etmiyoruz. İngilizce performansında da bir kayıp görmedik.

**Ekran:** Tablo 14, temiz satırı.

**3b. Veri ölçekleme [3:45–4:30] — M**
> Kayıt sayısını 2,56 katına çıkarmak hiçbir koşulda anlamlı kazanç sağlamadı. Bunun olası bir nedeni, FLEURS'ta aynı cümlenin farklı kişilerce okunması: kayıt sayısı yüzde 156 artarken farklı cümle sayısı yalnızca yüzde 44 arttı. Bunu kanıtlanmış bir neden olarak değil, olası bir açıklama olarak sunuyoruz.

**Ekran:** Şekil 2a → Şekil 9 (doğrulama WER eğrileri).

**3c. Gürültü [4:30–6:00] — E**
> Asıl fark gürültüde ortaya çıktı. 0 dB'de, yani konuşma ile gürültü eşit güçteyken, hazır model yüzde 64,3 hata yaptı; gürültüyle eğitilen E7 yüzde 51,0.
> En önemli karşılaştırma E6 ile E7: tek fark gürültü artırımı ve E7, 5 dB'de 2,2 puan, 0 dB'de 4,2 puan daha iyi. Bu iki fark Bonferroni düzeltmesinden sonra da anlamlı.
> İlginç olan, eğitimde en düşük 5 dB görmesine rağmen en büyük kazancın 0 dB'de olması.

**Ekran:** Şekil 10 (SNR–WER) → Tablo 15 → Şekil 11 (forest plot: renkli çizgiler anlamlı olanlar).

**3d. Hata türleri [6:00–6:30] — M**
> Hazır model gürültüde sık sık aynı ifadeyi döngü halinde tekrarlıyor. Bir Türkçe örnekte 20 kelimelik cümle için 181 kelime üretip "bir şey yapmak için" ifadesini 44 kez yineledi. İnce ayarlı modellerde böyle bir döngü hiç görülmedi; E7, 0 dB'de ekleme hatalarını yüzde 54 azalttı.

**Ekran:** Tablo 17 (örnekler) → Şekil 13.

## 4. Canlı demo [6:30–8:45] — M (ekran kaydı)

Önceden: `.\.venv\Scripts\Activate.ps1`, `python app.py` (modeller yüklenene kadar bekleyin, tarayıcıda http://127.0.0.1:7860).

1. **Başlık kartları** [15 sn]: "Temiz seste 11,29 → 11,03; 0 dB'de 64,3 → 51,0; tekrar döngüsü 5 → 0. Bunlar Test-2 dosyalarından okunuyor."
2. **Hazır örnekler** sekmesi [60 sn]: "TR · tekrar döngüsü vakası (0 dB)" seç → Çalıştır. Hazır modelin döngüsünü ve uyarıyı, E7'nin çıktısını göster. Sonra aynı kaydı "Yok (temiz)" ile çalıştır: iki model de iyi.
3. **Canlı test** [60 sn]: Dil Türkçe, "Okunacak cümle" listesinden bir cümle seç, mikrofonla oku → Metne dönüştür. WER'ler "Ölçümler" kutusunda. Ardından aynı kaydı "5 dB" gürültüyle tekrar çalıştır. İsterseniz model listesinden E6'ya geçip farkı gösterin (ilk geçişte model yüklenirken birkaç saniye bekleyin).
4. **Sonuçlar** sekmesi [15 sn]: Test-2 tablosu ve anlamlı karşılaştırmalar ("Anlamlı: evet" satırları).

> Not: Uygulamada varsayılan model E7; bu, gürültülü kullanım için bir tercih. Test-2 sonuçları görüldükten sonra yapıldığı için raporladığımız test sonuçlarını etkilemiyor.

## 5. Sınırlılıklar ve sonuç [8:45–10:00] — E

> Sınırlılıklarımız: test kümelerimiz 200 kayıt; her deneyi tek tohumla yaptık; gürültü sentetik beyaz gürültü ve E7 eğitimde de aynı türü gördü, bu yüzden gerçek ortam gürültüsüne doğrudan genellenemez; veriler okuma konuşması.
> Sonuç olarak: 6 GB'lık bir dizüstü GPU'da her eğitim 70–91 dakika sürdü ve tepe GPU belleği yaklaşık 3,8 GiB'ta kaldı. Temiz seste kazanç sınırlı, ama gürültü altında, özellikle hedefli gürültü artırımıyla, anlamlı bir iyileşme elde ettik. Bu ölçekte veri miktarını artırmaktan çok hedefli artırım işe yaradı.
> Raporumuzdaki tüm sayıları deney dosyalarından yeniden hesaplayan bir betik hazırladık; 630 kontrolün tamamı geçti.
> Gelecekte gerçek ortam gürültüleriyle ve farklı tohumlarla tekrarlı deneyler yapmayı planlıyoruz. Teşekkürler.

**Ekran:** Raporun Sonuç bölümü → `reports/dogrulama_sonucu_v3.txt` son satırı.

---

### Çekim kontrol listesi
- [ ] `python app.py` çekimden önce açık ve modeller yüklü (ilk yükleme ~1 dk).
- [ ] Mikrofon izni tarayıcıda verilmiş; sessiz oda.
- [ ] Rapor PDF'i ve şekiller ayrı bir pencerede açık.
- [ ] Süre: her bölümün sonunda saati kontrol edin; demo en uzun bölüm.
