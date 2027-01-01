# Proje çalışma kuralları

- Geliştirme sırasını `ML-Dynamic-Hybrid-Active-Learning` 23 fazlık proje geliştirme rehberindeki fazlara göre takip et. Çalışmaya başlamadan önce `README.md` ve depo içeriğinden projenin ulaştığı adımı kontrol et. Çalışmayı istenen faz veya alt adım kapsamında tut; istenmeden sonraki faza geçme.
- Kod, yapılandırma, bağımlılık, veri, deney, sonuç, test ve dokümantasyon dahil projede yapılan her değişiklikte `README.md` dosyasını aynı çalışma kapsamında güncelle. `README.md` güncellenmeden işi tamamlanmış sayma.
- İlgili fazın altında ne yapıldığını, neden yapıldığını ve nasıl doğrulandığını kısa ve açık biçimde kaydet. Aynı konudaki mevcut kaydı güncelle ve gereksiz tekrarları kaldır.
- `README.md` yalnızca tamamlanan işleri, alınmış tasarım kararlarını ve doğrulanmış sonuçları içerir. Yapılacaklar listesi, yol haritası, sonraki faz başlıkları ve varsayımsal sonuçlar rehberde kalır. YAML yapılandırması, uygulanmış özellik ve çalıştırılmış deney durumlarını açıkça belirt.
- Bir fazın yalnızca bir kısmı tamamlandıysa yalnızca gerçekleşen alt adımı kaydet. Fazı tamamlandı olarak işaretlemeden önce ilgili uygulamayı ve doğrulama adımlarını (`pytest`, veri sızıntısı ve çıktı kontrolleri dahil) çalıştırarak kontrol et.
- Proje çalışmalarını proje klasöründe yürüt; tüm komutları (`.venv` Python ortamıyla), doğrulamaları ve Git işlemlerini bu çalışma dizininde çalıştır.
- Her faz tamamlanıp doğrulandığında ilgili dosyaları ve `README.md` güncellemesini aynı commit'e dahil et. Commit'i ek onay beklemeden çalışma dalının uzak depodaki karşılığına pushla ve push sonucunu doğrula.
- Uzun süren deney koşularını (pilot, tam gözetimli referans, ana benchmark, duyarlılık ve ablation) doğrudan başlat ve süreci kendin takip et. Deneyler tamamlandığında kaydedilen CSV/JSON çıktılarını, bütünlüğünü ve özet metriklerini doğrula, sonuçları `README.md` dosyasına yaz ve tamamlanan fazı commit edip pushla.
