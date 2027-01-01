# ML-Dynamic-Hybrid-Active-Learning

## Proje neyi araştırıyor?

Makine öğrenmesi modellerini yüksek sınıflandırma başarımına ulaştırmak için verilerin tamamını etiketlemek çoğu zaman maliyetli ve yavaştır. Bu proje, havuz tabanlı aktif öğrenme (pool-based active learning) yaklaşımıyla daha az etiketli örnek kullanarak yüksek performansa nasıl ulaşılabileceğini araştırıyor.

Çalışma, **Digits** ve **HAR (Human Activity Recognition)** veri setleri üzerinde dört klasik sınıflandırıcıyı (**Logistic Regression**, **Random Forest**, **SVM**, **XGBoost**) temel alıyor. Önerilen **Dynamic Hybrid** seçim yöntemi, modelin tahmin belirsizliğini ölçen normalize edilmiş Shannon entropisi ile aday örneğin etiketli havuza olan minimum Öklid uzaklığını tek bir skorda birleştiriyor ve her batch içinde yeni seçilen örnek eklendikçe çeşitlilik uzaklıklarını dinamik olarak güncelliyor.

Araştırma sorusu, belirsizlik ve dinamik çeşitliliği birleştiren bu yöntemin aynı etiket bütçesi altında rastgele seçim ve standart aktif öğrenme stratejilerine (Least Confidence, Margin, Entropy, Static Diversity, Query by Committee) kıyasla sınıflandırma başarımını ve öğrenme hızını tutarlı biçimde artırıp artırmadığıdır.

## Depoda şu anda ne çalışıyor?

**Faz 1 ve Faz 2** tamamlandı. Depoda Apple Silicon (`arm64`) üzerinde doğrulanmış Python 3.12.15 sanal ortam tanımı, 10 temel bağımlılığın sabitlenmiş sürümleri, modüler klasör iskeleti, YAML tabanlı konfigürasyon mekanizması, konsol/dosya loglama altyapısı, deterministik seed yönetimi, **Digits** ve **UCI HAR** veri setlerini tek arayüzle yükleyen veri yönetimi katmanı (`Dataset`, `DatasetFactory`) ve 27 otomatik test çalışıyor.

Deney parametrelerinin başlangıç değerleri [configs/experiment.yaml](configs/experiment.yaml) dosyasında tanımlı durumdadır; keşifsel veri analizi, ön işleme, sınıflandırıcılar, seçim stratejileri ve deney koşuları henüz uygulanmamış ve çalıştırılmamıştır.

| İncelemek istediğin bölüm | Dosya |
| --- | --- |
| Proje çalışma kuralları nasıl tanımlandı? | [AGENTS.md](AGENTS.md) |
| Sabitlenen Python bağımlılıkları neler? | [requirements.txt](requirements.txt) |
| Yerel dosyalar Git'ten nasıl hariç tutuluyor? | [.gitignore](.gitignore) |
| Başlangıç deney, model, aktif öğrenme ve dizin ayarları nerede? | [configs/experiment.yaml](configs/experiment.yaml) |
| YAML yükleme, birleştirme, doğrulama ve dizin oluşturma nerede? | [src/utils/config.py](src/utils/config.py) |
| Konsol ve dosya loglama altyapısı nasıl kuruluyor? | [src/utils/logging_utils.py](src/utils/logging_utils.py) |
| Deterministik seed ve alt-seed yönetimi nasıl çalışıyor? | [src/utils/seed.py](src/utils/seed.py) |
| Python ortamı ve bağımlılık doğrulaması nasıl çalıştırılır? | [src/utils/environment.py](src/utils/environment.py) |
| Ortak `Dataset` veri modeli, Digits/HAR yükleyicileri ve factory nerede? | [base.py](src/datasets/base.py), [digits.py](src/datasets/digits.py), [har.py](src/datasets/har.py), [dataset_factory.py](src/datasets/dataset_factory.py) |
| Otomatik test paketi nerede? | [Config](tests/test_config.py), [Logging](tests/test_logging.py), [Seed](tests/test_seed.py), [Environment](tests/test_environment.py), [Datasets](tests/test_datasets.py) |

## Faz 1 · Geliştirme ortamının hazırlanması

1. **Python 3.12 sanal ortamı ve bağımlılıklar kuruldu.** Sistem Python sürümünden izole ve tekrarlanabilir bir çalışma ortamı sağlamak için `/opt/homebrew/bin/python3.12` ile yerel `.venv` ortamı oluşturuldu. Zorunlu 10 kütüphane kuruldu, `pip check` ile bağımlılık çakışması olmadığı doğrulandı ve tüm paket sürümleri [requirements.txt](requirements.txt) dosyasına sabitlendi.
2. **Modüler proje iskeleti ve sonuç klasörleri oluşturuldu.** İlerleyen bileşenlerin birbirinden bağımsız geliştirilebilmesi ve test edilebilmesi için `src/` altında `utils`, `datasets`, `preprocessing`, `models`, `evaluation`, `active_learning`, `strategies`, `experiments`, `analysis` ve `visualization` paketleri açıldı. Ham/işlenmiş veriler için `data/raw` ve `data/processed`, çalışma günlükleri için `logs`, deney çıktıları için `results/{eda,digits,har,tables,figures,stats}` klasörleri `.gitkeep` işaretçileriyle oluşturuldu. Sanal ortam, önbellek, yerel veri ve log dosyalarının depoya girmemesi için [.gitignore](.gitignore) eklendi.
3. **YAML konfigürasyon mekanizması geliştirildi.** Deney parametrelerinin koddan ayrı yönetilebilmesi için [configs/experiment.yaml](configs/experiment.yaml) başlangıç şeması ve [src/utils/config.py](src/utils/config.py) modülü yazıldı. Modül; YAML okuma (`load_config`), girdi sözlüklerini bozmadan derin birleştirme (`merge_configs`), zorunlu bölüm ve parametre sınırı doğrulama (`validate_config`), YAML kaydetme (`save_config`) ve tanımlı çıktı klasörlerini otomatik oluşturma (`ensure_project_directories`) işlevlerini sağlıyor. Bu aşamada YAML dosyası yalnızca başlangıç yapılandırma tanımıdır; henüz model eğitimi veya aktif öğrenme koşusu çalıştırılmamıştır.
4. **Loglama ve deterministik seed altyapısı oluşturuldu.** Deney akışlarının hem terminalde hem dosya üzerinde izlenebilmesi için [src/utils/logging_utils.py](src/utils/logging_utils.py) eklendi; tekrar yapılandırmada çift log satırı veya açık dosya tanıtıcısı oluşmaması için mevcut handler'lar temizlenip kapatılıyor. Tekrarlanabilirlik için [src/utils/seed.py](src/utils/seed.py) içinde `PYTHONHASHSEED`, Python `random` ve NumPy için `set_seed`, `get_rng` ve SHA-256 tabanlı deterministik alt-seed üreten `derive_seed` / `SeedManager` geliştirildi.

### Ortam ve test doğrulaması

Doğrulama, Apple Silicon (`arm64`, 8 mantıksal çekirdek) üzerinde Python `3.12.15` ile yerel `.venv` ortamında çalıştırıldı.

```bash
source .venv/bin/activate
python -W error -m src.utils.environment
python -m pytest -q -W error
pip check
```

| Bağımlılık | Kurulan sürüm |
| --- | --- |
| NumPy | `2.6.0` |
| Pandas | `3.1.2` |
| Scikit-learn | `1.10.0` |
| XGBoost | `3.5.0` |
| SciPy | `1.18.1` |
| Matplotlib | `3.11.2` |
| Seaborn | `0.13.2` |
| Pytest | `9.2.0` |
| PyYAML | `6.0.5` |
| Tqdm | `4.70.2` |

- `python -W error -m src.utils.environment` komutu sıfır uyarıyla tamamlandı; 10 bağımlılık başarıyla içe aktarıldı, NumPy `4×4` matris çarpımı (`sum = 22.7936`) ve XGBoost CPU çalışma zamanı (`predict_proba` boyutu `(4, 2)`) doğrulandı.
- `python -m pytest -q -W error` ile **22 otomatik test** sıfır uyarıyla geçti ([test_config.py](tests/test_config.py), [test_logging.py](tests/test_logging.py), [test_seed.py](tests/test_seed.py), [test_environment.py](tests/test_environment.py)).
- `pip check` çıktısı kırık bağımlılık bulunmadığını (`No broken requirements found.`) doğruladı.

## Faz 2 · Dataset Management

1. **Ortak `Dataset` veri modeli tanımlandı.** İki veri setinin aktif öğrenme motoruna aynı sözleşmeyle sunulması için [src/datasets/base.py](src/datasets/base.py) içinde `Dataset(name, X_train, y_train, X_test, y_test, num_classes, ...)` dataclass'ı oluşturuldu. Kurucu doğrulaması; 2B özellik / 1B tamsayı etiket biçimini, boyut uyumunu, etiketlerin `0..num_classes-1` aralığında olmasını ve katılımcı kimliği verildiyse eğitim/test katılımcılarının tamamen ayrık olmasını kontrol ediyor.
2. **Digits yükleyicisi geliştirildi.** [src/datasets/digits.py](src/datasets/digits.py), `sklearn.datasets.load_digits()` üzerinden 64 boyutlu özellik vektörlerini ve 10 sınıf etiketini alıp `split_seed=42` ile sabitlenmiş tabakalı (stratified) %80 eğitim / %20 test ayrımı üretiyor.
3. **UCI HAR indiricisi ve yükleyicisi geliştirildi.** [src/datasets/har.py](src/datasets/har.py), resmî UCI HAR arşivini `data/raw/har/` altına indirip (yerelde varsa yeniden indirmeden kullanarak) eğitim/test özelliklerini, etiketlerini ve katılımcı kimliklerini yüklüyor. Orijinal kişi bazlı eğitim/test ayrımı aynen korunuyor, sınıf etiketleri `1–6` aralığından `0–5` aralığına dönüştürülüyor ve `features.txt` içinde yinelenen özellik adları sütun indeksiyle (`__col<idx>`) benzersizleştiriliyor. Yerel ham veri dosyaları `.gitignore` ile Git dışında tutuluyor.
4. **Tek erişim noktası (`DatasetFactory`) eklendi.** [src/datasets/dataset_factory.py](src/datasets/dataset_factory.py) üzerinden `DatasetFactory.load("digits", config=...)` ve `DatasetFactory.load("har", config=...)` (veya `load_dataset(...)`) çağrılarıyla her iki veri seti aynı `Dataset` nesnesi biçiminde yüklenebiliyor.

### Gerçek verilerle doğrulanan boyutlar ve bölünmeler

| Veri seti | Özellik sayısı | Sınıf sayısı | Eğitim örneği | Test örneği | Toplam örnek | Bölme kuralı |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Digits | 64 | 10 (`0–9`) | 1.437 | 360 | 1.797 | Stratified %80 / %20 (`split_seed=42`) |
| UCI HAR | 561 | 6 (`0–5`) | 7.352 | 2.947 | 10.299 | Orijinal kişi bazlı ayrım (21 eğitim / 9 test katılımcısı) |

- **Katılımcı sızıntısı kontrolü (HAR):** Eğitim katılımcıları (`21` kişi) ile test katılımcılarının (`9` kişi) kesişiminin boş küme (`[]`) olduğu doğrulandı.
- **Sınıf kapsama ve tekrarlanabilirlik:** Her iki veri setinde tüm sınıflar hem eğitim hem test bölümünde yer alıyor; Digits ayrımı `split_seed=42` ile birebir tekrarlanıyor ve eğitim/test sınıf oranları uyumlu.
- **Otomatik testler:** `python -m pytest -q -W error` ile **27 otomatik test** sıfır uyarıyla geçti ([test_datasets.py](tests/test_datasets.py) dahil).
