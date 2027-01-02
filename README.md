# ML-Dynamic-Hybrid-Active-Learning

## Makale ve sunum

- [IEEE konferans makalesi (PDF)](paper/ML-Dynamic-Hybrid-Active-Learning_Makale.pdf)

## Proje neyi araştırıyor?

Makine öğrenmesi modellerini yüksek sınıflandırma başarımına ulaştırmak için verilerin tamamını etiketlemek çoğu zaman maliyetli ve yavaştır. Bu proje, havuz tabanlı aktif öğrenme (pool-based active learning) yaklaşımıyla daha az etiketli örnek kullanarak yüksek performansa nasıl ulaşılabileceğini araştırıyor.

Çalışma, **Digits** ve **HAR (Human Activity Recognition)** veri setleri üzerinde dört klasik sınıflandırıcıyı (**Logistic Regression**, **Random Forest**, **SVM**, **XGBoost**) temel alıyor. Önerilen **Dynamic Hybrid** seçim yöntemi, modelin tahmin belirsizliğini ölçen normalize edilmiş Shannon entropisi ile aday örneğin etiketli havuza olan minimum Öklid uzaklığını tek bir skorda birleştiriyor ve her batch içinde yeni seçilen örnek eklendikçe çeşitlilik uzaklıklarını dinamik olarak güncelliyor.

Araştırma sorusu, belirsizlik ve dinamik çeşitliliği birleştiren bu yöntemin aynı etiket bütçesi altında rastgele seçim ve standart aktif öğrenme stratejilerine (Least Confidence, Margin, Entropy, Static Diversity, Query by Committee) kıyasla sınıflandırma başarımını ve öğrenme hızını tutarlı biçimde artırıp artırmadığıdır.

## Depoda şu anda ne çalışıyor?

**Faz 1–23 (tüm 23 faz)** ve **ara rapor uyum tamamlayıcı analizleri** tamamlandı ve `v1.0.1` sürümüyle sabitlendi. Depoda Apple Silicon (`arm64`) üzerinde doğrulanmış Python `3.12.15` sanal ortam tanımı, 10 temel bağımlılığın sabitlenmiş sürümleri, modüler klasör iskeleti, YAML tabanlı konfigürasyon mekanizması, konsol/dosya loglama altyapısı, deterministik seed yönetimi, **Digits** ve **UCI HAR** veri yönetimi (`Dataset`, `DatasetFactory`), keşifsel veri analizi (EDA), sızıntısız eğitim-içi `StandardScaler` ön işleme hattı, dört sınıflandırıcıyı ortak arayüz altında sunan `ModelFactory`, bağımsız değerlendirme motoru (`Evaluator`, `EvaluationResult`), tam gözetimli smoke testi (`8` koşu), aktif öğrenme havuz/Oracle/motor altyapısı (`ActiveLearner`, `ResultLogger`), dokuz seçim stratejisi (`6` referans + `Dynamic Hybrid` + `2` ablation), **Faz 13 Digits prototipi**, **Faz 14 72-koşuluk pilot/CV/dondurulmuş konfigürasyon**, **Faz 15 otomatik deney yönetim sistemi** (`ExperimentManager`), **Faz 16–19 deney sonuçları** (`80` tam gözetimli + `880` benzersiz aktif öğrenme koşusu = `960` tam koşu, `40.480` tur satırı), **Faz 20 birleşik sonuç işleme modülü** ([result_processor.py](src/analysis/result_processor.py)), **Faz 21 istatistiksel analiz modülü** ([statistical_analysis.py](src/analysis/statistical_analysis.py), `32` önceden belirlenmiş `m=4` birincil + `488` genişletilmiş = `520` Wilcoxon + Holm testi), **ara rapor uyum tamamlayıcı modülü** ([interim_compliance.py](src/analysis/interim_compliance.py)), **Faz 22 akademik görselleştirme sistemi** ([benchmark_plots.py](src/visualization/benchmark_plots.py), `40` PNG+PDF figür), **Faz 23 tek girişli komut arayüzü** ([main.py](main.py)) ve **125 otomatik test** sıfır uyarıyla çalışıyor.

Ana deney hiperparametreleri ve donanım sınırları [configs/experiment.yaml](configs/experiment.yaml) ve [configs/frozen_benchmark.yaml](configs/frozen_benchmark.yaml) dosyalarında **dondurulmuş** ve birebir eşlenmiştir.

| İncelemek istediğin bölüm | Dosya |
| --- | --- |
| Tek girişli CLI komut arayüzü (`--mode ...`) nerede? | [main.py](main.py) |
| Proje çalışma kuralları nasıl tanımlandı? | [AGENTS.md](AGENTS.md) |
| Sabitlenen Python bağımlılıkları neler? | [requirements.txt](requirements.txt) |
| Yerel dosyalar Git'ten nasıl hariç tutuluyor? | [.gitignore](.gitignore) |
| Dondurulmuş ana deney, model, aktif öğrenme ve donanım ayarları nerede? | [configs/experiment.yaml](configs/experiment.yaml), [configs/frozen_benchmark.yaml](configs/frozen_benchmark.yaml) |
| YAML yükleme, birleştirme, doğrulama ve dizin oluşturma nerede? | [src/utils/config.py](src/utils/config.py) |
| Konsol ve dosya loglama altyapısı nasıl kuruluyor? | [src/utils/logging_utils.py](src/utils/logging_utils.py) |
| Deterministik seed ve alt-seed yönetimi nasıl çalışıyor? | [src/utils/seed.py](src/utils/seed.py) |
| Python ortamı ve bağımlılık doğrulaması nasıl çalıştırılır? | [src/utils/environment.py](src/utils/environment.py) |
| Ortak `Dataset` veri modeli, Digits/HAR yükleyicileri ve factory nerede? | [base.py](src/datasets/base.py), [digits.py](src/datasets/digits.py), [har.py](src/datasets/har.py), [dataset_factory.py](src/datasets/dataset_factory.py) |
| Keşifsel veri analizi (EDA) modülü, grafik üreteci ve çıktıları nerede? | [eda.py](src/analysis/eda.py), [eda_plots.py](src/visualization/eda_plots.py), [eda_summary.json](results/eda/eda_summary.json), [EDA çıktıları](results/eda) |
| Sızıntısız `StandardScaler` ön işleme ve veri saklama/yükleme nerede? | [preprocessor.py](src/preprocessing/preprocessor.py) |
| Ortak sınıflandırıcı arayüzü, dört model ve `ModelFactory` nerede? | [base.py](src/models/base.py), [logistic_regression.py](src/models/logistic_regression.py), [random_forest.py](src/models/random_forest.py), [svm.py](src/models/svm.py), [xgboost_model.py](src/models/xgboost_model.py), [model_factory.py](src/models/model_factory.py) |
| Değerlendirme motoru (`Evaluator`), `EvaluationResult` ve süre ölçümü nerede? | [result.py](src/evaluation/result.py), [evaluator.py](src/evaluation/evaluator.py) |
| Tam gözetimli smoke test betiği ve sonuç tabloları nerede? | [supervised_smoke_test.py](src/experiments/supervised_smoke_test.py), [supervised_smoke_test.csv](results/tables/supervised_smoke_test.csv), [supervised_smoke_test.json](results/tables/supervised_smoke_test.json) |
| Aktif öğrenme havuzu, Oracle, sonuç kaydedici ve `ActiveLearner` motoru nerede? | [initial_sampling.py](src/active_learning/initial_sampling.py), [oracle.py](src/active_learning/oracle.py), [pool_manager.py](src/active_learning/pool_manager.py), [result_logger.py](src/active_learning/result_logger.py), [active_learner.py](src/active_learning/active_learner.py) |
| Ortak strateji arayüzü (`BaseStrategy`), kayıt ve 6 referans algoritma nerede? | [base.py](src/strategies/base.py), [registry.py](src/strategies/registry.py), [random_sampling.py](src/strategies/random_sampling.py), [least_confidence.py](src/strategies/least_confidence.py), [margin_sampling.py](src/strategies/margin_sampling.py), [entropy_sampling.py](src/strategies/entropy_sampling.py), [static_diversity.py](src/strategies/static_diversity.py), [query_by_committee.py](src/strategies/query_by_committee.py) |
| Önerilen Dynamic Hybrid ve ablation stratejileri nerede? | [dynamic_hybrid.py](src/strategies/dynamic_hybrid.py), [static_hybrid.py](src/strategies/static_hybrid.py), [dynamic_diversity.py](src/strategies/dynamic_diversity.py) |
| Faz 13 uçtan uca prototip betiği, sonuç CSV/JSON ve grafiği nerede? | [prototype.py](src/experiments/prototype.py), [prototype_plots.py](src/visualization/prototype_plots.py), [phase13_prototype_digits_lr.csv](results/tables/phase13_prototype_digits_lr.csv), [phase13_prototype_summary.json](results/tables/phase13_prototype_summary.json), [Macro F1 grafiği](results/figures/phase13_prototype_macro_f1.png) |
| Faz 14 pilot, eğitim-içi CV, bellek/süre profili ve çıktıları nerede? | [pilot.py](src/experiments/pilot.py), [phase14_cv_tuning.csv](results/tables/phase14_cv_tuning.csv), [phase14_pilot_runs.csv](results/tables/phase14_pilot_runs.csv), [phase14_pilot_summary.json](results/tables/phase14_pilot_summary.json) |
| Faz 15 otomatik deney yönetim sistemi (`ExperimentManager`) nerede? | [experiment_manager.py](src/experiments/experiment_manager.py) |
| Faz 16 tam gözetimli 80-koşuluk referans benchmark'ı ve tabloları nerede? | [full_supervised.py](src/experiments/full_supervised.py), [full_supervised_runs.csv](results/tables/full_supervised_runs.csv), [full_supervised_summary.csv](results/tables/full_supervised_summary.csv), [full_supervised_summary.json](results/tables/full_supervised_summary.json) |
| Faz 17 ana aktif öğrenme benchmark'ı (`560` koşu) ve konsolide tabloları nerede? | [main_benchmark.py](src/experiments/main_benchmark.py), [main_benchmark_consolidated.csv](results/tables/main_benchmark_consolidated.csv), [main_benchmark_manifest.csv](results/tables/main_benchmark_manifest.csv), [main_benchmark_summary.csv](results/tables/main_benchmark_summary.csv), [main_benchmark_summary.json](results/tables/main_benchmark_summary.json) |
| Faz 18 `α` duyarlılık analizi (`400` koşu) ve özet tabloları nerede? | [sensitivity.py](src/experiments/sensitivity.py), [sensitivity_consolidated.csv](results/tables/sensitivity_consolidated.csv), [sensitivity_manifest.csv](results/tables/sensitivity_manifest.csv), [sensitivity_summary.csv](results/tables/sensitivity_summary.csv), [sensitivity_summary.json](results/tables/sensitivity_summary.json) |
| Faz 19 ablation çalışması (`320` koşu) ve bileşen etki raporu nerede? | [ablation.py](src/experiments/ablation.py), [ablation_consolidated.csv](results/tables/ablation_consolidated.csv), [ablation_manifest.csv](results/tables/ablation_manifest.csv), [ablation_summary.csv](results/tables/ablation_summary.csv), [ablation_summary.json](results/tables/ablation_summary.json) |
| Faz 20 birleşik sonuç işleme, `%10/%100` oranı, sınıf dağılımı ve batch yedeklilik analizi nerede? | [result_processor.py](src/analysis/result_processor.py), [processed_per_run_metrics.csv](results/tables/processed_per_run_metrics.csv), [processed_budget_curves.csv](results/tables/processed_budget_curves.csv), [processed_strategy_summary.csv](results/tables/processed_strategy_summary.csv), [processed_timing_comparison.csv](results/tables/processed_timing_comparison.csv), [processed_budget10_vs_full.csv](results/tables/processed_budget10_vs_full.csv), [processed_class_distribution.csv](results/tables/processed_class_distribution.csv), [processed_batch_redundancy.csv](results/tables/processed_batch_redundancy.csv), [phase20_result_processing_summary.json](results/tables/phase20_result_processing_summary.json) |
| Faz 21 Wilcoxon Signed-Rank + Holm istatistiksel testleri (`520` test, `m=4` birincil aile dahil) nerede? | [statistical_analysis.py](src/analysis/statistical_analysis.py), [wilcoxon_preregistered_primary_m4.csv](results/stats/wilcoxon_preregistered_primary_m4.csv), [wilcoxon_main_vs_dynamic_hybrid_050.csv](results/stats/wilcoxon_main_vs_dynamic_hybrid_050.csv), [wilcoxon_main_vs_dynamic_hybrid_075.csv](results/stats/wilcoxon_main_vs_dynamic_hybrid_075.csv), [wilcoxon_sensitivity_pairwise.csv](results/stats/wilcoxon_sensitivity_pairwise.csv), [wilcoxon_ablation_pairwise.csv](results/stats/wilcoxon_ablation_pairwise.csv), [wilcoxon_main_all_pairs.csv](results/stats/wilcoxon_main_all_pairs.csv), [wilcoxon_f1_at_50_vs_dynamic_hybrid.csv](results/stats/wilcoxon_f1_at_50_vs_dynamic_hybrid.csv), [phase21_statistical_summary.json](results/stats/phase21_statistical_summary.json) |
| Ara rapor uyum tamamlayıcı analizleri (`%5/%10/%20/%30/%50`, `d(x,L_t)`/outlier, yükleme süresi, CV kalibrasyon) nerede? | [interim_compliance.py](src/analysis/interim_compliance.py), [interim_report_budget_milestones.csv](results/tables/interim_report_budget_milestones.csv), [interim_report_score_distributions.csv](results/tables/interim_report_score_distributions.csv), [interim_report_distance_and_outliers.csv](results/tables/interim_report_distance_and_outliers.csv), [interim_report_timing_breakdown.csv](results/tables/interim_report_timing_breakdown.csv), [interim_report_train_calibration.csv](results/tables/interim_report_train_calibration.csv), [interim_report_compliance_summary.json](results/tables/interim_report_compliance_summary.json) |
| Faz 22 akademik görselleştirme sistemi (`40` PNG/PDF figür) ve manifest nerede? | [benchmark_plots.py](src/visualization/benchmark_plots.py), [phase22_visualization_manifest.json](results/figures/phase22_visualization_manifest.json), [Figürler](results/figures), [Bireysel öğrenme eğrileri](results/figures/learning_curves) |
| Faz 23 son entegrasyon CLI ve bütünlük/sızıntı denetimi nerede? | [main.py](main.py), [test_main_cli.py](tests/test_main_cli.py) |
| Otomatik test paketi nerede? | [Config](tests/test_config.py), [Logging](tests/test_logging.py), [Seed](tests/test_seed.py), [Environment](tests/test_environment.py), [Datasets](tests/test_datasets.py), [EDA](tests/test_eda.py), [Preprocessing](tests/test_preprocessing.py), [Models](tests/test_models.py), [Evaluation](tests/test_evaluation.py), [Smoke](tests/test_supervised_smoke.py), [Pool](tests/test_pool_management.py), [Strategy Interface](tests/test_strategy_interface.py), [Baselines](tests/test_baseline_strategies.py), [Hybrid](tests/test_hybrid_strategies.py), [Active Learner](tests/test_active_learner.py), [Prototype](tests/test_prototype.py), [Pilot](tests/test_pilot.py), [Manager](tests/test_experiment_manager.py), [Full Supervised](tests/test_full_supervised.py), [Main Benchmark](tests/test_main_benchmark.py), [Sensitivity](tests/test_sensitivity.py), [Ablation](tests/test_ablation.py), [Result Processor](tests/test_result_processor.py), [Statistics](tests/test_statistical_analysis.py), [Interim Compliance](tests/test_interim_compliance.py), [Visualization](tests/test_visualization.py), [Main CLI](tests/test_main_cli.py) |

## Kurulum ve çalıştırma

### 1. Ortam kurulumu (Python 3.12)

Proje Apple Silicon (`arm64`, 8 çekirdek) üzerinde **Python `3.12.15`** ile doğrulanmıştır. Sabitlenmiş paket sürümleri [requirements.txt](requirements.txt) dosyasındadır (`NumPy 2.6.0`, `Pandas 3.1.2`, `Scikit-learn 1.10.0`, `XGBoost 3.5.0`, `SciPy 1.18.1`, `Matplotlib 3.11.2`, `Seaborn 0.13.2`, `Pytest 9.2.0`, `PyYAML 6.0.5`, `Tqdm 4.70.2`).

```bash
git clone https://github.com/ozturkomerfaruk/ML-Dynamic-Hybrid-Active-Learning.git
cd ML-Dynamic-Hybrid-Active-Learning
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip check
```

### 2. Tek girişli CLI komutları (`main.py`)

Tüm deney, analiz, görselleştirme ve doğrulama aşamaları [main.py](main.py) üzerinden çalıştırılır. Tamamlanan deney koşuları varsayılan olarak atlanır (`resume/skip`); sıfırdan yeniden çalıştırmak için `--force` bayrağı eklenebilir.

```bash
source .venv/bin/activate

# Kanonik Faz 23 komutları
python main.py --mode pilot             # Faz 14: CV + donanım profili + 72 pilot koşu + konfigürasyon dondurma
python main.py --mode full-supervised   # Faz 16: 80 tam gözetimli (%100 eğitim) referans modeli
python main.py --mode benchmark         # Faz 17: 560 ana aktif öğrenme benchmark koşusu
python main.py --mode sensitivity       # Faz 18: 400 alpha duyarlılık koşusu (α ∈ {0, 0.25, 0.50, 0.75, 1})
python main.py --mode ablation          # Faz 19: 320 bileşen ablation koşusu
python main.py --mode analyze           # Faz 20 + 21 + ara rapor uyumu: sonuç işleme, 520 Wilcoxon/Holm testi, outlier/kalibrasyon
python main.py --mode visualize         # Faz 22: 12 grafik grubu (40 PNG 300 DPI + PDF figür)

# Yardımcı doğrulama ve erken faz komutları
python main.py --mode eda               # Faz 3: keşifsel veri analizi ve EDA grafikleri
python main.py --mode smoke             # Faz 7: 8 tam gözetimli smoke testi
python main.py --mode prototype         # Faz 13: Digits + LR uçtan uca prototip
python main.py --mode verify            # Ortam, sızıntısızlık ve tüm çıktıların bütünlük denetimi

# Otomatik test paketi (sıfır uyarı kuralıyla)
python -m pytest -q -W error
```

İsteğe bağlı filtreler: `--config <yaml>`, `--datasets digits har`, `--models logistic_regression random_forest svm xgboost`, `--seeds 42 123 ...`, `--force`, `--no-progress`, `--skip-stats` / `--stats-only` / `--skip-compliance` (`analyze` için), `--log-level INFO`.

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

## Faz 3 · Exploratory Data Analysis (EDA)

1. **Veri kalitesi ve dağılım analizi modülü geliştirildi.** Model eğitimine geçmeden önce her iki veri setinin yapısını doğrulamak için [src/analysis/eda.py](src/analysis/eda.py) oluşturuldu. Modül; örnek/özellik/sınıf sayılarını, eksik (`NaN`) ve sonsuz (`Inf`) değer kontrollerini, eğitim/test/toplam sınıf dağılımlarını, sınıf dengesizliği oranını (`Imbalance Ratio = max / min`) ve normalize sınıf entropisini, özellik bazlı `min / max / mean / std` istatistiklerini, sabit (sıfır varyanslı) özellik sayısını ve çiftli Pearson korelasyonlarını hesaplıyor.
2. **Görselleştirme yalnızca analiz amaçlı PCA ile üretildi.** [src/visualization/eda_plots.py](src/visualization/eda_plots.py), her iki veri seti için sınıf dağılımı, özellik ölçek özeti, 2B PCA projeksiyonu ve özellik korelasyon analizi grafiklerini yüksek çözünürlüklü PNG (`300 DPI`) ve vektörel PDF olarak [results/eda/](results/eda) klasörüne kaydediyor. 2B PCA projeksiyonu yalnızca `X_train` üzerinde ölçekleme + PCA ile görsel inceleme için çalıştırıldı; orijinal özellik boyutları (`64` ve `561`) değiştirilmedi.

```bash
source .venv/bin/activate
python -W error -m src.analysis.eda
python -m pytest -q -W error
```

### Doğrulanan EDA bulguları

| Ölçüt | Digits | UCI HAR |
| --- | ---: | ---: |
| Toplam / Eğitim / Test örneği | `1.797` / `1.437` / `360` | `10.299` / `7.352` / `2.947` |
| Özellik sayısı (sabit özellik) | `64` (`3` sabit sınır pikseli) | `561` (`0` sabit özellik) |
| Sınıf sayısı | `10` | `6` |
| Eksik (`NaN`) / Sonsuz (`Inf`) değer | `0` / `0` | `0` / `0` |
| Global değer aralığı (`min .. max`) | `0,00 .. 16,00` | `-1,00 .. 1,00` |
| Eğitim özellik ortalaması (`min .. max`) | `0,00 .. 12,16` (ort. `4,90`) | `-0,98 .. 0,83` (ort. `-0,51`) |
| Eğitim özellik std (`min .. max`) | `0,00 .. 6,53` (ort. `3,68`) | `0,04 .. 0,75` (ort. `0,28`) |
| Sınıf dengesizliği (`IR`: Eğitim / Test) | `1,05` / `1,06` (norm. entropi `1,000`) | `1,43` / `1,28` (norm. entropi `0,996`) |
| Aktif özellik çifti sayısı | `1.830` (`61` aktif piksel) | `157.080` (`561` aktif özellik) |
| Ortalama \|r\| / `\|r\| ≥ 0,80` / `\|r\| ≥ 0,90` | `0,124` / `2` (`%0,11`) / `1` (`%0,05`) | `0,419` / `23.058` (`%14,68`) / `8.206` (`%5,22`) |
| `\|r\| ≥ 0,95` / `\|r\| ≥ 0,99` çift sayısı | `0` / `0` | `2.281` (`%1,45`) / `207` |
| 2B PCA açıklanan varyans (`PC1 + PC2`) | `%12,04 + %9,66 = %21,70` | `%50,78 + %6,58 = %57,36` |

- **Ölçek farkı ve sabit pikseller:** Digits piksel yoğunlukları `[0, 16]` aralığında geniş standart sapmalara ve 3 sıfır-varyanslı kenar pikseline sahipken, HAR özellikleri `[-1, 1]` aralığında ancak sıfır merkezli değil (ortalama `-0,51`). Bu farklılık, Öklid uzaklığı kullanan hibrit seçim öncesinde eğitim-içi `StandardScaler` uygulanmasının gerekçesini doğruluyor.
- **Sınıf dengesi:** Digits neredeyse tam dengeli (`139–146` eğitim örneği/sınıf); HAR hafif dengesiz (`WALKING_DOWNSTAIRS: 986` en küçük, `LAYING: 1.407` en büyük eğitim sınıfı), dolayısıyla değerlendirmede Macro F1 kullanımı yerinde.
- **HAR korelasyon yapısı ve 2B PCA:** HAR özelliklerinde yoğun çoklu doğrusallık gözlemlendi (`8.206` çiftte `|r| ≥ 0,90`, ör. `tBodyAccMag-*` ile `tGravityAccMag-*` ve `mean`/`sma` çiftlerinde `r = 1,00`). 2B PCA projeksiyonunda tek başına `PC1` varyansın `%50,78`'ini açıklıyor ve durağan aktiviteler (`SITTING`, `STANDING`, `LAYING`) ile yürüyüş aktiviteleri (`WALKING*`) açık biçimde ayrışıyor.

### Üretilen EDA çıktıları ve doğrulama

| Çıktı | Dosya |
| --- | --- |
| Tüm özet istatistikler (JSON) | [eda_summary.json](results/eda/eda_summary.json) |
| Özellik bazlı istatistik tabloları (CSV) | [digits_feature_stats.csv](results/eda/digits_feature_stats.csv), [har_feature_stats.csv](results/eda/har_feature_stats.csv) |
| En yüksek korelasyonlu özellik çiftleri (CSV) | [digits_top_correlations.csv](results/eda/digits_top_correlations.csv), [har_top_correlations.csv](results/eda/har_top_correlations.csv) |
| Sınıf dağılımı grafikleri (PNG + PDF) | [digits_class_distribution.png](results/eda/digits_class_distribution.png), [har_class_distribution.png](results/eda/har_class_distribution.png) |
| Özellik ölçek grafikleri (PNG + PDF) | [digits_feature_distributions.png](results/eda/digits_feature_distributions.png), [har_feature_distributions.png](results/eda/har_feature_distributions.png) |
| 2B PCA projeksiyon grafikleri (PNG + PDF) | [digits_pca_2d.png](results/eda/digits_pca_2d.png), [har_pca_2d.png](results/eda/har_pca_2d.png) |
| Korelasyon ısı haritası ve \|r\| dağılımı (PNG + PDF) | [digits_correlation_analysis.png](results/eda/digits_correlation_analysis.png), [har_correlation_analysis.png](results/eda/har_correlation_analysis.png) |

- `python -W error -m src.analysis.eda` her iki veri seti için sıfır uyarıyla tamamlandı.
- `python -m pytest -q -W error` ile **31 otomatik test** sıfır uyarıyla geçti ([test_eda.py](tests/test_eda.py) dahil; eksik/sonsuz değer tespiti, orijinal boyutların korunması, 561 özellikli HAR korelasyonu ve çıktı üretimi doğrulandı).

## Faz 4 · Data Preprocessing

1. **Sayısal tip dönüşümü ve sızıntısız standartlaştırma uygulandı.** Öklid uzaklığı kullanan hibrit seçim algoritması ve doğrusal/çekirdek sınıflandırıcılar için [src/preprocessing/preprocessor.py](src/preprocessing/preprocessor.py) geliştirildi. Özellik matrisleri `float64`, sınıf etiketleri `int64` NumPy dizilerine dönüştürülüyor; `StandardScaler` yalnızca eğitim havuzuna (`X_train`) fit ediliyor (`fit_on_train_only=True` zorunlu) ve test kümesi (`X_test`) aynı scaler ile dönüştürülüyor.
2. **Kalıcı saklama ve bit-birebir geri yükleme doğrulandı.** İşlenmiş diziler (`*_processed.npz`), fit edilmiş `StandardScaler` (`*_scaler.joblib`) ve doğrulama meta verileri (`*_metadata.json`) yerel `data/processed/` klasörüne kaydediliyor ve `load_processed_dataset()` ile geri yüklenerek birebir eşleşme kontrol ediliyor. Büyük yerel veri çıktıları [.gitignore](.gitignore) ile Git dışında tutuluyor.

```bash
source .venv/bin/activate
python -W error -m src.preprocessing.preprocessor
python -m pytest -q -W error
```

### Ön işleme doğrulama sonuçları

| Ölçüt | Digits | UCI HAR |
| --- | ---: | ---: |
| Eğitim / Test boyutu | `(1437, 64)` / `(360, 64)` | `(7352, 561)` / `(2947, 561)` |
| Özellik / Etiket veri tipi | `float64` / `int64` | `float64` / `int64` |
| Aktif / Sabit (std=0) özellik | `61` / `3` | `561` / `0` |
| Ölçekleme sonrası `NaN` / `Inf` | `0` / `0` | `0` / `0` |
| Eğitim maks. `\|ortalama\|` | `7,59 × 10⁻¹⁶` | `3,11 × 10⁻¹³` |
| Eğitim aktif özellik `std` aralığı | `1,0000 .. 1,0000` | `1,0000 .. 1,0000` |
| Test ort. `\|ortalama\|` / ort. `std` | `0,0396` / `0,9901` | `0,0457` / `0,9214` |
| Disk kaydı ve geri yükleme kontrolü | Doğrulandı (`914 KB`) | Doğrulandı (`44 MB`) |

- **Veri sızıntısı ve sabit özellik kontrolü:** [test_preprocessing.py](tests/test_preprocessing.py), test kümesi değerleri değiştirildiğinde `scaler.mean_`, `scaler.scale_` ve ölçeklenmiş `X_train` değerlerinin bit-birebir aynı kaldığını; sıfır varyanslı sütunların `NaN`/`Inf` üretmeden `0,0` olarak korunduğunu doğruluyor.
- **Otomatik testler:** `python -m pytest -q -W error` ile **35 otomatik test** sıfır uyarıyla geçti.

## Faz 5 · Classifier Development

1. **Ortak sınıflandırıcı arayüzü tanımlandı.** Dört modelin aynı sözleşmeyle eğitilip olasılık üretebilmesi için [src/models/base.py](src/models/base.py) içinde `BaseClassifier` soyut taban sınıfı yazıldı. Tüm modeller `fit(X, y)`, `predict(X)` (`int64`) ve `predict_proba(X)` (`float64`, satır toplamları `1,0`) arayüzünü sunuyor; aktif öğrenme alt kümelerinde bazı sınıf indeksleri geçici olarak eksik olsa dahi sütun hizalaması ve kesintisiz etiket eşlemesi otomatik korunuyor.
2. **Dört sınıflandırıcı YAML parametreleriyle sarmalandı.**
   - **Logistic Regression** ([src/models/logistic_regression.py](src/models/logistic_regression.py)): `C`, `max_iter` ve `solver` değerlerini YAML'dan alıyor; `scikit-learn 1.10.0` ile uyarı üretmemek için `C` değeri matematiksel olarak eşdeğer `alpha = 1 / C` biçiminde aktarılıyor.
   - **Random Forest** ([src/models/random_forest.py](src/models/random_forest.py)): Ağaç sayısı (`n_estimators`), `max_depth`, rastgele seed ve CPU iş parçacığı sınırı (`n_jobs`) YAML'dan yönetiliyor.
   - **SVM** ([src/models/svm.py](src/models/svm.py)): RBF çekirdek (`kernel="rbf"`), `C` ve `gamma` parametrelerini yönetiyor. `probability=True` ayarı, `scikit-learn 1.10.0`'ın `SVC(probability=True)` için önerdiği eşdeğer Platt ölçeklemesi (`CalibratedClassifierCV(SVC(...), method="sigmoid", ensemble=False)`) ile uygulanıyor; küçük havuzlarda sınıf başına örnek sayısı 5'ten azsa CV katman sayısı otomatik uyarlanıyor.
   - **XGBoost** ([src/models/xgboost_model.py](src/models/xgboost_model.py)): Çok sınıflı sınıflandırma (`objective="multi:softprob"`, ikili durumda `binary:logistic`), `max_depth`, `learning_rate`, `n_estimators`, `tree_method="hist"`, `device="cpu"` ve `n_jobs` sınırı ile CPU üzerinde yapılandırıldı.
3. **`ModelFactory` eklendi.** [src/models/model_factory.py](src/models/model_factory.py), `ModelFactory.create(name=..., seed=..., config=...)` çağrısıyla kayıtlı dört sınıflandırıcıyı YAML varsayılanları ve isteğe bağlı parametre geçersiz kılmalarıyla tek noktadan üretiyor.

| Model adı | Modül | YAML başlangıç ayarları ([configs/experiment.yaml](configs/experiment.yaml)) |
| --- | --- | --- |
| `logistic_regression` | [logistic_regression.py](src/models/logistic_regression.py) | `C=1.0` (`alpha=1.0`), `max_iter=1000`, `solver=lbfgs` |
| `random_forest` | [random_forest.py](src/models/random_forest.py) | `n_estimators=200`, `max_depth=null`, `n_jobs=2` |
| `svm` | [svm.py](src/models/svm.py) | `kernel=rbf`, `C=1.0`, `gamma=scale`, `probability=true` |
| `xgboost` | [xgboost_model.py](src/models/xgboost_model.py) | `n_estimators=200`, `max_depth=6`, `learning_rate=0.1`, `device=cpu`, `n_jobs=2` |

- **Doğrulama:** [test_models.py](tests/test_models.py), dört modelin ortak `fit`/`predict`/`predict_proba` sözleşmesini, satır toplamı `1,0` olan sonlu olasılık matrislerini, sabit seed determinizmini, YAML parametre ve CPU `n_jobs` sınırlarını, küçük/kesintili etiket kümelerini ve hata durumlarını sentetik veri üzerinde doğruluyor. Gerçek Digits/HAR veri setleri üzerinde model değerlendirmesi henüz çalıştırılmadı.
- **Otomatik testler:** `python -m pytest -q -W error` ile **46 otomatik test** sıfır uyarıyla geçti.

## Faz 6 · Evaluation Engine

1. **Ortak sonuç veri modeli oluşturuldu.** [src/evaluation/result.py](src/evaluation/result.py) içinde `EvaluationResult(accuracy, precision, recall, f1_score, training_time, selection_time, inference_time, confusion_matrix)` dataclass'ı tanımlandı. Kurucu doğrulaması metriklerin `[0, 1]` aralığında, sürelerin negatif olmayan sonlu değerlerde ve karışıklık matrisinin kare tamsayı matris olmasını garanti ediyor; `to_dict()` metodu CSV/JSON kaydı için düz sözlük üretiyor.
2. **Bağımsız değerlendirme motoru ve süre ölçüm araçları geliştirildi.** [src/evaluation/evaluator.py](src/evaluation/evaluator.py) içinde `Evaluator`, herhangi bir sınıflandırıcı için `Accuracy`, `Macro Precision`, `Macro Recall`, `Macro F1` (`zero_division=0.0` ile sabit sınıf listesi üzerinde uyarısız) ve `Confusion Matrix` hesaplıyor. Monoton yüksek çözünürlüklü süre ölçümü için `time.perf_counter()` tabanlı `Timer`, `measure_callable`, `measure_training` ve `measure_selection` yardımcıları eklendi; `Evaluator.evaluate()` çıkarım süresini, `Evaluator.fit_and_evaluate()` eğitim ve değerlendirmeyi tek çağrıda ölçüyor.
3. **Doğrulama:** [test_evaluation.py](tests/test_evaluation.py) elle hesaplanan çok sınıflı metrikleri ve karışıklık matrisini, hiç tahmin edilmeyen sınıf durumunda uyarısız `zero_division=0.0` davranışını, eğitim/seçim süre ölçümlerini, `ModelFactory` ile uçtan uca `fit_and_evaluate` entegrasyonunu ve sınır/hata kontrollerini doğruluyor. `python -m pytest -q -W error` ile **51 otomatik test** sıfır uyarıyla geçti.

## Faz 7 · Supervised Learning Smoke Test

1. **İki veri seti ve dört model uçtan uca doğrulandı.** Aktif öğrenme katmanına geçmeden önce ön işlenmiş **Digits** ve **UCI HAR** veri setleri üzerinde dört sınıflandırıcının tamamını (`seed=42`, [configs/experiment.yaml](configs/experiment.yaml) başlangıç parametreleriyle, eğitim verisinin %100'üyle) eğiten ve test eden [src/experiments/supervised_smoke_test.py](src/experiments/supervised_smoke_test.py) oluşturuldu ve çalıştırıldı.
2. **Olasılık ve süre kontrolleri otomatikleştirildi.** Her koşu için `predict_proba(X_test)` çıktısının tam olarak `(test_samples, num_classes)` boyutunda olduğu, `NaN`/`Inf` içermediği, `[0, 1]` aralığında kaldığı ve her satırın toplamının `1,0` olduğu (`verify_probabilities`) doğrulandı. Metrikler, süreler ve karışıklık matrisleri [supervised_smoke_test.csv](results/tables/supervised_smoke_test.csv) ve [supervised_smoke_test.json](results/tables/supervised_smoke_test.json) dosyalarına kaydedildi. Bu sonuçlar başlangıç doğrulama ölçümleridir; nihai tam gözetimli referans sonuçları hiperparametreler dondurulduktan sonra 10 seed ile ayrıca üretilecektir.

```bash
source .venv/bin/activate
python -W error -m src.experiments.supervised_smoke_test
python -m pytest -q -W error
```

### Başlangıç smoke testi sonuçları (`seed=42`, %100 eğitim verisi)

| Veri seti | Sınıflandırıcı | Accuracy | Macro Precision | Macro Recall | Macro F1 | Eğitim süresi | Olasılık boyutu | Maks. satır toplamı hatası |
| --- | --- | ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| Digits | Logistic Regression | `%97,22` | `0,9721` | `0,9719` | `0,9719` | `0,017 s` | `(360, 10)` | `2,22 × 10⁻¹⁶` |
| Digits | Random Forest | `%96,39` | `0,9644` | `0,9635` | `0,9634` | `0,287 s` | `(360, 10)` | `4,44 × 10⁻¹⁶` |
| Digits | SVM (RBF) | `%97,50` | `0,9760` | `0,9748` | `0,9748` | `0,237 s` | `(360, 10)` | `2,22 × 10⁻¹⁶` |
| Digits | XGBoost | `%96,11` | `0,9612` | `0,9606` | `0,9605` | `0,415 s` | `(360, 10)` | `2,22 × 10⁻¹⁶` |
| UCI HAR | Logistic Regression | `%95,39` | `0,9571` | `0,9525` | `0,9537` | `0,907 s` | `(2947, 6)` | `2,22 × 10⁻¹⁶` |
| UCI HAR | Random Forest | `%92,77` | `0,9287` | `0,9248` | `0,9260` | `7,103 s` | `(2947, 6)` | `2,22 × 10⁻¹⁶` |
| UCI HAR | SVM (RBF) | `%95,18` | `0,9525` | `0,9504` | `0,9511` | `9,345 s` | `(2947, 6)` | `2,22 × 10⁻¹⁶` |
| UCI HAR | XGBoost | `%94,20` | `0,9438` | `0,9400` | `0,9411` | `12,398 s` | `(2947, 6)` | `2,22 × 10⁻¹⁶` |

- **Olasılık ve test doğrulaması:** 8 koşunun tamamında olasılık matrisleri beklenen boyutta ve satır toplamları `float64` makine hassasiyetinde (`≤ 4,44 × 10⁻¹⁶`) `1,0` olarak doğrulandı. `python -m pytest -q -W error` ile **53 otomatik test** sıfır uyarıyla geçti ([test_supervised_smoke.py](tests/test_supervised_smoke.py) dahil).

## Faz 8 · Active Learning Pool Management

1. **Deterministik başlangıç örneklemesi oluşturuldu.** [src/active_learning/initial_sampling.py](src/active_learning/initial_sampling.py) içinde `sample_initial_indices`, eğitim havuzunun `%5`'ini sınıf oranlarını koruyarak ve her sınıftan en az bir örnek garanti ederek seçiyor. Aynı `seed` değeriyle çağrılan tüm stratejiler birebir aynı başlangıç etiketli indeks dizisini alıyor.
2. **İzole `Oracle` eklendi.** [src/active_learning/oracle.py](src/active_learning/oracle.py), tüm gerçek eğitim etiketlerini salt-okunur özel bir dizide (`__ground_truth`) saklıyor; dışarıdan doğrudan etiket erişimini kapatıyor ve `query(indices)` üzerinden yalnızca istenen benzersiz indekslerin gerçek etiketlerini döndürüyor. Daha önce sorgulanmış veya yinelenen indekslerin yeniden sorgulanması engelleniyor.
3. **Havuz yöneticisi (`PoolManager`) geliştirildi.** [src/active_learning/pool_manager.py](src/active_learning/pool_manager.py); `get_labeled_data()`, `get_unlabeled_data()`, `get_unlabeled_indices()`, `add_labeled_samples(indices, labels)` ve `get_labeled_ratio()` işlemlerini, ek olarak yerel strateji konumlarını küresel havuz indekslerine çeviren `resolve_unlabeled_positions()` ve senkronize başlatıcı `initialize_active_learning_pool()` yardımcılarını sağlıyor. Etiketlenen her örnek atomik biçimde etiketsiz havuzdan çıkarılıp etiketli havuza ekleniyor ve tekrar seçilmesi engelleniyor.

### Gerçek veri setlerinde doğrulanan %5 başlangıç havuzları (`seed=42`)

| Veri seti | Toplam eğitim | Etiketli (%5) | Etiketsiz (%95) | Kapsanan sınıf | Sınıf başına başlangıç sayısı | Oracle sorgu |
| --- | ---: | ---: | ---: | :---: | --- | ---: |
| Digits | `1.437` | `72` (`%5,01`) | `1.365` | `10 / 10` | `[7, 8, 7, 8, 7, 7, 7, 7, 7, 7]` | `72` |
| UCI HAR | `7.352` | `368` (`%5,01`) | `6.984` | `6 / 6` | `[61, 54, 50, 64, 69, 70]` | `368` |

- **Doğrulama:** [test_pool_management.py](tests/test_pool_management.py); sınıf kapsamı ve seed tekrarlanabilirliğini, `Oracle` etiket izolasyonu ve tekrar sorgu korumasını, etiketli/etiketsiz havuz ayrıklığını, kopya güvenliğini ve Digits/HAR üzerinde çok turlu etiketleme simülasyonlarını doğruluyor. `python -m pytest -q -W error` ile **58 otomatik test** sıfır uyarıyla geçti.

## Faz 9 · Sampling Strategy Interface

1. **Ortak soyut arayüz (`BaseStrategy`) tanımlandı.** [src/strategies/base.py](src/strategies/base.py) içinde tüm örnek seçim algoritmalarının uygulayacağı `BaseStrategy.select(model, X_labeled, y_labeled, X_unlabeled, batch_size)` sözleşmesi oluşturuldu. Taban sınıf; girdi boyut/sonluluk doğrulaması (`_validate_inputs`), havuzda `batch_size`'dan az örnek kaldığında güvenli kırpma, çıktı benzersizlik/sınır kontrolü (`_validate_selected_indices`), `seed` tabanlı iç RNG yönetimi (`reset_seed`) ve eşit puanlı adaylarda skorları bozmadan deterministik seçim yapan `select_top_k_with_tie_break` (`np.lexsort`) yardımcısını ortaklaştırıyor.
2. **Tak-çıkar strateji kayıt mekanizması (`StrategyRegistry`) eklendi.** [src/strategies/registry.py](src/strategies/registry.py), yeni seçim algoritmalarının aktif öğrenme motorunu değiştirmeden adıyla kaydedilip (`register`) oluşturulabilmesini (`create`) sağlıyor.
3. **Doğrulama:** [test_strategy_interface.py](tests/test_strategy_interface.py); soyut sınıf kısıtını, farklı somut stratejilerin `PoolManager` + `Oracle` ile değiştirilebilir biçimde çalışmasını, eksik havuz ve hatalı çıktı doğrulamalarını, seed kontrollü eşitlik bozmayı ve `StrategyRegistry` yaşam döngüsünü doğruluyor. `python -m pytest -q -W error` ile **63 otomatik test** sıfır uyarıyla geçti.

## Faz 10 · Baseline Sampling Algorithms

1. **Altı referans seçim algoritması ayrı modüllerde geliştirildi.** Her algoritma `BaseStrategy` sözleşmesini uyguluyor ve `StrategyRegistry` altında kayıtlı geliyor.

| Kayıt adı | Modül | Seçim kuralı |
| --- | --- | --- |
| `random` | [random_sampling.py](src/strategies/random_sampling.py) | Değiştirmesiz rastgele indeks seçimi |
| `least_confidence` | [least_confidence.py](src/strategies/least_confidence.py) | En yüksek `1 - max_c p_c(x)` (en düşük maksimum olasılık) |
| `margin` | [margin_sampling.py](src/strategies/margin_sampling.py) | En küçük `p_(1)(x) - p_(2)(x)` (en yüksek iki olasılık farkı) |
| `entropy` | [entropy_sampling.py](src/strategies/entropy_sampling.py) | En yüksek normalize Shannon entropisi `H(x) ∈ [0, 1]` |
| `static_diversity` | [static_diversity.py](src/strategies/static_diversity.py) | Etiketli havuza en büyük minimum Öklid uzaklığı `d(x)` (parçalı BLAS hesabı) |
| `qbc` | [query_by_committee.py](src/strategies/query_by_committee.py) | 5 sınıflandırıcı komitesi arasındaki en yüksek oy entropisi |

2. **Bellek dostu parçalı uzaklık ve sınıf koruyan QBC komitesi eklendi.** `compute_min_euclidean_distances` (`chunk_size=512`), Apple M2 8 GB bellek sınırını korumak için aday ve referans blokları üzerinde parçalı BLAS hesaplaması yapıyor; HAR boyutlarında (`6.984 × 3.676 × 561`) `cdist` referansıyla `3,55 × 10⁻¹⁴` hassasiyette eşleşirken süreyi `5,13 s`'den `0,14 s`'ye düşürdü. `QueryByCommitteeSampling`, her komite üyesini `build_class_preserving_subsamples` ile tüm sınıfları koruyan farklı alt örneklemler üzerinde eğitiyor.
3. **Doğrulama:** [test_baseline_strategies.py](tests/test_baseline_strategies.py); altı algoritmanın tamamı için doğru batch sayısı, tekrarsızlık, geçerli indeks sınırları, eksik/boş havuz davranışı, elle doğrulanmış matematiksel puanlama (LC / Margin / Entropy ayrışma testi dahil), `cdist` uzaklık eşleşmesi, QBC 5-model sınıf koruyan farklı alt örneklemler ve tüm dört sınıflandırıcıyla deterministik QBC uyumu ile eşit puanlarda seed kontrollü seçimi doğruluyor. `python -m pytest -q -W error` ile **75 otomatik test** sıfır uyarıyla geçti.

## Faz 11 · Proposed Hybrid Algorithm

1. **Dinamik Hibrit seçim algoritması geliştirildi.** [src/strategies/dynamic_hybrid.py](src/strategies/dynamic_hybrid.py) içinde önerilen `DynamicHybridSampling` (varsayılan `alpha=0.50`, kayıt adı `dynamic_hybrid`) eklendi. Her batch başında normalize Shannon entropisi `H(x) ∈ [0, 1]` modelden bir kez hesaplanıp batch boyunca sabit tutuluyor; başlangıç minimum Öklid uzaklıkları `d(x) = min_{z ∈ L} ||x - z||_2` parçalı BLAS ile hesaplanıp kalan adaylar üzerinde Min-Max normalizasyonla `V(x) ∈ [0, 1]` skoruna dönüştürülüyor (tüm uzaklıklar eşitse `0,0` döndürülüyor) ve hibrit skor `S(x) = α H(x) + (1 - α) V(x)` ile hesaplanıyor.
2. **Batch içi dinamik uzaklık güncellemesi uygulandı.** Her adımda en yüksek `S(x)` puanlı aday (eşitlikte seed kontrollü) seçildikten sonra kalan tüm adayların bu yeni seçilen örneğe Öklid uzaklığı parçalı biçimde hesaplanıyor, mevcut minimum uzaklıklarla karşılaştırılıp küçük olan saklanıyor (`update_min_distances_to_point`), `V(x)` kalan adaylar üzerinde yeniden normalize ediliyor ve `S(x)` güncellenerek sıradaki örneğe geçiliyor.
3. **Ablation bileşenleri ortak çekirdekten üretildi.** Aynı entropi/uzaklık/normalizasyon bileşenleri kullanılarak [src/strategies/static_hybrid.py](src/strategies/static_hybrid.py) (`StaticHybridSampling`, batch içi güncelleme yok) ve [src/strategies/dynamic_diversity.py](src/strategies/dynamic_diversity.py) (`DynamicDiversitySampling`, `alpha=0.0` ile saf dinamik çeşitlilik) geliştirildi ve `StrategyRegistry`'ye kaydedildi.

| Kayıt adı | Modül | Entropi `H(x)` | Çeşitlilik `V(x)` | Batch içi güncelleme |
| --- | --- | :---: | :---: | :---: |
| `dynamic_hybrid` | [dynamic_hybrid.py](src/strategies/dynamic_hybrid.py) | Sabit (`α = 0,50`) | Dinamik Min-Max | Evet |
| `static_hybrid` | [static_hybrid.py](src/strategies/static_hybrid.py) | Sabit (`α = 0,50`) | Statik Min-Max | Hayır |
| `dynamic_diversity` | [dynamic_diversity.py](src/strategies/dynamic_diversity.py) | Yok (`α = 0,00`) | Dinamik Min-Max | Evet |

- **Doğrulama:** [test_hybrid_strategies.py](tests/test_hybrid_strategies.py); `alpha=1,0` iken `EntropySampling` ile ve `alpha=0,0` iken `DynamicDiversitySampling` ile (eşitlik bozma ve gerçek Digits dahil) birebir aynı seçimin üretildiğini, statik vs dinamik hibritin sıkışık kümelerde farklılaştığını, artımlı güncellenen minimum uzaklıkların `L ∪ B_t` üzerine sıfırdan hesaplanan kesin Öklid uzaklıklarıyla `10⁻¹²` hassasiyette eşleştiğini, eşit uzaklıklarda sıfır döndürüldüğünü, tekrarsız ve doğru boyutlu batch üretimini doğruluyor. `python -m pytest -q -W error` ile **84 otomatik test** sıfır uyarıyla geçti.

## Faz 12 · Active Learning Engine

1. **Uçtan uca aktif öğrenme motoru (`ActiveLearner`) oluşturuldu.** [src/active_learning/active_learner.py](src/active_learning/active_learner.py); `Dataset`, `ModelFactory`, `BaseStrategy`, `PoolManager`, `Oracle`, `Evaluator` ve `ResultLogger` bileşenlerini tek bir otomatik döngüde birleştiriyor. Her turda güncel etiketli havuz alınıyor, sınıflandırıcı sıfırdan yeniden oluşturulup eğitiliyor, test kümesi üzerinde performans ve süre ölçülüyor, sonuç kaydediliyor; hedef bütçeye ulaşılmadıysa stratejiyle sonraki batch seçilip `Oracle` üzerinden etiketleniyor ve havuz güncelleniyor.
2. **Kesin raporlama bütçesi planlayıcısı (`build_budget_schedule`) eklendi.** `%5`'ten `%50`'ye `%1`'lik adımlarla ilerlerken yuvarlama kayması veya aşım oluşmaması için her `%1` adımı ve tüm raporlama bütçeleri (`%5, %10, ..., %50`) kesin örnek sayılarına hizalandı (`Digits`: `72 → 718`, `46` tur, `14–15` örnek/tur; `HAR`: `368 → 3.676`, `46` tur, `73–74` örnek/tur). Böylece aynı `(veri seti, seed)` altındaki tüm stratejiler birebir aynı başlangıç havuzuyla ve aynı örnek sayısı ızgarasında değerlendiriliyor.
3. **Tur bazlı sonuç kaydedici (`ResultLogger`) geliştirildi.** [src/active_learning/result_logger.py](src/active_learning/result_logger.py), her turun sınıflandırma metriklerini, eğitim/seçim/çıkarım sürelerini, kazanılan örnek indekslerini ve etiketlerini, ayrıca strateji entropi/çeşitlilik özet istatistiklerini CSV ve JSON formatlarında dışa aktarıyor.
4. **Doğrulama:** [test_active_learner.py](tests/test_active_learner.py); Digits ve HAR için 46 turlu bütçe takviminin tüm raporlama kilometre taşlarına tam oturduğunu, her turda yeni model nesnesi üretildiğini, test/etiket sızıntısı ve yinelenen seçim olmadığını, aynı seed altında tüm stratejilerin birebir aynı 0. tur metrikleriyle başladığını, tekrarlanan koşuların bit-birebir aynı çıktıyı verdiğini ve CSV/JSON kayıt bütünlüğünü doğruluyor. `python -m pytest -q -W error` ile **87 otomatik test** sıfır uyarıyla geçti.

## Faz 13 · İlk uçtan uca çalışan prototip

1. **Uçtan uca Digits + Logistic Regression prototipi çalıştırıldı.** [src/experiments/prototype.py](src/experiments/prototype.py), ön işlenmiş **Digits** üzerinde **Logistic Regression** ile `seed=42`, `%5 → %10` etiket bütçesi (`72 → 144` örnek, `%1` batch, `6` tur) ve `alpha=0.50` ayarlarında **Random**, **Entropy** ve **Dynamic Hybrid** stratejilerini aynı başlangıç havuzuyla çalıştırdı.
2. **CSV, JSON ve Macro F1 öğrenme eğrisi üretildi.** Tur bazlı sonuçlar [phase13_prototype_digits_lr.csv](results/tables/phase13_prototype_digits_lr.csv) ve [phase13_prototype_summary.json](results/tables/phase13_prototype_summary.json) dosyalarına, Macro F1 öğrenme eğrisi [src/visualization/prototype_plots.py](src/visualization/prototype_plots.py) ile [phase13_prototype_macro_f1.png](results/figures/phase13_prototype_macro_f1.png) ve [phase13_prototype_macro_f1.pdf](results/figures/phase13_prototype_macro_f1.pdf) olarak kaydedildi. Bu tek-seed, kısa-bütçe (`%5 → %10`) koşu sistemin uçtan uca çalıştığını doğrulamak içindir; istatistiksel strateji karşılaştırması 10 seed ve `%50` bütçeli deneylerde yapılacaktır.

```bash
source .venv/bin/activate
python -W error -m src.experiments.prototype
python -m pytest -q -W error
```

### Prototip Macro F1 sonuçları (`Digits`, `Logistic Regression`, `seed=42`, `α=0,50`)

| Strateji | %5 (`n=72`) | %6 (`n=86`) | %7 (`n=101`) | %8 (`n=115`) | %9 (`n=129`) | %10 (`n=144`) | AULC (Macro F1) | Toplam seçim süresi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | `0,8506` | `0,8741` | `0,8840` | `0,8861` | `0,9117` | `0,9041` | `0,8867` | `0,0003 s` |
| Entropy | `0,8506` | `0,8487` | `0,8792` | `0,9108` | `0,9202` | `0,9111` | `0,8880` | `0,0026 s` |
| Dynamic Hybrid | `0,8506` | `0,8636` | `0,8736` | `0,8719` | `0,8848` | `0,8969` | `0,8735` | `0,0134 s` |

### Seçilen indeks karşılaştırması ve yeniden üretilebilirlik

- **Ortak başlangıç:** Üç stratejinin tamamı aynı `72` başlangıç örneğiyle başladı ve 0. turda birebir aynı `0,8506` Macro F1 (`%85,00` Accuracy) üretti; her strateji 5 turda toplam `72` benzersiz yeni örnek seçti.
- **İndeks örtüşmesi (`72` yeni örnek üzerinden):** `Random ↔ Entropy` `4` ortak örnek (`Jaccard = 0,0286`), `Random ↔ Dynamic Hybrid` `1` ortak örnek (`Jaccard = 0,0070`), `Entropy ↔ Dynamic Hybrid` `28` ortak örnek (`Jaccard = 0,2414`). Bu dağılım, Dynamic Hybrid'in belirsizlik bileşeninden yararlanırken seçilen örneklerin büyük bölümünü dinamik çeşitlilik etkisiyle farklılaştırdığını doğruluyor.
- **Yeniden üretilebilirlik ve testler:** Prototipin baştan tekrar çalıştırılmasında tüm başlangıç indeksleri, tur bazlı seçilen indeksler/etiketler ve test metrikleri bit-birebir eşleşti (`reproducibility_verified = True`). `python -m pytest -q -W error` ile **88 otomatik test** sıfır uyarıyla geçti ([test_prototype.py](tests/test_prototype.py) dahil).

## Faz 14 · Pilot deney ve optimizasyon

1. **Test sızıntısız eğitim-içi doğrulama (CV) ile hiperparametre değerlendirmesi yapıldı.** [src/experiments/pilot.py](src/experiments/pilot.py), yalnızca `X_train` üzerinde **Digits** için `StratifiedKFold(5)` ve **UCI HAR** için kişi-ayrık `StratifiedGroupKFold(3)` (`train_subjects` gruplu) kullanarak dört modelin aday hiperparametrelerini karşılaştırdı ([phase14_cv_tuning.csv](results/tables/phase14_cv_tuning.csv)).
2. **Apple M2 (8 GB RAM, 8 çekirdek) kaynak ve hız optimizasyonları uygulandı.**
   - **Parçalı uzaklık hesabı:** HAR boyutlarında (`3.676 × 3.676 × 561`) `chunk_size ∈ {256, 512, 1024}` karşılaştırıldı; `chunk_size=512` sıfır sayısal farkla en hızlı (`0,118 s`) ve düşük bellekli (`229,7 MiB`) ayar olarak sabitlendi.
   - **CPU iş parçacığı sınırı:** HAR üzerinde (`n=1.838`) `n_jobs ∈ {1, 2, 4}` ölçüldü; `n_jobs=4` (`8` çekirdeğin yarısı) bellek yükünü güvenli tutarken Random Forest'ı `3,63×` (`1,281 s → 0,353 s`), XGBoost'u `1,78×` (`3,487 s → 1,961 s`) hızlandırdı.
   - **QBC + SVM optimizasyonu:** [src/strategies/query_by_committee.py](src/strategies/query_by_committee.py) içinde komite üyeleri yalnızca sınıf oyu (`predict()`) ürettiği için SVM komite üyelerinde gereksiz 5-katlı Platt kalibrasyonu kapatıldı (`probability=False`).
3. **Model hiperparametreleri sabitlendi ve ana deney konfigürasyonu donduruldu.** Eğitim-içi CV sonuçları ve çalışma süresi dengesine göre nihai ayarlar [configs/experiment.yaml](configs/experiment.yaml) dosyasına işlendi ve [configs/frozen_benchmark.yaml](configs/frozen_benchmark.yaml) olarak donduruldu (`config_frozen: true`, `frozen_at_phase: 14`).

| Model | Sabitlenen hiperparametreler | Digits CV Macro F1 | HAR kişi-ayrık CV Macro F1 | Karar gerekçesi |
| --- | --- | ---: | ---: | --- |
| `logistic_regression` | `C=1.0`, `max_iter=1000`, `solver=lbfgs` | `0,9693 ± 0,0069` | `0,9218 ± 0,0031` | HAR'da en yüksek ve en düşük varyanslı CV skoru |
| `random_forest` | `n_estimators=100`, `max_depth=null`, `n_jobs=4` | `0,9720 ± 0,0083` | `0,8974 ± 0,0156` | `200` ağaçla HAR farkı yalnızca `0,0004` iken eğitim `~1,6×` hızlı |
| `svm` | `kernel=rbf`, `C=1.0`, `gamma=scale`, `probability=true` | `0,9805 ± 0,0056` | `0,9218 ± 0,0034` | Digits'te en yüksek, HAR'da en kararlı (`std=0,0034`) ayar |
| `xgboost` | `n_estimators=100`, `max_depth=4`, `lr=0.1`, `subsample=0.8`, `colsample_bytree=0.8`, `n_jobs=4` | `0,9679 ± 0,0114` | `0,9150 ± 0,0086` | Başlangıç `200/depth=6` ayarını her iki veri setinde geçti (`+0,80` puan HAR) ve `1,84×` hızlandı |

### 72 koşuluk tam pilot matrisi sonuçları (`Digits` ve `HAR` × `4` model × `9` strateji, `%5 → %10`, `seed=42`)

Dondurulmuş konfigürasyonla tüm 9 strateji (`random`, `least_confidence`, `margin`, `entropy`, `static_diversity`, `qbc`, `dynamic_hybrid`, `static_hybrid`, `dynamic_diversity`), 4 model ve 2 veri seti üzerinde `72` pilot koşunun tamamı `3 dk 43 sn` içinde sıfır hata ve sıfır uyarıyla tamamlandı ([phase14_pilot_runs.csv](results/tables/phase14_pilot_runs.csv), [phase14_pilot_summary.json](results/tables/phase14_pilot_summary.json)).

| Veri seti | Model | Ort. 6-tur eğitim süresi | QBC 5-adım seçim süresi | Dynamic Hybrid 5-adım seçim süresi | Gözlenen tepe RSS |
| --- | --- | ---: | ---: | ---: | ---: |
| Digits | Logistic Regression | `0,026 s` | `0,140 s` | `0,013 s` | `446,5 MiB` |
| Digits | Random Forest | `0,388 s` | `1,968 s` | `0,080 s` | `453,8 MiB` |
| Digits | SVM | `0,110 s` | `0,239 s` | `0,061 s` | `454,0 MiB` |
| Digits | XGBoost | `0,654 s` | `2,619 s` | `0,022 s` | `459,8 MiB` |
| UCI HAR | Logistic Regression | `0,207 s` | `1,184 s` | `1,482 s` | `471,5 MiB` |
| UCI HAR | Random Forest | `0,748 s` | `3,732 s` | `1,568 s` | `522,4 MiB` |
| UCI HAR | SVM | `1,081 s` | `13,785 s` | `4,436 s` | `547,2 MiB` |
| UCI HAR | XGBoost | `7,884 s` | `30,124 s` | `1,320 s` | `1.761,0 MiB` |

- **Bellek ve test doğrulaması:** Tüm 72 pilot koşu boyunca maksimum süreç belleği `1.761,0 MiB` (`1,72 GiB`, 8 GB Apple M2 sınırının oldukça altında) ölçüldü. `python -m pytest -q -W error` ile **91 otomatik test** sıfır uyarıyla geçti ([test_pilot.py](tests/test_pilot.py) dahil).

## Faz 15 · Experiment Management System

1. **Otomatik deney yöneticisi (`ExperimentManager`) geliştirildi.** [src/experiments/experiment_manager.py](src/experiments/experiment_manager.py), `run_experiment()`, `run_specs()` ve `run_grid()` arayüzleriyle tüm `dataset × model × strategy × seed` kombinasyonlarını kullanıcı müdahalesi olmadan sırayla çalıştırabiliyor ve veri setlerini bellekte önbelleğe alarak tekrarlı disk okumalarını önlüyor.
2. **Benzersiz kimlik, zaman/durum takibi, kesinti koruması ve otomatik birleştirme eklendi.**
   - **Kimlik ve klasörleme:** Her deney için parametre tabanlı deterministik benzersiz `experiment_id` ve her deneme için `run_uuid` üretiliyor; çıktılar `results/<dataset>/<model>/<strategy_folder>/seed_<seed>/` (`metrics.csv`, `run_details.json`, `params.yaml`, `status.json`) hiyerarşisinde atomik geçici-dosya + `os.replace()` ile kaydediliyor. Duyarlılık analizinde varsayılan dışı `alpha` değerleri `dynamic_hybrid_alpha_0.25` gibi çakışmasız klasörlere ayrılıyor.
   - **Atlama ve kaldığı yerden devam:** `inspect_status()` yalnızca `status == "completed"` kaydını değil, `metrics.csv` satır sayısının beklenen tur sayısına eşitliğini, `NaN` yokluğunu ve `run_details.json`/`params.yaml` bütünlüğünü kontrol ediyor. Tamamlanan deneyler atlanıyor; `running` durumunda kesintiye uğramış, eksik veya başarısız deneyler otomatik olarak baştan çalıştırılıyor.
   - **Hata kaydı ve konsolidasyon:** Başarısız koşular yığın iziyle `results/failed_experiments.jsonl` dosyasına işlenip kalan deneylerin sürmesi sağlanıyor (`continue_on_error=True`). `consolidate_results()` tüm tamamlanan koşuları tek bir birleştirilmiş CSV ve durum manifesti tablosuna topluyor.
3. **Doğrulama:** [test_experiment_manager.py](tests/test_experiment_manager.py); benzersiz ID ve klasör adlandırmasını, 6 koşuluk ızgara yürütme ve ikinci koşuda 6/6 atlama davranışını, bozulmuş/yarım kalmış koşunun (`status="running"`, kırpılmış CSV) otomatik algılanıp yeniden başlatılmasını, başarısız deneyin loglanırken diğer koşuların tamamlanmasını ve otomatik CSV/manifest birleştirmeyi doğruluyor. `python -m pytest -q -W error` ile **94 otomatik test** sıfır uyarıyla geçti.

## Faz 16 · Full Supervised Benchmark

1. **80 tam gözetimli referans modeli dondurulmuş konfigürasyonla eğitildi.** [src/experiments/full_supervised.py](src/experiments/full_supervised.py), [configs/frozen_benchmark.yaml](configs/frozen_benchmark.yaml) ayarlarıyla **2 veri seti × 4 sınıflandırıcı × 10 seed (`80` koşu)** için eğitim havuzunun `%100`'ünü kullanarak tüm modelleri eğitti ve test kümesinde değerlendirdi.
2. **Sonuçlar atomik olarak kaydedildi ve doğrulandı.** Tüm 80 koşu [full_supervised_runs.csv](results/tables/full_supervised_runs.csv) dosyasına, 10 seed'lik `Mean ± Std` referans özetleri [full_supervised_summary.csv](results/tables/full_supervised_summary.csv) ve [full_supervised_summary.json](results/tables/full_supervised_summary.json) dosyalarına kaydedildi. Toplam model eğitim süresi `149,02 s` (`~3 dk 7 sn` duvar saati) sürdü ve 80 koşunun tamamında olasılık matrisleri doğrulandı (`all_probabilities_valid = True`).

```bash
source .venv/bin/activate
python -W error -m src.experiments.full_supervised
python -m pytest -q -W error
```

### Tam gözetimli 10-seed referans performansları (`%100` eğitim verisi, `Mean ± Std`)

| Veri seti | Sınıflandırıcı | Accuracy | Macro Precision | Macro Recall | Macro F1 | Ort. eğitim süresi |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Digits | Logistic Regression | `0,9722 ± 0,0000` | `0,9721 ± 0,0000` | `0,9719 ± 0,0000` | `0,9719 ± 0,0000` | `0,010 s` |
| Digits | Random Forest | `0,9689 ± 0,0037` | `0,9697 ± 0,0037` | `0,9685 ± 0,0037` | `0,9685 ± 0,0037` | `0,095 s` |
| Digits | SVM (RBF) | `0,9750 ± 0,0000` | `0,9760 ± 0,0000` | `0,9748 ± 0,0000` | `0,9748 ± 0,0000` | `0,206 s` |
| Digits | XGBoost | `0,9561 ± 0,0047` | `0,9563 ± 0,0046` | `0,9556 ± 0,0047` | `0,9555 ± 0,0048` | `0,228 s` |
| UCI HAR | Logistic Regression | `0,9539 ± 0,0000` | `0,9571 ± 0,0000` | `0,9525 ± 0,0000` | `0,9537 ± 0,0000` | `0,673 s` |
| UCI HAR | Random Forest | `0,9262 ± 0,0037` | `0,9272 ± 0,0036` | `0,9230 ± 0,0039` | `0,9242 ± 0,0038` | `1,790 s` |
| UCI HAR | SVM (RBF) | `0,9518 ± 0,0000` | `0,9525 ± 0,0000` | `0,9504 ± 0,0000` | `0,9511 ± 0,0000` | `8,074 s` |
| UCI HAR | XGBoost | `0,9467 ± 0,0018` | `0,9480 ± 0,0019` | `0,9449 ± 0,0018` | `0,9459 ± 0,0018` | `3,827 s` |

- **Öne çıkan gözlem:** Faz 14 eğitim-içi CV ile dondurulan XGBoost (`100` ağaç, `max_depth=4`, `subsample=0.8`, `colsample_bytree=0.8`, `n_jobs=4`) HAR test Macro F1 skorunu Faz 7 başlangıç ayarına göre `0,9411`'den **`0,9459 ± 0,0018`** düzeyine çıkarırken eğitim süresini `12,40 s`'den `3,83 s`'ye (`3,24×`) düşürdü.
- **Doğrulama:** `python -m pytest -q -W error` ile **96 otomatik test** sıfır uyarıyla geçti ([test_full_supervised.py](tests/test_full_supervised.py) ile 80 satır bütünlüğü, 10 benzersiz seed, atlama/devam davranışı ve olasılık geçerliliği doğrulandı).

## Faz 17 · Main Benchmark

1. **560 koşuluk ana aktif öğrenme benchmark'ı eksiksiz tamamlandı.** [src/experiments/main_benchmark.py](src/experiments/main_benchmark.py), dondurulmuş [configs/frozen_benchmark.yaml](configs/frozen_benchmark.yaml) ayarlarıyla **2 veri seti × 4 sınıflandırıcı × 7 strateji × 10 seed (`560` koşu)** matrisini belirlenen sırayla (`Digits + {LR, RF, SVM, XGBoost}` → `HAR + {LR, RF, SVM, XGBoost}`) çalıştırdı. Her koşu `%5 → %50` etiket bütçesini `%1`'lik adımlarla (`46` tur/koşu) tamamladı ve toplam **`25.760` tur kaydı** üretti (`0` başarısız, `0` eksik, toplam duvar saati `30.081,7 s` ≈ `8 sa 21 dk`).
2. **Tüm tur çıktıları, durum kayıtları ve özet tablolar atomik olarak kaydedildi.** Her deney `results/<dataset>/<model>/<strategy>/seed_<seed>/` altına (`metrics.csv`, `run_details.json`, `params.yaml`, `status.json`) işlendi; [ExperimentManager](src/experiments/experiment_manager.py) koşu sonrası `gc.collect()` çağrısıyla uzun süreçte bellek birikimini sınırladı (`tepe RSS = 2.599,2 MiB`). Birleştirilmiş sonuçlar [main_benchmark_consolidated.csv](results/tables/main_benchmark_consolidated.csv), durum manifesti [main_benchmark_manifest.csv](results/tables/main_benchmark_manifest.csv), 56 kombinasyonun 10-seed özetleri [main_benchmark_summary.csv](results/tables/main_benchmark_summary.csv) ve blok süre/bellek raporu [main_benchmark_summary.json](results/tables/main_benchmark_summary.json) dosyalarına kaydedildi.

```bash
source .venv/bin/activate
python -W error -m src.experiments.main_benchmark
python -m pytest -q -W error
```

### Blok çalışma süreleri ve kaynak özeti (`560 / 560` koşu)

| Blok (Veri seti + Model) | Koşu | Başarısız | Duvar saati | Kümülatif tepe RSS |
| --- | :---: | :---: | ---: | ---: |
| Digits + Logistic Regression | `70 / 70` | `0` | `52,8 s` | `190,9 MiB` |
| Digits + Random Forest | `70 / 70` | `0` | `522,2 s` (`8,7 dk`) | `214,1 MiB` |
| Digits + SVM (RBF) | `70 / 70` | `0` | `259,4 s` (`4,3 dk`) | `214,1 MiB` |
| Digits + XGBoost | `70 / 70` | `0` | `835,7 s` (`13,9 dk`) | `231,5 MiB` |
| UCI HAR + Logistic Regression | `70 / 70` | `0` | `785,5 s` (`13,1 dk`) | `1.034,0 MiB` |
| UCI HAR + Random Forest | `70 / 70` | `0` | `2.354,9 s` (`39,2 dk`) | `1.034,0 MiB` |
| UCI HAR + SVM (RBF) | `70 / 70` | `0` | `12.349,9 s` (`3,43 sa`) | `1.034,0 MiB` |
| UCI HAR + XGBoost | `70 / 70` | `0` | `12.918,7 s` (`3,59 sa`) | `2.599,2 MiB` |
| **Toplam (Faz 17)** | **`560 / 560`** | **`0`** | **`30.081,7 s` (`8 sa 21 dk`)** | **`2.599,2 MiB`** |

### Ana benchmark AULC (Macro F1) özeti (`%5 → %50`, 10 seed `Mean ± Std`)

| Strateji | Digits + LR | Digits + RF | Digits + SVM | Digits + XGB | HAR + LR | HAR + RF | HAR + SVM | HAR + XGB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Random | `0,9328 ± 0,0111` | `0,9277 ± 0,0072` | `0,9367 ± 0,0103` | `0,8990 ± 0,0096` | `0,9361 ± 0,0044` | `0,9117 ± 0,0045` | `0,9329 ± 0,0035` | `0,9274 ± 0,0040` |
| Least Confidence | `0,9556 ± 0,0027` | `0,9645 ± 0,0022` | `0,9464 ± 0,0038` | `0,9405 ± 0,0028` | **`0,9498 ± 0,0010`** | `0,9309 ± 0,0015` | `0,9359 ± 0,0047` | `0,9463 ± 0,0007` |
| Margin | **`0,9580 ± 0,0021`** | **`0,9669 ± 0,0021`** | `0,9458 ± 0,0051` | **`0,9417 ± 0,0023`** | `0,9498 ± 0,0008` | `0,9318 ± 0,0008` | `0,9368 ± 0,0039` | **`0,9471 ± 0,0011`** |
| Entropy | `0,9530 ± 0,0030` | `0,9587 ± 0,0034` | `0,9412 ± 0,0058` | `0,9379 ± 0,0034` | `0,9493 ± 0,0007` | `0,9252 ± 0,0019` | `0,9370 ± 0,0049` | `0,9450 ± 0,0011` |
| Static Diversity | `0,9375 ± 0,0037` | `0,9371 ± 0,0048` | `0,9339 ± 0,0033` | `0,9131 ± 0,0053` | `0,9311 ± 0,0044` | `0,9109 ± 0,0051` | `0,9216 ± 0,0071` | `0,9193 ± 0,0064` |
| QBC | `0,9543 ± 0,0032` | `0,9630 ± 0,0029` | **`0,9592 ± 0,0032`** | `0,9394 ± 0,0031` | `0,9487 ± 0,0015` | **`0,9324 ± 0,0021`** | **`0,9407 ± 0,0015`** | `0,9468 ± 0,0016` |
| Dynamic Hybrid (`α=0,50`) | `0,9479 ± 0,0035` | `0,9548 ± 0,0041` | `0,9386 ± 0,0036` | `0,9355 ± 0,0040` | `0,9429 ± 0,0022` | `0,9222 ± 0,0030` | `0,9296 ± 0,0054` | `0,9377 ± 0,0029` |

### `%10` ve `%50` etiket bütçesinde Macro F1 özeti (10 seed ortalaması, tam gözetimli referansa kıyasla)

| Veri seti + Model | Tam gözetimli (`%100`) | Random (`%10` / `%50`) | Margin (`%10` / `%50`) | Entropy (`%10` / `%50`) | QBC (`%10` / `%50`) | Dynamic Hybrid `α=0,50` (`%10` / `%50`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Digits + LR | `0,9719` | `0,8955` / `0,9613` | `0,9253` / `0,9720` | `0,9074` / `0,9720` | `0,9249` / `0,9699` | `0,9147` / `0,9660` |
| Digits + RF | `0,9685` | `0,8837` / `0,9566` | `0,9437` / `0,9763` | `0,9098` / `0,9746` | `0,9333` / `0,9716` | `0,9097` / `0,9733` |
| Digits + SVM | `0,9748` | `0,8867` / `0,9710` | `0,8933` / `0,9753` | `0,8897` / `0,9723` | `0,9148` / `0,9753` | `0,8616` / **`0,9784`** |
| Digits + XGBoost | `0,9555` | `0,8302` / `0,9413` | `0,8999` / `0,9595` | `0,8792` / `0,9589` | `0,8851` / `0,9572` | `0,8824` / `0,9562` |
| UCI HAR + LR | `0,9537` | `0,9198` / `0,9476` | `0,9374` / `0,9555` | `0,9374` / `0,9555` | `0,9385` / `0,9533` | `0,9275` / `0,9535` |
| UCI HAR + RF | `0,9242` | `0,8967` / `0,9228` | `0,9332` / `0,9294` | `0,9144` / `0,9260` | `0,9317` / `0,9299` | `0,9090` / **`0,9315`** |
| UCI HAR + SVM | `0,9511` | `0,9113` / `0,9441` | `0,9233` / `0,9498` | `0,9227` / `0,9515` | `0,9290` / `0,9485` | `0,8846` / `0,9491` |
| UCI HAR + XGBoost | `0,9459` | `0,9071` / `0,9428` | `0,9503` / `0,9471` | `0,9449` / `0,9459` | `0,9499` / `0,9452` | `0,9220` / `0,9449` |

- **Öne çıkan bulgular:**
  - `Dynamic Hybrid (α=0,50)`, 8 kombinasyonun **8/8'inde `Static Diversity`'yi**, **7/8'inde `Random`'ı** AULC (Macro F1) açısından geride bıraktı ve `%50` etiket bütçesinde **Digits + SVM (`0,9784 ± 0,0023`)** ile **UCI HAR + Random Forest (`0,9315 ± 0,0040`)** üzerinde tüm stratejiler arasındaki en yüksek son-bütçe Macro F1 skoruna ulaşarak `%100` tam gözetimli referansları dahi geçti.
  - AULC genelinde `α=0,50` ayarı, erken turlarda Öklid çeşitliliğine verilen `%50` ağırlık nedeniyle saf belirsizlik yöntemlerinin (`Margin`, `Least Confidence`, `Entropy`) ve 5-modelli `QBC`'nin gerisinde kaldı; buna karşılık `QBC`'nin seçim maliyeti özellikle HAR üzerinde çok yüksektir (ör. `HAR + XGBoost`'ta `QBC` koşu başına ort. `501,4 s` seçim süresi harcarken `Dynamic Hybrid` `12,3 s` harcıyor).
- **Doğrulama:** `python -m pytest -q -W error` ile **99 otomatik test** sıfır uyarıyla geçti ([test_main_benchmark.py](tests/test_main_benchmark.py) ile 560/560 koşu bütünlüğü, `25.760` satır, `NaN` yokluğu ve her `(dataset, model, seed)` için 7 stratejinin 0. turda birebir aynı başlangıç performansıyla başladığı doğrulandı).

## Faz 18 · Sensitivity Analysis

1. **Beş `α` ağırlığı için 400 koşuluk duyarlılık analizi tamamlandı.** [src/experiments/sensitivity.py](src/experiments/sensitivity.py), dondurulmuş [configs/frozen_benchmark.yaml](configs/frozen_benchmark.yaml) ayarlarıyla **2 veri seti × 4 sınıflandırıcı × 5 ağırlık (`α ∈ {0,00, 0,25, 0,50, 0,75, 1,00}`) × 10 seed (`400` koşu, `18.400` tur satırı)** üzerinde dinamik hibrit ağırlık duyarlılığını değerlendirdi.
2. **Faz 17 çıktıları tekrar kullanıldı ve yeni koşular atomik olarak kaydedildi.** `α=0,50` (`dynamic_hybrid`, `80` koşu) ve `α=1,00` (`entropy`, `80` koşu) için Faz 17'de hesaplanmış doğrulanmış sonuçlar `ExperimentManager` tarafından otomatik olarak tekrar kullanıldı (`160` atlama / `0` yeniden hesaplama); yalnızca yeni `α ∈ {0,00, 0,25, 0,75}` dilimleri (`240` koşu) çalıştırıldı (`0` hata, toplam duvar saati `9.108,9 s` ≈ `2 sa 32 dk`, tepe `RSS = 1.967,0 MiB`). Konsolide sonuçlar [sensitivity_consolidated.csv](results/tables/sensitivity_consolidated.csv), durum manifesti [sensitivity_manifest.csv](results/tables/sensitivity_manifest.csv), 40 kombinasyon özeti [sensitivity_summary.csv](results/tables/sensitivity_summary.csv) ve en iyi `α` raporu [sensitivity_summary.json](results/tables/sensitivity_summary.json) dosyalarına kaydedildi.

```bash
source .venv/bin/activate
python -W error -m src.experiments.sensitivity
python -m pytest -q -W error
```

### `α` duyarlılık AULC (Macro F1) tablosu (`%5 → %50`, 10 seed `Mean ± Std`)

| Veri seti + Model | `α = 0,00` (Saf Dinamik Çeşitlilik) | `α = 0,25` | `α = 0,50` *(Faz 17)* | `α = 0,75` | `α = 1,00` *(Entropy, Faz 17)* | En iyi `α` (AULC) | En iyi `α` (`%50` Macro F1) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| Digits + LR | `0,9390 ± 0,0047` | `0,9416 ± 0,0032` | `0,9479 ± 0,0035` | `0,9512 ± 0,0027` | **`0,9530 ± 0,0030`** | `1,00` | `0,75` (`0,9734`) |
| Digits + RF | `0,9389 ± 0,0058` | `0,9466 ± 0,0049` | `0,9548 ± 0,0041` | **`0,9607 ± 0,0035`** | `0,9587 ± 0,0034` | **`0,75`** | `0,75` (`0,9766`) |
| Digits + SVM | `0,9364 ± 0,0049` | `0,9379 ± 0,0036` | `0,9386 ± 0,0036` | **`0,9421 ± 0,0031`** | `0,9412 ± 0,0058` | **`0,75`** | `0,75` (`0,9798`) |
| Digits + XGBoost | `0,9155 ± 0,0049` | `0,9263 ± 0,0044` | `0,9355 ± 0,0040` | **`0,9396 ± 0,0035`** | `0,9379 ± 0,0034` | **`0,75`** | `1,00` (`0,9589`) |
| UCI HAR + LR | `0,9315 ± 0,0047` | `0,9347 ± 0,0037` | `0,9429 ± 0,0022` | `0,9480 ± 0,0018` | **`0,9493 ± 0,0007`** | `1,00` | `1,00` (`0,9555`) |
| UCI HAR + RF | `0,9110 ± 0,0051` | `0,9154 ± 0,0039` | `0,9222 ± 0,0030` | `0,9252 ± 0,0022` | **`0,9252 ± 0,0019`** | `1,00` *(≈`0,75`)* | `0,50` (`0,9315`) |
| UCI HAR + SVM | `0,9221 ± 0,0070` | `0,9245 ± 0,0064` | `0,9296 ± 0,0054` | `0,9342 ± 0,0036` | **`0,9370 ± 0,0049`** | `1,00` | `0,75` (`0,9539`) |
| UCI HAR + XGBoost | `0,9202 ± 0,0061` | `0,9273 ± 0,0048` | `0,9377 ± 0,0029` | **`0,9457 ± 0,0015`** | `0,9450 ± 0,0011` | **`0,75`** | `1,00` (`0,9459`) |

- **Öne çıkan bulgular:**
  - **Belirsizlik ağırlıklı hibrit (`α = 0,75`) belirgin iyileşme sağladı:** `α = 0,75`, varsayılan `α = 0,50` ayarına kıyasla **8/8 kombinasyonun tamamında** AULC (Macro F1) performansını yükseltti (`+0,0030` ile `+0,0080` arasında kazanç) ve standart sapmayı düşürdü.
  - **Saf entropiyi (`α = 1,00`) aşan hibrit dengesi:** `α = 0,75`, **4/8 kombinasyonda** (Digits + RF `+0,0020`, Digits + SVM `+0,0009` ve yarıya yakın varyans, Digits + XGBoost `+0,0017`, HAR + XGBoost `+0,0007`) saf entropinin AULC ortalamasını geçti; HAR + RF üzerinde ise saf entropiyle pratik olarak eşitlendi (`Δ = -0,000009`).
  - **`%50` son bütçe genellemesi:** Hibrit ağırlıklar (`α ∈ {0,50, 0,75}`), **5/8 kombinasyonda** `%50` etiket bütçesindeki en yüksek Macro F1 skorunu üretti (`Digits + SVM: 0,9798`, `Digits + RF: 0,9766`, `Digits + LR: 0,9734`, `HAR + SVM: 0,9539`, `HAR + RF: 0,9315`) ve beşinde de `%100` tam gözetimli referansın üzerine çıktı. Buna karşın saf çeşitlilik (`α = 0,00`) ve çeşitlilik ağırlıklı (`α = 0,25`) ayarlar tüm kombinasyonlarda en düşük AULC değerlerini verdi.
- **Doğrulama:** `test_active_learner.py` içindeki bellek adresi geri kazanımı (CPython `id()` yeniden kullanımı) kaynaklı test hassasiyeti nesne referansları korunarak giderildi. `python -m pytest -q -W error` ile **102 otomatik test** sıfır uyarıyla geçti ([test_sensitivity.py](tests/test_sensitivity.py) ile `400/400` koşu bütünlüğü, `18.400` satır, `160` Faz 17 tekrar kullanımı ve her `(dataset, model, seed)` için 5 `α` değerinde birebir aynı 0. tur skoru doğrulandı).

## Faz 19 · Ablation Study

1. **Dört algoritma bileşeni 320 koşu üzerinde izole edilerek karşılaştırıldı.** [src/experiments/ablation.py](src/experiments/ablation.py), dondurulmuş [configs/frozen_benchmark.yaml](configs/frozen_benchmark.yaml) ayarlarıyla **2 veri seti × 4 sınıflandırıcı × 4 ablation bileşeni × 10 seed (`320` koşu, `14.720` tur satırı)** üzerinde her bileşenin öğrenme performansına ve seçim süresine katkısını ölçtü:
   - **Sadece entropi (`entropy`):** Faz 17'den tekrar kullanıldı (`80` koşu).
   - **Sadece dinamik çeşitlilik (`dynamic_diversity`):** `DynamicDiversitySampling`, `DynamicHybridSampling(alpha=0.0)` ile `ActiveLearner` içinde bit-birebir özdeş olduğundan Faz 18 `dynamic_hybrid_alpha_0.00` çıktıları tekrar kullanıldı (`80` koşu).
   - **Entropi + statik çeşitlilik (`static_hybrid`, `α=0,50`):** Faz 19 kapsamında yeni çalıştırıldı (`80` koşu).
   - **Entropi + dinamik çeşitlilik (`dynamic_hybrid`, `α=0,50`):** Faz 17'den tekrar kullanıldı (`80` koşu).
2. **Yeni koşular atomik olarak kaydedildi ve bileşen etkileri hesaplandı.** `240` koşu önceki fazlardan doğrudan tekrar kullanılırken `80` yeni `static_hybrid` koşusu sıfır hata ile **`3.431,3 s` (`57 dk 11 sn`)** duvar saatinde tamamlandı (`tepe RSS = 1.760,4 MiB`). Çıktılar [ablation_consolidated.csv](results/tables/ablation_consolidated.csv), [ablation_manifest.csv](results/tables/ablation_manifest.csv), [ablation_summary.csv](results/tables/ablation_summary.csv) ve bileşen etki analizi [ablation_summary.json](results/tables/ablation_summary.json) dosyalarına kaydedildi.

```bash
source .venv/bin/activate
python -W error -m src.experiments.ablation
python -m pytest -q -W error
```

### Ablation AULC (Macro F1) ve dinamik güncelleme etkisi (`%5 → %50`, 10 seed `Mean ± Std`, `α=0,50`)

| Veri seti + Model | Sadece Entropi | Sadece Dinamik Çeşitlilik | Statik Hibrit | Dinamik Hibrit | Dinamik Etki (`Δ AULC`: Dinamik − Statik) | Dinamik Etki (`Δ @50%` F1) | Belirsizlik Katkısı (`Δ AULC`: Dinamik − Çeşitlilik) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Digits + LR | **`0,9530 ± 0,0030`** | `0,9390 ± 0,0047` | `0,9466 ± 0,0044` | `0,9479 ± 0,0035` | **`+0,0013`** | `-0,0017` | **`+0,0089`** |
| Digits + RF | **`0,9587 ± 0,0034`** | `0,9389 ± 0,0058` | `0,9518 ± 0,0043` | `0,9548 ± 0,0041` | **`+0,0030`** | `-0,0017` | **`+0,0159`** |
| Digits + SVM | **`0,9412 ± 0,0058`** | `0,9364 ± 0,0049` | `0,9361 ± 0,0047` | `0,9386 ± 0,0036` | **`+0,0024`** | **`+0,0005`** | **`+0,0022`** |
| Digits + XGBoost | **`0,9379 ± 0,0034`** | `0,9155 ± 0,0049` | `0,9337 ± 0,0044` | `0,9355 ± 0,0040` | **`+0,0018`** | **`+0,0022`** | **`+0,0200`** |
| UCI HAR + LR | **`0,9493 ± 0,0007`** | `0,9315 ± 0,0047` | `0,9426 ± 0,0024` | `0,9429 ± 0,0022` | **`+0,0003`** | **`+0,0008`** | **`+0,0114`** |
| UCI HAR + RF | **`0,9252 ± 0,0019`** | `0,9110 ± 0,0051` | `0,9214 ± 0,0026` | `0,9222 ± 0,0030` | **`+0,0008`** | **`+0,0016`** | **`+0,0112`** |
| UCI HAR + SVM | **`0,9370 ± 0,0049`** | `0,9221 ± 0,0070` | `0,9299 ± 0,0048` | `0,9296 ± 0,0054` | `-0,0002` | **`+0,0004`** | **`+0,0075`** |
| UCI HAR + XGBoost | **`0,9450 ± 0,0011`** | `0,9202 ± 0,0061` | `0,9385 ± 0,0030` | `0,9377 ± 0,0029` | `-0,0007` | **`+0,0018`** | **`+0,0176`** |

- **Öne çıkan bileşen bulguları:**
  - **Batch içi dinamik güncellemenin katkısı (`Dynamic Hybrid − Static Hybrid`):** Dinamik uzaklık güncellemesi, **6/8 kombinasyonda** (Digits'te **4/4**, HAR'da `LR` ve `RF`) AULC skorunu, **6/8 kombinasyonda** `%10` erken bütçe Macro F1'ini (ör. `Digits + RF: +0,0100`, `Digits + SVM: +0,0072`) ve **6/8 kombinasyonda** (HAR'da **4/4**) `%50` son bütçe Macro F1'ini iyileştirdi. Saf çeşitlilik düzeyinde de `Dynamic Diversity`, Faz 17'deki `Static Diversity` yöntemini **8/8 kombinasyonun tamamında** geride bıraktı.
  - **Belirsizlik bileşeninin belirleyici rolü (`Dynamic Hybrid − Dynamic Diversity`):** Normalize Shannon entropisinin eklenmesi **8/8 kombinasyonun tamamında** büyük AULC kazancı sağladı (`+0,0022` ile `+0,0200` arası).
  - **Ağırlık dengesi ve hesaplama maliyeti:** Eşit ağırlıkta (`α=0,50`) her iki hibrit varyant da AULC'de saf entropinin gerisinde kalırken `%50` son bütçede `Digits + SVM` (`0,9784` vs `0,9723`) ve `HAR + RF` (`0,9315` vs `0,9260`) üzerinde entropiyi geçti; Faz 18 duyarlılık analizi bu boşluğun `α=0,75` ile kapandığını göstermişti. Dinamik güncellemenin 46 tur boyunca ek seçim süresi maliyeti Digits'te `< 0,12 s`, HAR'da `3,2–8,3 s` düzeyinde kaldı.
- **Doğrulama:** `python -m pytest -q -W error` ile **106 otomatik test** sıfır uyarıyla geçti ([test_ablation.py](tests/test_ablation.py) ile `DynamicDiversitySampling ≡ DynamicHybridSampling(alpha=0.0)` bit-birebir özdeşliği, `320/320` koşu bütünlüğü, `14.720` satır, `240` önceki faz tekrar kullanımı ve 0. tur eşitliği doğrulandı).

## Faz 20 · Result Processing

1. **Tüm deney CSV çıktıları tek birleşik analiz modülünde toplandı ve denetlendi.** [src/analysis/result_processor.py](src/analysis/result_processor.py), Faz 16–19 kapsamındaki tüm beklenen koşuları (`560` ana benchmark + `400` duyarlılık + `320` ablation → **`880` benzersiz aktif öğrenme koşusu**, `40.480` tur satırı + **`80` tam gözetimli koşu** = **`960` toplam koşu**) denetledi. Eksik, yarım kalmış, başarısız veya `NaN`/yinelenen indeks içeren koşu sayısı **`0`** olarak doğrulandı (`all_complete = True`, toplam çalışma süresi **`8,95 s`**).
2. **Seed bazlı birleştirme, bütçe eğrileri, AULC, süre, `%10/%100` oranı, sınıf dağılımı ve batch yedeklilik tabloları üretildi.**
   - [processed_all_rounds.csv](results/tables/processed_all_rounds.csv) (`40.480` satır) ve [processed_per_run_metrics.csv](results/tables/processed_per_run_metrics.csv) (`880` koşu bazlı AULC, bütçe kilometre taşları, tam gözetimli oranlar ve süreler — Faz 21 Wilcoxon testlerinin doğrudan girdisi).
   - [processed_budget_curves.csv](results/tables/processed_budget_curves.csv) (`88 × 46 = 4.048` satır; 46 bütçenin tamamında 10-seed `Mean ± Std` Macro F1/Accuracy/Precision/Recall ve süre eğrileri) ile [processed_strategy_summary.csv](results/tables/processed_strategy_summary.csv) (`88` strateji özeti) ve [processed_timing_comparison.csv](results/tables/processed_timing_comparison.csv).
   - [processed_budget10_vs_full.csv](results/tables/processed_budget10_vs_full.csv) (`%10`, `%25`, `%50` etiketli başarımın `%100` tam gözetimli referansa oranı ve `%95`/`%98` eşiğine ulaşan minimum etiket bütçesi).
   - [processed_class_distribution.csv](results/tables/processed_class_distribution.csv) ve [processed_class_counts_detail.csv](results/tables/processed_class_counts_detail.csv) (`704` sınıf-detay satırı; seçilen örneklerin normalize sınıf entropisi, dengesizlik oranı ve eğitim dağılımından TV/KL sapması).
   - [processed_batch_redundancy.csv](results/tables/processed_batch_redundancy.csv) ve [phase20_result_processing_summary.json](results/tables/phase20_result_processing_summary.json) (`39.600` edinim batch'i üzerinde çiftli Öklid uzaklığı, batch içi en yakın komşu uzaklığı ve benzer örneklerin toplu seçim oranları).

```bash
source .venv/bin/activate
python -W error -m src.analysis.result_processor
python -m pytest -q -W error
```

### `%10` etiketli performansın `%100` tam gözetimli Macro F1'e oranı (`10` seed ortalaması)

| Veri seti + Model | Random | Margin | Entropy | QBC | Static Hybrid (`α=0,50`) | Dynamic Hybrid (`α=0,50`) | Dynamic Hybrid (`α=0,75`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Digits + LR | `%92,13` | **`%95,21`** | `%93,36` | `%95,16` | `%94,16` | `%94,11` | `%93,15` |
| Digits + RF | `%91,24` | **`%97,44`** | `%93,94` | `%96,37` | `%92,91` | `%93,93` | `%95,05` |
| Digits + SVM | `%90,96` | `%91,63` | `%91,26` | **`%93,84`** | `%87,65` | `%88,38` | `%89,11` |
| Digits + XGBoost | `%86,89` | **`%94,18`** | `%92,01` | `%92,64` | `%91,92` | `%92,35` | `%93,18` |
| UCI HAR + LR | `%96,44` | `%98,29` | `%98,29` | **`%98,41`** | `%97,49` | `%97,24` | `%98,14` |
| UCI HAR + RF | `%97,02` | **`%100,97`** | `%98,94` | `%100,81` | `%98,33` | `%98,35` | `%98,84` |
| UCI HAR + SVM | `%95,81` | `%97,08` | `%97,00` | **`%97,67`** | `%92,93` | `%93,00` | `%94,42` |
| UCI HAR + XGBoost | `%95,90` | **`%100,47`** | `%99,90` | `%100,43` | `%97,32` | `%97,47` | `%99,67` |

### Benzer örneklerin toplu seçim sıklığı ve sınıf dengesi (`39.600` batch, `4` model ortalaması)

Veri setine kalibre edilen yakınlık eşikleri `X_train` üzerinde hesaplandı: Digits için `p05 çiftli uzaklık = 6,68` ve `medyan 1-NN = 3,55`; UCI HAR için `p05 çiftli uzaklık = 14,84` ve `medyan 1-NN = 10,48`.

| Strateji | Digits ort. batch 1-NN uzaklığı | Digits yakın-komşu toplu seçim (`≤p05`) | Digits kesin ikiz oranı (`≤1-NN`) | HAR ort. batch 1-NN uzaklığı | HAR yakın-komşu toplu seçim (`≤p05`) | HAR kesin ikiz oranı (`≤1-NN`) | HAR seçilen sınıf IR / entropi |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| Random | `7,19` | `%44,23` | `%1,90` | `16,27` | `%48,06` | `%5,24` | `1,43` / `0,996` |
| Margin | `6,79` | `%53,61` | `%6,37` | `14,79` | `%61,12` | `%16,72` | `4,28` / `0,940` |
| Entropy (`α=1,00`) | `6,77` | `%53,96` | `%6,23` | `14,79` | `%60,92` | `%16,60` | `4,00` / `0,945` |
| QBC | `7,09` | `%47,34` | `%3,07` | `15,96` | `%50,97` | `%7,98` | `1,62` / `0,991` |
| Static Hybrid (`α=0,50`) | `7,56` | `%37,73` | `%1,83` | `18,48` | `%19,91` | `%1,35` | `2,62` / `0,968` |
| Dynamic Hybrid (`α=0,50`) | **`8,03`** | **`%29,63`** | **`%0,00`** | **`19,08`** | **`%15,23`** | **`%0,08`** | `2,61` / `0,968` |
| Dynamic Hybrid (`α=0,75`) | `7,81` | `%35,66` | `%0,47` | `18,00` | `%29,19` | `%4,69` | `2,90` / `0,964` |

- **Öne çıkan bulgular:**
  - **Toplu benzer-örnek yedekliliğinde dramatik düşüş:** Saf belirsizlik stratejileri (`Entropy`, `Margin`, `Least Confidence`) HAR'da her batch'in `%60,9–%61,1`'inde yakın-komşu çifti ve `%16,6–%16,7`'sinde kesin 1-NN ikizi seçerken, `Dynamic Hybrid (α=0,50)` yakın-komşu toplu seçimini **4× (`%15,23`)**, kesin 1-NN ikiz oranını **~200× (`%0,08`; `Static Hybrid`'in `%1,35`'inden 17× düşük)** azalttı. Digits üzerinde `Dynamic Hybrid (α=0,50)` kesin 1-NN ikiz seçimini tamamen sıfırladı (`%0,00`). `Dynamic Hybrid (α=0,75)` ise yakın-komşu yedekliliğini yarıdan fazla düşürürken (`%29,19` vs `%60,92`) yüksek AULC performansını korudu.
  - **Sınıf dengesi:** HAR üzerinde saf belirsizlik yöntemleri zor sınır sınıflarına yoğunlaşarak seçilen örneklerde `IR = 4,00–4,28` dengesizliği oluştururken, `Dynamic Hybrid` daha dengeli sınıf kapsama sağladı (`IR = 2,61–2,90`).
  - **Etiket verimliliği:** `%10` bütçede HAR üzerinde aktif öğrenme tam gözetimli performansın `%97–%101`'ine ulaştı; `Digits + XGBoost`'ta tam gözetimli F1'in `%95`'ine ulaşmak için `Random` `%23,0` etiket gerektirirken `Dynamic Hybrid (α=0,75)` yalnızca `%11,7` etiketle aynı eşiğe ulaştı.
- **Doğrulama:** `python -m pytest -q -W error` ile **111 otomatik test** sıfır uyarıyla geçti ([test_result_processor.py](tests/test_result_processor.py) ile `880/880` AL + `80/80` tam gözetimli denetimi, eksik koşu yakalama, kesin AULC / `%10` oranı matematiği, sınıf dağılımı ve sentetik kümeli vs çeşitli batch yedekliliği doğrulandı).

## Faz 21 · Statistical Analysis

1. **Seed eşleştirmeli Wilcoxon Signed-Rank + Holm-Bonferroni test paketi çalıştırıldı.** [src/analysis/statistical_analysis.py](src/analysis/statistical_analysis.py), [processed_per_run_metrics.csv](results/tables/processed_per_run_metrics.csv) içindeki `n = 10` aynı seed'li AULC (Macro F1) ve `%50` Macro F1 çiftleri üzerinde toplam **520 eşleştirilmiş iki-yönlü Wilcoxon Signed-Rank testi** (`32` ara raporda önceden belirlenen `m=4` birincil aile + `488` genişletilmiş/keşifsel aile) uyguladı ve her karşılaştırma ailesinde aile-içi hata oranını (`FWER ≤ 0,05`) kontrol etmek için adım-aşağı Holm-Bonferroni düzeltmesi (`holm_bonferroni_adjust`) hesapladı (çalışma süresi **`0,86 s`**).
2. **İstatistiksel anlamlılık ile pratik performans farkı ayrı ayrı değerlendirildi.** Her çiftli karşılaştırma için ham `p_raw`, düzeltilmiş `p_holm`, eşleştirilmiş Cohen's `d_z`, sıra-çift-serili korelasyon (`rank_biserial_r`), ortalama fark (`mean_diff`, yüzde puan `pp`) ve dört katmanlı pratik büyüklük sınıfı (`negligible < 0,20 pp`, `small 0,20–0,50 pp`, `moderate 0,50–1,50 pp`, `large ≥ 1,50 pp`; pratik anlamlılık eşiği `|Δ| ≥ 0,50 pp`) ayrı sütunlarda raporlanıp dört yorum kadranına ayrıldı (`statistically_and_practically_significant`, `statistically_significant_only_small_practical`, `practically_notable_not_holm_significant`, `neither`). Tüm çıktılar [results/stats/](results/stats) altına kaydedildi.

```bash
source .venv/bin/activate
python -W error -m src.analysis.statistical_analysis
python -m pytest -q -W error
```

### Ana benchmark 7-strateji Holm galibiyet / beraberlik / mağlubiyet tablosu (`168` tüm-çift testi, `m=21`/kombinasyon)

| Sıra | Strateji | Toplam karşılaştırma | Holm anlamlı galibiyet | Anlamlı fark yok (beraberlik) | Holm anlamlı mağlubiyet | Net Holm skoru | Ham ortalama galibiyeti |
| :---: | --- | :---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Margin | `48` | `30` | `17` | `1` | **`+29`** | `42 / 48` |
| 2 | QBC | `48` | `29` | `16` | `3` | **`+26`** | `38 / 48` |
| 3 | Least Confidence | `48` | `25` | `20` | `3` | **`+22`** | `37 / 48` |
| 4 | Entropy | `48` | `18` | `18` | `12` | **`+6`** | `27 / 48` |
| 5 | Dynamic Hybrid (`α=0,50`) | `48` | `14` | `7` | `27` | `-13` | `15 / 48` |
| 6 | Random | `48` | `3` | `11` | `34` | `-31` | `6 / 48` |
| 7 | Static Diversity | `48` | `2` | `5` | `41` | `-39` | `3 / 48` |

### Öne çıkan istatistiksel ve pratik değerlendirme bulguları (`results/stats/`)

| Karşılaştırma ailesi | Çıktı dosyası | Test sayısı | Öne çıkan istatistiksel ve pratik sonuç |
| --- | --- | :---: | --- |
| **Önceden belirlenen birincil aile (`m=4`/kombinasyon, AULC)** | [wilcoxon_preregistered_primary_m4.csv](results/stats/wilcoxon_preregistered_primary_m4.csv) | `32` | Ara rapor Bölüm IV.C protokolü (`DH vs Random`, `Entropy`, `Static Diversity`, `Static Hybrid`): `Static Diversity` **8/8** ve `Random` **6/8** Holm anlamlı galibiyet; `Entropy`'ye karşı `5/8` Holm mağlubiyeti (`Digits+SVM`, `Digits+XGB` `p_holm=0,098`, `HAR+SVM` `p_holm=0,082` anlamlı değil); `Static Hybrid`'e karşı `Digits+RF`'de `1/8` Holm anlamlı galibiyet (`+0,30 pp`, `p_holm=0,012`). Hem normalize `[0,1]` hem ham Denklem (4) `[0, 0,45]` AULC sütunlarını içerir |
| `Dynamic Hybrid (α=0,50)` vs `6` referans (AULC) | [wilcoxon_main_vs_dynamic_hybrid_050.csv](results/stats/wilcoxon_main_vs_dynamic_hybrid_050.csv) | `48` | `Static Diversity`'ye karşı **8/8** (`7`'si pratik olarak da anlamlı, `+0,81`..`+2,24 pp`), `Random`'a karşı **6/8** Holm + pratik anlamlı galibiyet (`+0,67`..`+3,65 pp`); saf belirsizlik/QBC'ye karşı `29/32` testte Holm mağlubiyeti |
| `Dynamic Hybrid (α=0,75)` vs `6` referans (AULC) | [wilcoxon_main_vs_dynamic_hybrid_075.csv](results/stats/wilcoxon_main_vs_dynamic_hybrid_075.csv) | `48` | `Entropy`'ye karşı **0/8 Holm mağlubiyeti** ve `Digits + RF`'de Holm anlamlı galibiyet (`+0,20 pp`, `p_holm = 0,0195`, küçük pratik fark); `QBC`'ye karşı 4/8 kombinasyonda istatistiksel eşitlik (44×'e kadar daha hızlı seçimle); `Static Diversity` 8/8 ve `Random` 6/8 Holm galibiyeti |
| Duyarlılık `α` çiftleri (AULC) | [wilcoxon_sensitivity_pairwise.csv](results/stats/wilcoxon_sensitivity_pairwise.csv) | `80` | `α=0,75`, varsayılan `α=0,50`'yi **7/8 kombinasyonda** Holm anlamlı biçimde geçti |
| Ablation bileşen çiftleri (AULC) | [wilcoxon_ablation_pairwise.csv](results/stats/wilcoxon_ablation_pairwise.csv) | `48` | `Dynamic Hybrid vs Static Hybrid` yalnızca `Digits + RF`'de Holm anlamlı (`+0,30 pp`, `p_holm = 0,0117`, *istatistiksel anlamlı / küçük pratik fark* kadranı); diğer 7 kombinasyonda Holm anlamlı değil (`p_holm ≥ 0,098`). Belirsizlik ekleme (`Dynamic Hybrid vs Dynamic Diversity`) ise tüm kombinasyonlarda güçlü anlamlı fark gösterdi |
| Son bütçe (`%50` Macro F1) `Dynamic Hybrid` vs referanslar | [wilcoxon_f1_at_50_vs_dynamic_hybrid.csv](results/stats/wilcoxon_f1_at_50_vs_dynamic_hybrid.csv) | `96` | **`32` Holm galibiyeti / `9` mağlubiyet**: `α=0,75` `HAR + SVM`'de `Margin` (`+0,41 pp`, `p_holm=0,039`), `Entropy` (`+0,25 pp`, `p_holm=0,039`) ve `QBC`'yi (`+0,54 pp`, `p_holm=0,012`, pratik anlamlı); `Digits + SVM`'de `Entropy` (`+0,75 pp`, `p_holm=0,020`, pratik anlamlı) ve `QBC`'yi (`+0,45 pp`, `p_holm=0,023`) geçti. `α=0,50` ise `Digits + SVM` (`+0,62 pp`, `p_holm=0,016`) ve `HAR + RF` (`+0,56 pp`, `p_holm=0,012`) üzerinde `Entropy`'yi hem istatistiksel hem pratik olarak geçti |

- **Doğrulama:** `python -m pytest -q -W error` ile tüm testler sıfır uyarıyla geçti ([test_statistical_analysis.py](tests/test_statistical_analysis.py) ile Holm-Bonferroni adım-aşağı formülü, `n=10` kesin Wilcoxon `p = 2/2¹⁰` alt sınırı, sıfır-fark beraberlik güvenliği, 4 istatistiksel/pratik kadran ayrımı ve `m=4` birincil aile dahil tüm `520` testin bütünlüğü doğrulandı).

## Faz 22 · Visualization System

1. **Tek komutta çalışan akademik görselleştirme paketi geliştirildi.** [src/visualization/benchmark_plots.py](src/visualization/benchmark_plots.py), Faz 20 ([results/tables/](results/tables)), Faz 21 ([results/stats/](results/stats)) ve ara rapor uyum çıktılarından **12 grafik grubunu** renk-körlüğü dostu Okabe–Ito paleti, net çizgi stilleri, tutarlı tipografi ve `Mean ± Std` belirsizlik bantlarıyla üretip hem **300 DPI PNG** hem vektörel **PDF** formatında [results/figures/](results/figures) altına kaydetti (**20 figür kökü = 40 dosya**, çalışma süresi **`11,63 s`**). Ayrıca `python -W error -m src.visualization.benchmark_plots` çalıştırmasında `runpy` uyarısı oluşmaması için [src/visualization/__init__.py](src/visualization/__init__.py) tembel (`__getattr__`) dışa aktarıma geçirildi.
2. **Görsel kalite kontrolü ve düzeltmeler tamamlandı.** Üretilen grafikler görsel olarak incelendi; `fig06_ablation_study` üst-sağ lejantının XGBoost çubuklarıyla çakışması üst-merkez yatay figür lejantına alınarak, `fig11_entropy_diversity_distributions` alt-sol panelinde `Dynamic Diversity` için boş sıfır `H(x)` kutusu yalnızca belirsizlik kullanan stratejiler çizilecek biçimde temizlenerek grafikler yeniden üretildi. Tüm çıktı yolları [phase22_visualization_manifest.json](results/figures/phase22_visualization_manifest.json) dosyasına kaydedildi.

```bash
source .venv/bin/activate
python -W error -m src.visualization.benchmark_plots
python -m pytest -q -W error
```

### Üretilen akademik grafikler (`results/figures/`, 300 DPI PNG + vektörel PDF)

| # | Grafik grubu | Dosyalar | İçerik |
| :---: | --- | --- | --- |
| 1 | Öğrenme eğrileri (birleşik + 8 bireysel) | [fig01_learning_curves_all_combos.png](results/figures/fig01_learning_curves_all_combos.png) ([PDF](results/figures/fig01_learning_curves_all_combos.pdf)) + [learning_curves/](results/figures/learning_curves) (`8 × 2` dosya) | `2×4` genel özet ve her veri seti–model ikilisi için ayrı `1×2` (`Macro F1` + `Accuracy`) öğrenme eğrisi (`Mean ± Std` + Tam Gözetimli kesikli referans) |
| 2 | Accuracy karşılaştırması | [fig02_accuracy_comparison.png](results/figures/fig02_accuracy_comparison.png) ([PDF](results/figures/fig02_accuracy_comparison.pdf)) | `%10` erken bütçe ve `%50` son bütçede tüm stratejilerin `Accuracy` (`Mean ± Std`) ve Tam Gözetimli referans karşılaştırması |
| 3 | Macro F1 karşılaştırması | [fig03_macro_f1_comparison.png](results/figures/fig03_macro_f1_comparison.png) ([PDF](results/figures/fig03_macro_f1_comparison.pdf)) | `%10` ve `%50` bütçelerde tüm stratejilerin `Macro F1` (`Mean ± Std`) ve Tam Gözetimli referans karşılaştırması |
| 4 | AULC karşılaştırması | [fig04_aulc_comparison.png](results/figures/fig04_aulc_comparison.png) ([PDF](results/figures/fig04_aulc_comparison.pdf)) | Tüm bütçe ekseni (`%5–%50`) boyunca `AULC (Macro F1)` performans ve standart sapma karşılaştırması |
| 5 | `α` duyarlılık analizi | [fig05_alpha_sensitivity.png](results/figures/fig05_alpha_sensitivity.png) ([PDF](results/figures/fig05_alpha_sensitivity.pdf)) | `α ∈ {0,00, 0,25, 0,50, 0,75, 1,00}` boyunca `AULC` ve `%50 Macro F1` eğrileri ile her modelin tepe noktaları |
| 6 | Ablation çalışması | [fig06_ablation_study.png](results/figures/fig06_ablation_study.png) ([PDF](results/figures/fig06_ablation_study.pdf)) | 4 bileşen (`Entropy`, `Dynamic Diversity`, `Static Hybrid`, `Dynamic Hybrid`) AULC karşılaştırması, izole `Dynamic − Static` farkı (`pp`) ve batch yakın-komşu yedeklilik düşüşü |
| 7 | Eğitim süreleri | [fig07_training_times.png](results/figures/fig07_training_times.png) ([PDF](results/figures/fig07_training_times.pdf)) | 46 turluk kümülatif model eğitim sürelerinin strateji ve modele göre log-ölçekli karşılaştırması |
| 8 | Örnek seçim süreleri | [fig08_selection_times.png](results/figures/fig08_selection_times.png) ([PDF](results/figures/fig08_selection_times.pdf)) | 45 edinim adımlık toplam sorgu seçim sürelerinin log-ölçekli karşılaştırması (`Dynamic Hybrid` vs `QBC` hızlanma avantajı) |
| 9 | `%10` / `%100` Tam Gözetimli oranı | [fig09_full_supervised_ratio.png](results/figures/fig09_full_supervised_ratio.png) ([PDF](results/figures/fig09_full_supervised_ratio.pdf)) | `%10` etiketle ulaşılan Tam Gözetimli `Macro F1` yüzdesi ve `%95` Tam Gözetimli eşiğine ulaşan minimum etiket bütçesi |
| 10 | Seed dağılımları | [fig10_seed_distributions.png](results/figures/fig10_seed_distributions.png) ([PDF](results/figures/fig10_seed_distributions.pdf)) | 8 veri seti–model kombinasyonunun tamamında 10-seed bireysel `AULC` kutu grafikleri ve seed noktaları |
| 11 | Entropi, çeşitlilik ve yedeklilik | [fig11_entropy_diversity_distributions.png](results/figures/fig11_entropy_diversity_distributions.png) ([PDF](results/figures/fig11_entropy_diversity_distributions.pdf)) | Bütçe boyunca havuz/seçilen `H(x)` ve `V(x)` eğrileri, tur-bazlı skor dağılımları ve `39.600` batch üzerinde yakın-komşu / kesin 1-NN ikiz oranları |
| 12 | Uzaklık `d(x,L_t)`, aykırı örnek ve kalibrasyon | [fig12_outlier_and_distance_analysis.png](results/figures/fig12_outlier_and_distance_analysis.png) ([PDF](results/figures/fig12_outlier_and_distance_analysis.pdf)) | Erken 10 batch vs tam koşu üst-%5 k-NN aykırı örnek seçim oranları (Digits & HAR), `d(x,L_t)`/havuz medyanı oranı ve eğitim-içi 5-fold CV 10-bin ECE |

- **Doğrulama:** `python -W error -m src.visualization.benchmark_plots` sıfır uyarıyla `11,63 s` içinde **40 figür dosyasını** (`20` PNG + `20` PDF) ve manifesti üretti; [test_visualization.py](tests/test_visualization.py) ile uçtan uca geçici dizinde 40 dosyanın sıfırdan yeniden üretimi, PNG/PDF başlık imzaları, minimum dosya boyutu ve depo figür manifest bütünlüğü doğrulandı.

## Faz 23 · Final Integration

1. **Tüm proje aşamaları tek bir komut arayüzüne bağlandı.** [main.py](main.py) oluşturularak 7 kanonik mod (`pilot`, `benchmark`, `full-supervised`, `sensitivity`, `ablation`, `analyze`, `visualize`) ve 4 yardımcı mod (`eda`, `smoke`, `prototype`, `verify`) ortak argüman ayrıştırıcı, dondurulmuş konfigürasyon seçimi (`configs/frozen_benchmark.yaml`), yapılandırılmış loglama ve temiz dosya tanıtıcısı kapatma (`close_logger_handlers`) ile birleştirildi. `--mode analyze` Faz 20 birleşik sonuç işlemeyi, Faz 21 Wilcoxon/Holm analizini ve ara rapor uyum modülünü tek adımda çalıştırıyor (`--skip-stats`, `--stats-only`, `--skip-compliance` ile ayrılabiliyor).
2. **Ara rapor birebir uyum tamamlayıcı analizleri eklendi ([interim_compliance.py](src/analysis/interim_compliance.py), `142,68 s`, sıfır test sızıntısı):**
   - **Raporlama bütçeleri ve AULC eşliği:** [interim_report_budget_milestones.csv](results/tables/interim_report_budget_milestones.csv), ara rapor Tablo II'deki `%5, %10, %20, %30, %50` (+ `%100`) metriklerini ve hem `[0, 1]` normalize hem ara rapor Denklem (4) ham yamuk alanı (`AULC_raw = AULC_norm × 0,45`) değerlerini birlikte sunuyor. [interim_report_score_distributions.csv](results/tables/interim_report_score_distributions.csv) bu 5 bütçede entropi, çeşitlilik ve bileşik hibrit skor dağılımlarını özetliyor.
   - **Yüksek uzaklık → aykırı örnek (outlier) ve `d(x, L_t)` bulgusu ([interim_report_distance_and_outliers.csv](results/tables/interim_report_distance_and_outliers.csv)):** `880` koşu (`39.600` batch) yalnızca `X_train` üzerinde tekrar oynatıldı. Eğitim havuzunda en yakın etiketli uzaklık `d(u, L_t)` ile 5-NN geometrik aykırılık skoru arasında **HAR'da `ρ = 0,93`**, **Digits'te `ρ = 0,83`** Spearman korelasyonu bulundu. Erken 10 batch'te (`%5 → %15`, rastgele temel oran `%5,0`) `Static Diversity` (`%46,7` HAR / `%41,2` Digits) ve `Dynamic Hybrid (α=0,50)` (`%43,5` HAR / `%31,9` Digits) bütçenin neredeyse yarısını üst-%5 geometrik aykırı örneklere harcarken (`Margin` `%5,1` / `%7,7`), **`Dynamic Hybrid (α=0,75)`** erken aykırı örnek seçimini HAR'da yarıya indirerek (`%22,5`) yüksek AULC ile düşük batch yedekliliğini dengeledi.
   - **Ayrıştırılmış veri yükleme ve ön işleme süresi ([interim_report_timing_breakdown.csv](results/tables/interim_report_timing_breakdown.csv)):** 5 tekrar ortalamasında Digits veri yükleme `5,5 ms` / `StandardScaler` `1,1 ms`; HAR veri yükleme `166,6 ms` / `StandardScaler` `32,7 ms` olarak ölçüldü ve eğitim/seçim/çıkarım süreleriyle birleştirildi.
   - **İkincil eğitim-içi 5-fold CV kalibrasyon tanısı ([interim_report_train_calibration.csv](results/tables/interim_report_train_calibration.csv)):** Yalnızca `X_train, y_train` üzerinde `%10` ve `%100` rejimlerinde ölçülen 10-bin ECE, Digits `%10` etiket rejiminde `SVM`'in (`ECE = 0,333 → 0,075`) ve `Random Forest`'ın (`ECE = 0,389 → 0,214`) `Logistic Regression`'a (`0,092 → 0,017`) göre belirgin biçimde düşük güven kalibrasyonu sergilediğini ve mutlak entropi ölçeklerinin modeller arasında karşılaştırılmaması gerektiğini deneysel olarak doğruladı.
3. **Son bütünlük, veri sızıntısı ve ortam denetimi çalıştırıldı.** `python -W error main.py --mode verify` komutu **`0,77 s`** içinde **7 doğrulama katmanının tamamından** geçti (`all_passed=True`):
   - **Ortam ve kütüphaneler (`PASS`):** Python `3.12.15` (`arm64`, 8 çekirdek), 10 sabitlenmiş temel kütüphane, NumPy/XGBoost çalışma zamanı ve `pip check` (`No broken requirements found.`).
   - **Konfigürasyon eşliği (`PASS`):** [configs/experiment.yaml](configs/experiment.yaml) ile [configs/frozen_benchmark.yaml](configs/frozen_benchmark.yaml) arasında `models`, `hardware` ve `active_learning` bölümleri birebir özdeş.
   - **Sıfır veri sızıntısı (`PASS`):** Digits ve UCI HAR üzerinde `StandardScaler` yalnızca eğitim havuzuna fit ediliyor (`mean`/`std` sapması `< 10⁻¹⁰`, sıfır NaN/Inf), HAR eğitim/test katılımcı kümeleri tamamen ayrık (`21` vs `9`, kesişim boş), `PoolManager` etiketsiz etiketleri gizliyor ve `Oracle` güncellemesi seçilen örneği etiketsiz havuzdan kesin olarak çıkarıyor.
   - **Deney sonuçları eksiksizliği (`PASS`):** `80/80` tam gözetimli koşu + `880/880` benzersiz aktif öğrenme koşusu (`880` bireysel `status.json` ve `metrics.csv`, `40.480` konsolide tur satırı, `0` eksik/başarısız koşu).
   - **İstatistiksel analiz, ara rapor uyumu ve görselleştirme bütünlüğü (`PASS`):** `520/520` eşleştirilmiş Wilcoxon + Holm testi (`32` önceden belirlenmiş `m=4` + `488` genişletilmiş, 7 aile), `880/880` koşuluk `d(x,L_t)`/outlier + kalibrasyon + zamanlama tabloları ve `40/40` akademik figür dosyası (`20` PNG 300 DPI + `20` PDF, geçerli dosya imzaları ve manifest).

### Faz bazlı doğrulanmış hesaplama ve üretim süreleri (Faz 16–23)

| Faz | Kapsam | Ölçülen süre |
| --- | --- | ---: |
| Faz 16 · Full Supervised Benchmark | `80` tam gözetimli (`%100`) model eğitimi | `149,02 s` (`2 dk 29 s`) |
| Faz 17 · Main Benchmark | `560` aktif öğrenme koşusu (`25.760` tur satırı) | `30.081,67 s` (`8 sa 21 dk`) |
| Faz 18 · Sensitivity Analysis | `400` koşu (`240` yeni + `160` yeniden kullanım) | `9.108,93 s` (`2 sa 32 dk`) |
| Faz 19 · Ablation Study | `320` koşu (`80` yeni + `240` yeniden kullanım) | `3.431,31 s` (`57 dk 11 s`) |
| Faz 20 · Result Processing | `960` koşu denetimi + 9 konsolide tablo + `39.600` batch yedeklilik | `8,95 s` |
| Faz 21 · Statistical Analysis | `520` eşleştirilmiş Wilcoxon Signed-Rank + Holm-Bonferroni testi (`m=4` dahil) | `0,86 s` |
| Ara Rapor Uyum Analizi | `880` koşu `d(x,L_t)`/outlier + yükleme süresi + 5-fold CV kalibrasyon | `142,68 s` (`2 dk 23 s`) |
| Faz 22 · Visualization System | `12` grafik grubu (`20` kök = `40` PNG 300 DPI + PDF figür) | `11,63 s` |
| Faz 23 · Final Integration | `main.py --mode verify` (`0,77 s`) + tam test paketi (`125` test) | `40,29 s` |

- **Doğrulama ve sürüm sabitleme:** `python -W error main.py --mode verify` (`all_passed=True`, `7/7 PASS`, `0,77 s`), `python -W error -m src.utils.environment`, `pip check` ve `python -m pytest -q -W error` (**125 passed in 40,29 s**, [test_interim_compliance.py](tests/test_interim_compliance.py) ve [test_main_cli.py](tests/test_main_cli.py) dahil) sıfır uyarıyla tamamlandı; son sürüm Git üzerinde `v1.0.1` etiketiyle sabitlendi.
