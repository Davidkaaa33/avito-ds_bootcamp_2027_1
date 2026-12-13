# Experiment register

Этот документ — реестр того, что действительно измерено или сохранено в Git. Отсутствие результата в таблице не означает нулевой score: это означает, что подтверждённая метрика не была зафиксирована в основной документации.

## Сводка измерений

| Эксперимент | Macro-F1 | Протокол | Статус / вывод |
| --- | ---: | --- | --- |
| Исходный CPU baseline | 0.8496 | Cross-fitted validation | Отправная точка. |
| Исходный CPU baseline | 0.8623 | Thresholds fitted on full validation | Оптимистичная калибровочная оценка. |
| Joint ranker + CatBoostRanker | 0.851515 | Cross-fitted validation | Незначительно выше baseline; более сложная конфигурация не стала финальной. |
| Joint ranker + CatBoostRanker | 0.860483 | Full-validation calibration | Ниже full-validation baseline 0.8623. |
| CPU ensemble + manual Services review | 0.873508 | Exploratory, full-validation calibration | Ручная проверка; не автоматический benchmark. |
| Hybrid v4 | 0.900101 | Exploratory validation | Семантический разбор и 85 изменений на validation; 111 изменений в test относительно CPU base. |
| Hybrid v6 | 0.902125 | Exploratory validation | 12 изменений в test относительно v4; KNN retrieval не включён. |
| Hybrid v6 submission #1856468211 | **0.90214** | Stepik | Подтверждённая отправка. |
| Qwen3-4B fold0 fallback | 0.9123 | Half-split validation | Локальная диагностическая оценка. |
| Qwen3-4B fold0 fallback | 0.9265 | Thresholds fitted on all validation | Оптимистичная оценка; не независимый holdout. |
| Qwen3-4B fold0 + fold1 | 0.901973 | Half-split validation | Не выбрана и не отправлялась. |
| Qwen3-4B fold0 fallback submission #1859701434 | **0.91423** | Stepik | Лучший подтверждённый результат проекта. |

Источники: `CPU_AND_LLM_RESULTS.md`, `HYBRID_V4_RESULTS.md`, `HYBRID_V6_RESULTS.md`, `QWEN3_4B_FALLBACK_RESULTS.md` и снимки Stepik, внесённые в README.

## История отправок Stepik

| Решение | Macro-F1 | Категории (Goods / Realty / Services / Transport) | Примечание |
| --- | ---: | --- | --- |
| #1856467690 | 0 | — | Причина нулевой оценки на скриншоте не указана. |
| #1856468211 | 0.90214 | 0.927 / 0.924 / 0.820 / 0.937 | Hybrid v6. |
| #1856647126 | 0.89313 | 0.945 / 0.912 / 0.768 / 0.947 | Следующая отправка. |
| #1858446148 | 0.81588 | 0.897 / 0.865 / 0.591 / 0.911 | Более поздняя отправка. |
| #1859675264 | 0 | — | Причина нулевой оценки на скриншоте не указана. |
| #1859675854 | 0 | — | Причина нулевой оценки на скриншоте не указана. |
| #1859701434 | **0.91423** | **0.951 / 0.920 / 0.828 / 0.958** | Qwen3-4B fold0 fallback; лучший результат. |

Даты и относительное время отправок приведены в [README](../README.md). Там, где исходный скриншот не показывал точную дату, она не выдаётся за точную.

## Что проверяли и что узнали

### CPU candidate ranking

- Joint ranker и CatBoostRanker дали 0.851515 cross-fitted против 0.8496 у исходного baseline.
- При подборе порогов на всей validation результат joint-модели составил 0.860483, а baseline — 0.8623.
- Вывод: небольшое улучшение cross-fitted оценки не превратилось в устойчивое преимущество во всех режимах оценки.

### Retrieval ablation

Проверялись 5, 15 и 40 соседей и пять весов смешивания. Ни один вариант не улучшил cross-fitted baseline 0.851515; выбранная по вертикалям конфигурация дала 0.836248. Retrieval не включён в финальную модель.

### Services review

Для top-150 validation диалогов по ранжированию кандидатов ручная проверка дала 42 точных совпадения; модель/политика выдала 63 не-`NONE` предсказания при 47 gold не-`NONE`. Из этих агрегатов следуют 21 false positive и 5 false negative; precision ≈ 0.667, recall ≈ 0.894, F1 = 0.763636. Это указывает на проблему ложноположительных срабатываний в Services и объясняет интерес к specialist/context-gating и hard-negative экспериментам. Это ручная проверка, не автоматический inference benchmark.

### Qwen3-4B

Финальный запуск использовал публичные веса `Qwen/Qwen3-4B-Instruct-2507` и публичный fold0 LoRA adapter. Дообучение в финальном запуске не выполнялось. Двухадаптерный вариант не был выбран: его half-split оценка оказалась ниже оценки fold0 fallback. Подробности и точные пороги — в [отчёте финальной модели](../QWEN3_4B_FALLBACK_RESULTS.md).

## Сохранённые Git-ветки

На момент подготовки этого реестра в GitHub сохранено **76 веток помимо `main`**. Ветки сгруппированы по направлению и приведены с коротким SHA текущего tip-коммита. Это указатель на сохранённые снимки кода, а не утверждение, что каждый эксперимент дал улучшение или был запущен до конца.

### Модели и эксперименты V7–V13

- [`exp/v10-cpu-boundary-stack`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/exp%2Fv10-cpu-boundary-stack) · [`372991d`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/372991d9a07c8589078862e1c549c2f7b0667fa6)
- [`exp/v10-semantic-disagreement`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/exp%2Fv10-semantic-disagreement) · [`da8e62a`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/da8e62a583e77f0547b236405df26be71aec39d9)
- [`exp/v10-services-context-cues`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/exp%2Fv10-services-context-cues) · [`27e1dee`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/27e1deece38d53f9ecc023f8db9f41eab3fad94a)
- [`exp/v10-services-specialist`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/exp%2Fv10-services-specialist) · [`cb239fa`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/cb239fad92c693fbc9e05ad1c1540f5ff445dddb)
- [`exp/v11-cpu-context-audit`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/exp%2Fv11-cpu-context-audit) · [`e466d16`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/e466d16baa1c839a28e5da2583603cfc46ec450f)
- [`exp/v11-occurrence-context`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/exp%2Fv11-occurrence-context) · [`fd36ccc`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/fd36cccd4abfae6292df8406f42ff2ae909966d7)
- [`exp/v12-conservative-corrections`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/exp%2Fv12-conservative-corrections) · [`85f3f27`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/85f3f278e53fecda24524891268bce37d3ae926c)
- [`exp/v13-template-transfer-audit`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/exp%2Fv13-template-transfer-audit) · [`0e2f515`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/0e2f515640981512c85cdd3264ab1780809fdf94)
- [`exp/v7-grouped-oof`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/exp%2Fv7-grouped-oof) · [`065cf14`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/065cf14af85ca57c1879a9cedbe6b56fc4a2b90b)
- [`exp/v7-llm-adjudicator`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/exp%2Fv7-llm-adjudicator) · [`09b72b0`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/09b72b0e60474ebe3b7f7e654a5f8fdfdcfc3d8e)
- [`exp/v7-semantic-ranker`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/exp%2Fv7-semantic-ranker) · [`831ab5e`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/831ab5efdf6ea7dc5afc720dc8518367c63d3d97)
- [`exp/v7-threshold-calibration`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/exp%2Fv7-threshold-calibration) · [`5b51e8d`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/5b51e8d07d456774a2aab1fa40037858415d3914)
- [`exp/v7-vertical-ensemble`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/exp%2Fv7-vertical-ensemble) · [`b0970a9`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/b0970a9d4adae5a737f12f4dfb9702aee39b26c6)
- [`exp/v7-vertical-mixture`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/exp%2Fv7-vertical-mixture) · [`dff4b20`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/dff4b20cf60443bacfea913ebcb8ccdeb8a93e3e)
- [`exp/v8-neural-ranker`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/exp%2Fv8-neural-ranker) · [`98f5897`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/98f5897d52d6d7d5e98e99f13584caf727e12a90)
- [`exp/v9-llm-challenger`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/exp%2Fv9-llm-challenger) · [`fb9445b`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/fb9445bc4cd6d204bccc60c63a71f26e87ab196f)
- [`exp/v9-qwen3-reranker-services`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/exp%2Fv9-qwen3-reranker-services) · [`8fc9197`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/8fc9197a24764a67133b91c8dcf169ca0a84171d)
- [`experiment/v10-commitment-gate`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv10-commitment-gate) · [`0e3fa8f`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/0e3fa8f215243016d2f2f686757f5000197e9220)
- [`experiment/v11-hybrid-expert-transfer`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv11-hybrid-expert-transfer) · [`0e3fa8f`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/0e3fa8f215243016d2f2f686757f5000197e9220)
- [`experiment/v7-grouped-oof`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv7-grouped-oof) · [`9549300`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/9549300409ebcfd247f2660563b386c3c37818f4)
- [`experiment/v8-minimal-oof-repair`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv8-minimal-oof-repair) · [`b0f0938`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/b0f093822b3f3f0776aaecaefe10edfdae6804fa)
- [`experiment/v9-role-aware-ranker`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv9-role-aware-ranker) · [`a3e1dae`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/a3e1dae27a2559e1292e208657a40b2386119ff6)

### Маршрутизация, калибровка и ранжирование V14–V25

- [`experiment/v14-source-transfer-recheck`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv14-source-transfer-recheck) · [`c0ea08f`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/c0ea08f5e6830513093ffb8621eb8e22e091c7aa)
- [`experiment/v15-crossfit-routing`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv15-crossfit-routing) · [`bc290e3`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/bc290e39bb87c599ecea4b3e8c96b8d8c0965cdd)
- [`experiment/v16-vertical-thresholds`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv16-vertical-thresholds) · [`2c24719`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/2c2471918d65c829b326c8eb6c4a8df1a554a456)
- [`experiment/v17-nested-threshold-cv`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv17-nested-threshold-cv) · [`960fa59`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/960fa593aa71bd0b601f609cc695d944d942374a)
- [`experiment/v18-full-nested-group-cv`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv18-full-nested-group-cv) · [`2e3608d`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/2e3608d7fe1a3e951c8d7b431273b6aa6e0cfa2d)
- [`experiment/v19-catboost-candidate-ranker`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv19-catboost-candidate-ranker) · [`291c9af`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/291c9af8b8a67ded4c40328d8c15591a45a43ae2)
- [`experiment/v20-querysoftmax-none-ranker`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv20-querysoftmax-none-ranker) · [`90267a8`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/90267a877b0970cbdada3c77de03a86d48f4df8a)
- [`experiment/v21-macro-balanced-querysoftmax`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv21-macro-balanced-querysoftmax) · [`806c2e3`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/806c2e37551d5471f49881579c2537ad39f8ef9f)
- [`experiment/v22-oof-meta-router`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv22-oof-meta-router) · [`1359d39`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/1359d39caa8c060370651c656ced0253643d090e)
- [`experiment/v23-transport-specialist`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv23-transport-specialist) · [`d50b766`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/d50b7668e3a65d5fb80b11fd36fc677d0aed08eb)
- [`experiment/v24-transport-confidence-router`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv24-transport-confidence-router) · [`887d523`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/887d523dc5d83f3cb5177b2afde6f03c0b9e93ba)
- [`experiment/v25-positive-f1-calibration`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv25-positive-f1-calibration) · [`3e870ef`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/3e870ef9e960e1f57ef6135a3b45d259d96994e2)

### GPU, cross-encoder и hard negatives V26–V33

- [`experiment/v26-gpu`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv26-gpu) · [`ef087d1`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/ef087d1edc9743f0981264e5e9fabd4e2009b1b0)
- [`experiment/v26-transport-seed-ensemble`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv26-transport-seed-ensemble) · [`521afc2`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/521afc2b13b34fff55c51cf3ba0417dca9533a2d)
- [`experiment/v27-dialogue-listwise`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv27-dialogue-listwise) · [`f06babd`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/f06babd49da592abbc4b3e6e8dfffa6d6723da07)
- [`experiment/v28-complementary-score-blend`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv28-complementary-score-blend) · [`9661651`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/9661651957df7c5ed755120417c3a3de220bb60e)
- [`experiment/v29-marked-cross-encoder`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv29-marked-cross-encoder) · [`f430dc4`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/f430dc4a2881e8c1c9bbaf2dbd8677087e30c800)
- [`experiment/v30-nested-v29-blend`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv30-nested-v29-blend) · [`2e57b00`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/2e57b0054c946243222d29834f2653cb4a607de1)
- [`experiment/v31-hard-negative-services-specialist`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv31-hard-negative-services-specialist) · [`8d1c413`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/8d1c41371196e0e198f2f0b0db1d2b01110184de)
- [`experiment/v32-complementary-cross-encoder-stack`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv32-complementary-cross-encoder-stack) · [`b2b454a`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/b2b454a0988a49d2508b3d6678a72f70c364889f)
- [`experiment/v33-counterfactual-hardcases`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv33-counterfactual-hardcases) · [`956a4d4`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/956a4d4b7178bf6fd72bf5a2f32fa78ab3dcf98f)
- [`experiment/v33-counterfactual-resume-fix`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv33-counterfactual-resume-fix) · [`e81c23d`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/e81c23df7220c02f2a19946d3a6e2e74cc4789a8)

### Объединённые модели V35–V39

- [`experiment/v35-unified-candidate-ranker`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv35-unified-candidate-ranker) · [`c099786`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/c0997860d37ce8cd9c802247be6baddc60a6680c)
- [`experiment/v35-v34-oof-policy`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv35-v34-oof-policy) · [`6f7838c`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/6f7838cc3c54a0d02027ce291c1323dfd9b472d8)
- [`experiment/v36-error-analysis`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv36-error-analysis) · [`701c8f5`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/701c8f528e14cf4fd06353b28815a06d0f1ae13a)
- [`experiment/v36-listwise-roberta`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv36-listwise-roberta) · [`9056576`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/905657649aba51c1b54202ec217fc8a71a2961d8)
- [`experiment/v38-candidate-meta-ranker`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv38-candidate-meta-ranker) · [`1b8d263`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/1b8d263680655530ce730d6092f9d962266e3370)
- [`experiment/v38-catboost-gpu`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv38-catboost-gpu) · [`2d35ac5`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/2d35ac5948def5587faa340020693c202b239495)
- [`experiment/v39-unified-stacked-ensemble`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fv39-unified-stacked-ensemble) · [`79e8fd4`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/79e8fd475bfe2163428923b9be6471d3b5357daa)

### Другие экспериментальные ветки

- [`experiment/a100-clean-diverse`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fa100-clean-diverse) · [`1dc0ba2`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/1dc0ba20cdd0ec10cf167523ee9bbea4e04f4bc4)
- [`experiment/cpu-diverse-experts`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fcpu-diverse-experts) · [`7341038`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/7341038df8c2e8f484061643877d14712561b413)
- [`experiment/diverse-ensemble-v1`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fdiverse-ensemble-v1) · [`74f3e78`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/74f3e7889f9da7bc403d2c755f29c890b1cba82a)
- [`experiment/diverse-expert-pool`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fdiverse-expert-pool) · [`ac8a016`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/ac8a01682e3020ecd7fe3bff83a8316142da4256)
- [`experiment/gpu-roberta-span`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fgpu-roberta-span) · [`293e645`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/293e6457788adf5b710bf269a14345b0a8edcba5)
- [`experiment/hard-negative-oof-diagnostics`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fhard-negative-oof-diagnostics) · [`0d45ee8`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/0d45ee804e442f91bdaf273fb3e6cdb0dfe21197)
- [`experiment/hybrid-v8`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fhybrid-v8) · [`b906057`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/b906057a40d9688fd80cfc2ceddf8cca6c284b6f)
- [`experiment/hybrid-v9`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fhybrid-v9) · [`8f72e30`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/8f72e30faf985585c4cfdf7541fa8f69daa7dca0)
- [`experiment/joint-action-ranker`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fjoint-action-ranker) · [`0095503`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/00955039c9b338491277a82c9624666771d2845c)
- [`experiment/leaderboard-fusion-v1`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fleaderboard-fusion-v1) · [`3feb5fc`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/3feb5fc3b28d0d19292f145be7e1d634e62cf9d8)
- [`experiment/llm-super-ensemble`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fllm-super-ensemble) · [`c302368`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/c3023684a28c981f5736b85da7251a0ccfd19bfc)
- [`experiment/mac-llm-review-v1`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fmac-llm-review-v1) · [`37a23ec`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/37a23ec26042662a034be047aff84bd35db6d4d9)
- [`experiment/mac-local-llm`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fmac-local-llm) · [`f9352f5`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/f9352f5b6bb02a555b17a6f6b3f87b41a3e0b008)
- [`experiment/selective-routing-v2`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fselective-routing-v2) · [`51dd9e4`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/51dd9e4da11cc180123129a4c33f8254af5576d0)
- [`experiment/supervised-price-extraction`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment%2Fsupervised-price-extraction) · [`d6b2d07`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/d6b2d07af6a06669eb58e9a2eb9f51ca21d19486)

### Исследования, аудит, валидация и релизы

- [`archive/pre-hybrid-v6`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/archive%2Fpre-hybrid-v6) · [`1dfe64b`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/1dfe64b7b40c84b5bdd736f080600090a93edaab)
- [`audit/supervised-price-extraction`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/audit%2Fsupervised-price-extraction) · [`54e2416`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/54e2416bbb2884893771ac2e23eec7fb0d22ec3d)
- [`docs/experiment-roadmap`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/docs%2Fexperiment-roadmap) · [`fb867d8`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/fb867d854a01a509d8b518cfe79611bbe21dc367)
- [`docs/readme-score-history`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/docs%2Freadme-score-history) · [`e94f522`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/e94f522fb929ea3052a9de0faa37a22bf8d9609c)
- [`ml-context-gate`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/ml-context-gate) · [`635a26b`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/635a26b1106f36c6dae4a2782faf173b104e2ba5)
- [`ml-price-improvement`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/ml-price-improvement) · [`cc71a39`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/cc71a3930a671093c4ded409e52ab466bf294b48)
- [`promote/qwen3-4b-fallback-091423`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/promote%2Fqwen3-4b-fallback-091423) · [`07c3c95`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/07c3c95259332b4860925809f702ac17ee5c5510)
- [`research/claude-findings-validation`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/research%2Fclaude-findings-validation) · [`d80c29e`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/d80c29e4cae496c15de86c1011eaf509ba3a7b4f)
- [`research/opensource-models`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/research%2Fopensource-models) · [`7a5a3a7`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/7a5a3a788726587fea806ccc5204aff7f6790b00)
- [`validation/repeated-train-cv`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/validation%2Frepeated-train-cv) · [`8344089`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/commit/8344089d69dfc4d49c27a278f1da4da927ad3496)

## Правило продвижения в main

Эксперимент не становится основной моделью только из-за названия ветки, большого GPU или высокого full-validation score. Для продвижения нужны:

1. Одинаковый протокол сравнения с текущим baseline.
2. Cross-fitted или nested/grouped validation без утечки между калибровкой и оценкой.
3. Проверка формата ответа и соответствия каждого предсказанного span сообщению покупателя.
4. Зафиксированные commit SHA, конфигурация и происхождение весов.
5. Если результат заявляется как Stepik score — ссылка/ID фактической отправки.

