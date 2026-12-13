# Цена торга

## Текущая разработка

Активная экспериментальная ветка: [`experiment/leaderboard-fusion-v1`](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment/leaderboard-fusion-v1).

- [Авторитетный план разработки](DEVELOPMENT_PLAN.md) и [append-only журнал экспериментов](DEVELOPMENT_LOG.md).
- [V39 Nested Unified Stacked Ensemble](V39_UNIFIED_STACKED_ENSEMBLE.md) — второй уровень candidate-level stacking поверх восьми замороженных экспертов и OOF-сигналов V34/V35/V38.
- [V39 training code](v39_unified_stacked_ensemble.py), [GPU launcher](run_v39_unified_stacked_ensemble.sh) и [completion/hash checker](check_v39_status.sh).
- [Leaderboard Fusion v1 plan](LEADERBOARD_FUSION_PLAN.md)
- [External solution audit](EXTERNAL_SOLUTION_AUDIT.md) — опубликованные Macro-F1, источники и правила воспроизводимой интеграции.
- Девять внешних экспертов: Qwen3-14B, Qwen3-4B, Qwen3-8B, Qwen2.5-7B, AvitoTech/avibe, T-lite, RuModernBERT, BGE-M3 и USER-bge-m3; V39 CatBoost и альтернативный LightGBM ranker.
- [Public method references and model licences](THIRD_PARTY_METHODS.md) — leaderboard evidence, caveats and model-family provenance.
- [Complete fusion workflow](leaderboard_fusion/README.md), [background full training-and-comparison launcher](leaderboard_fusion/launch_full_ensemble_background_v1.sh), [full pipeline](leaderboard_fusion/run_full_ensemble.sh), [status checker](leaderboard_fusion/check_full_ensemble.sh), [all-expert training launcher](leaderboard_fusion/run_all_experts.sh), [causal-LM QLoRA trainer](leaderboard_fusion/train_causal_lm_family.py), [encoder span trainer](leaderboard_fusion/train_encoder_expert.py), [V39 fusion launcher](leaderboard_fusion/run_leaderboard_fusion_v1.sh), [LightGBM alternative](leaderboard_fusion/run_lightgbm_meta.sh) and [paired meta-ranker comparison](leaderboard_fusion/run_compare_meta_rankers.sh).
- [V38 CatBoost GPU report](https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/tree/experiment/v38-catboost-gpu) — grouped OOF Macro-F1 0.907056; paired interval vs V35 crosses zero, so this is a strong but not yet confirmed improvement.
- Candidate recall audit: 2,267/2,281 exact gold spans present (99.386%); 14 gold spans remain absent.

V39 uses nested grouped cross-fitting: V34/V35/V38 predictions are regenerated inside each outer-training partition rather than reusing global OOF outputs as meta-features. The leaderboard-fusion launcher accepts the existing A100X and compatible A100/A800 GPUs with at least 70 GiB VRAM; no remote GPU run has been started yet. Keep the confirmed Hybrid v6 submission and `main` unchanged until a stable, independently validated improvement is established.

Новые разработки являются экспериментальными. Подтверждённый результат Hybrid v6 ниже остаётся единственным заявленным результатом Stepik, пока новый вариант не пройдёт независимую проверку и отдельную отправку.

## Лучшая версия: Hybrid v6

**Подтверждённый результат Stepik (09.12.2026): Macro-F1 = 0,90214.**

| Метрика | Stepik (test) | Локальная val |
| --- | ---: | ---: |
| Goods | 0,927 | 0,93800 |
| Realty | 0,924 | 0,90966 |
| Services | 0,820 | 0,81633 |
| Transport | 0,937 | 0,94452 |
| **Macro-F1** | **0,90214** | **0,90212** |

Hybrid v6 = совместное ранжирование ценовых фрагментов и NONE + OOF CatBoostRanker + семантическая проверка выбранных диалогов в чате. На test проверены все 3349 строк; итоговый CSV содержит 123 изменения относительно CPU-ансамбля. Итоговый файл: `answer_hybrid_v6.csv`, SHA-256 `d63cc06292bb65eccce0bc5b6457d9cb1f02434e0d3d9a92dfe2cc5a15022325`.

### Запуск CPU-части Hybrid v6

```bash
python -m pip install -r hybrid_cpu/requirements.txt
bash hybrid_cpu/run_cpu.sh "/путь/к/Данные_для_кандидатов.zip" run_hybrid
```

Выход: `run_hybrid/answer_stack.csv`. Исходный CPU-эксперимент дал 0,851515 Macro-F1 на cross-fitted val (0,860483 после калибровки на всей val). Код перенесён из эксперимента с небольшим рефакторингом; полный повторный запуск после переноса ещё не выполнен.

Итоговый скор 0,90214 относится к **конкретному гибридному submission**, а не к автоматическому CPU-запуску или новому LLM-runner. Семантические исправления выполнены вручную с помощью LLM в чате; Kimi/Qwen не запускались. Для побайтного восстановления отправленного CSV сохранён отдельный приватный checkpoint с CPU-ответами и журналом исправлений. Восстановление из него:

```bash
python hybrid_cpu/replay_review.py --base answer_stack.csv --patch v6_private_review_patch.json --output answer_hybrid_v6.csv
```

Не публикуем исходные данные, индивидуальные ответы или журнал исправлений. [Отчёт v6](HYBRID_V6_RESULTS.md) · [CPU и LLM](CPU_AND_LLM_RESULTS.md) · [Экспериментальный LLM runner](LLM_EXPERIMENT.md).

## Предыдущий CPU baseline (0,8496)

Ниже — описание прежнего воспроизводимого решения `solve.py`, сохранённого без изменений. Все метрики и инструкции в этом разделе относятся к нему, не к Hybrid v6.


Тестовое задание Авито DS Bootcamp 2027, трек NLP + LLM. Модель извлекает из диалога максимальную цену, которую покупатель предложил или назвал приемлемой, и возвращает точный текст суммы либо `NONE`.

![Вымышленный диалог. Покупатель предлагает 10 000 ₽, продавец просит 15 000 ₽, покупатель поднимает предложение до 12 тысяч. Искомый фрагмент — 12 тысяч.](docs/assets/example.png)

*Вымышленный диалог.*

| Макро-F1 на `val.csv` | Строк в `answer.csv` | Полный запуск |
| :--- | :--- | :--- |
| **0,8496** | **3 349** | **≈8 мин** на CPU |

[Запуск](#запуск) · [Решение](#решение) · [Качество](#качество) · [Разбор ошибки](#разбор-ошибки)

## Запуск

1. Скачайте ZIP с данными на [шаге 2 задания](https://stepik.org/lesson/2756239/step/2?unit=2796975). Доступ к уроку открывается в аккаунте участника. Архив содержит `train.csv`, `val.csv` и `test.csv`.
2. Выполните команды ниже с Python 3.12. Подставьте путь к скачанному архиву.

```bash
git clone https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1.git
cd avito-ds_bootcamp_2027_1
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python solve.py --archive "/путь/к/Данные_для_кандидатов.zip" --output answer.csv
python verify_answer.py --archive "/путь/к/Данные_для_кандидатов.zip" --answer answer.csv
```

С отдельными CSV передайте `--data-dir /путь/к/данным` в `solve.py`, а в проверку передайте `--test-csv /путь/к/данным/test.csv`. Для быстрого прогона можно добавить `--lexical-only`. Макро-F1 0,8496 получен с двумя моделями CatBoost. Обучение и вычисление признаков выполняются локально. Исходные переписки и сгенерированный CSV хранятся у запускающего.

Контрольный запуск на Linux x86_64 с Python 3.12.16 занял около 8 минут. CatBoost использовал пять потоков. Повторный запуск воспроизвёл метрики и побайтно совпадающий CSV.

Проверка сверяет заголовок, набор идентификаторов и наличие каждого предсказанного ценового фрагмента в реплике покупателя. Файл записывается в UTF-8. Модуль `csv` сохраняет строковые идентификаторы и экранирует запятые внутри цены. Ниже пример формата с вымышленными данными.

```csv
chat_id,target_price
0007,"12,5к"
0011,NONE
```

## Данные и постановка

| Выборка | Строки | Строки с ценой | Использование |
| --- | ---: | ---: | --- |
| `train.csv` | 19 876 | 6 778 | Обучение моделей и выделение форматов цен |
| `val.csv` | 3 621 | 1 264 | Сравнение вариантов и выбор порогов |
| `test.csv` | 3 349 | — | Формирование файла для Stepik |

Строка содержит `chat_id`, категорию `vertical` и сообщения в JSON-поле `payload`. Поле `target` в `train.csv` и `val.csv` хранит эталонный фрагмент или `NONE`. Если покупатель называет диапазон, берём верхнюю границу.

## Решение

```mermaid
flowchart TD
    chat["Диалог"] --> spans["Ценовые фрагменты"]
    spans --> context["Лексическая модель"]
    spans --> trees["CatBoost"]
    context --> score["Ранг фрагментов"]
    trees --> score
    chat --> presence["Оценка наличия цены"]
    score --> threshold["Порог по категории"]
    presence --> threshold
    threshold --> output["Цена или NONE"]
```

1. **Извлечение кандидатов.** Регулярные выражения находят числа, суммы словами и распространённые обозначения валют и разрядности. Кандидат хранит исходные границы фрагмента, поэтому предсказание сохраняет пробелы, суффиксы и знаки внутри суммы.
2. **Ранжирование фрагментов.** Логистическая регрессия использует слова и символьные n-граммы около суммы. Две модели CatBoost оценивают денежный формат, позицию сообщения, соседние реплики, признаки торга и относительный размер суммы. Среднее оценок CatBoost объединяется с лексической оценкой с равными весами. Модель выбирает фрагмент с наибольшей оценкой среди реплик покупателя.
3. **Выбор между ценой и `NONE`.** Близкие оценки нескольких фрагментов снижают уверенность в лидере. В Goods, Transport и Realty на итоговую уверенность также влияет отдельная логистическая регрессия, которая определяет наличие подходящей цены по репликам с числами или контекстом торга. Её вес равен 0,2. Порог выбирается отдельно в каждой вертикали.

## Качество

![F1 на валидации. Goods 0,9216, Transport 0,9208, Realty 0,8647, Services 0,6914. Макро-F1 0,8496.](docs/assets/validation.svg)

Метрика Stepik — среднее четырёх F1 с равным весом вертикалей. Совпадение требует точного текста. Для эталона `12,5к` ответ `12500` уменьшает F1. Формула F1 — `2 × C / (P + T)`, где `C` — точные совпадения цены, `P` — предсказания с ценой, `T` — диалоги с эталонной ценой.

Все модели обучаются на `train.csv`. Для локальной оценки `val.csv` делится на пять частей с учётом вертикали и наличия цены. Пороги подбираются на четырёх частях и применяются к пятой. Метрика считается по объединённым прогнозам. `val.csv` также использован для выбора варианта ансамбля, поэтому таблица описывает качество в процессе разработки.

| Вертикаль | P | T | C | F1 |
| --- | ---: | ---: | ---: | ---: |
| Goods | 310 | 315 | 288 | 0,9216 |
| Transport | 745 | 745 | 686 | 0,9208 |
| Realty | 146 | 157 | 131 | 0,8647 |
| Services | 34 | 47 | 28 | 0,6914 |
| **Макро-F1** | | | | **0,8496** |

### Сравнение моделей

| Вариант | Макро-F1 на отложенных частях `val.csv` |
| --- | ---: |
| Лексическое ранжирование с поправкой на близкие оценки | 0,8252 |
| CatBoost с той же поправкой | 0,8114 |
| Ансамбль без поправки | 0,8360 |
| Ансамбль с поправкой | 0,8461 |
| **Итоговый вариант с оценкой наличия цены** | **0,8496** |

В десяти дополнительных разбиениях на пять частей средний макро-F1 вырос с 0,8395 у ансамбля до 0,8449 с поправкой на близкие оценки и до 0,8521 у итогового варианта. Для формирования `answer.csv` пороги пересчитываются на всей валидации. После этой калибровки оценка на том же `val.csv` составила **0,8623**. Команда запуска выводит пофолдовый результат в `validation_cross_fitted`, а результат после калибровки на всей валидации — в `validation_thresholds_fitted_on_all_val`.

## Разбор ошибки

На валидации генератор предложил **1 257 из 1 264** эталонных цен. Это все эталонные цены, которые дословно встречаются в репликах покупателя. Поэтому основной резерв качества — выбрать подходящий фрагмент и решить, когда вернуть `NONE`.

При проверке лексической модели нашлись диалоги Services, в которых правильная сумма была среди кандидатов, но уверенность оставалась ниже порога. Типичный случай — короткий ответ покупателя, смысл которого зависит от предыдущего вопроса. В вымышленном диалоге продавец спрашивает «Какой у вас бюджет?», и покупатель отвечает «2 000, если получится на этой неделе».

В лексическую модель добавили признаки вопроса о бюджете, контекст предыдущих реплик и повысили вес примеров Services. F1 лексической модели в этой категории вырос с 0,6316 до 0,6582 при выборе порога на всей валидации. Services остаётся самой сложной вертикалью по итоговой таблице. В ней всего 47 размеченных цен, а числа в разговорах об услугах часто обозначают время, объём работ или количество.

## Код

| Файл | Назначение |
| --- | --- |
| [`solve.py`](solve.py) | Общий запуск, расчёт метрики, подбор порогов и запись CSV |
| [`span_coverage.py`](span_coverage.py) | Чтение архива и выделение ценовых фрагментов |
| [`lexical_rank.py`](lexical_rank.py) | Лексические признаки и ранжирование |
| [`model.py`](model.py) | Структурные признаки и обучение CatBoost |
| [`presence.py`](presence.py) | Оценка наличия цены в диалоге |
| [`verify_answer.py`](verify_answer.py) | Проверка готового CSV без обучения |
| [`requirements.txt`](requirements.txt) | Версии зависимостей |
