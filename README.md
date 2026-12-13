<div align="center">
  <h1>Цена торга</h1>
  <p>Извлечение максимального ценового предложения покупателя из диалога.</p>
  <p>
    <a href="https://stepik.org/lesson/2756239/step/1?unit=2796975"><img src="https://img.shields.io/badge/Stepik-Macro--F1%200.91423-34785b?style=flat-square" alt="Stepik Macro-F1 0.91423"></a>
    <img src="https://img.shields.io/badge/model-Qwen3--4B-334155?style=flat-square" alt="Qwen3-4B">
    <a href="https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/actions/workflows/ci.yml"><img src="https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  </p>
</div>

## Результат

Последняя лучшая отправка — **0.91423 Macro-F1** на Stepik.

| Goods | Realty | Services | Transport | Macro-F1 |
| ---: | ---: | ---: | ---: | ---: |
| 0.951 | 0.920 | 0.828 | 0.958 | **0.91423** |

Решение **#1859701434**. В тестовой выборке — 3 349 диалогов: 1 216 предсказаний цены и 2 133 ответа `NONE`. CSV прошёл проверку уникальности ID и точного вхождения предсказанной суммы в сообщение покупателя. На показанной истории это на 0.01209 Macro-F1 (+1.21 п.п.) выше предыдущего лучшего результата 0.90214. Оценка 0.91423 относится к конкретному отправленному CSV.

## История отправок

![История Macro-F1 успешных отправок: 0.90214, 0.89313, 0.81588 и 0.91423.](docs/assets/score-history.svg)

| Дата | Решение Stepik | Macro-F1 | Разбивка (Goods / Realty / Services / Transport) |
| --- | ---: | ---: | --- |
| 09.12.2026 · время не указано | #1856467690 | 0 | — |
| 09.12.2026 · 16:04 | #1856468211 | 0.90214 | 0.927 / 0.924 / 0.820 / 0.937 |
| 09.12.2026 · 19:12 | #1856647126 | 0.89313 | 0.945 / 0.912 / 0.768 / 0.947 |
| ≈11.12.2026 | #1858446148 | 0.81588 | 0.897 / 0.865 / 0.591 / 0.911 |
| ≈13.12.2026 | #1859675264 | 0 | — |
| ≈13.12.2026 | #1859675854 | 0 | — |
| ≈13.12.2026 | **#1859701434** | **0.91423** | **0.951 / 0.920 / 0.828 / 0.958** |

Даты с `≈` восстановлены по относительным отметкам («позавчера», «1 час назад», «16 минут назад») на снимке от 13.12.2026. Для отправок с нулевой оценкой скриншоты не показывают причину и метрики по категориям. На графике — только отправки с ненулевым результатом.

## Текущая модель

- **Базовая модель:** `Qwen/Qwen3-4B-Instruct-2507`.
- **Адаптер:** `SCAREDOFTHESIX/qwen3-4b-avito-price-fold0`.
- **Режим:** inference с опубликованными весами; дообучение в этом запуске не выполняется.
- **Пороги:** Goods — 0.45, Realty — 0.40, Services — 0.50, Transport — 0.25.

Локальная half-split оценка fallback — 0.9123. Значение 0.9265 получено после подбора порогов на всей validation и является оптимистичной оценкой, а не независимым holdout. Результат Stepik 0.91423 относится к конкретной отправленной версии.

## Задача и данные

Для каждого диалога нужно вернуть максимальную цену, которую покупатель предложил или назвал приемлемой. Ответ — точный фрагмент сообщения покупателя либо `NONE`.

![Вымышленный пример диалога: искомая цена — сумма, предложенная покупателем.](docs/assets/example.png)

Данные доступны в ZIP-архиве задания Stepik; в репозитории их нет.

| Файл | Строк | Назначение |
| --- | ---: | --- |
| `train.csv` | 19 876 | Обучение |
| `val.csv` | 3 621 | Оценка и калибровка порогов |
| `test.csv` | 3 349 | Формирование отправки |

## Запуск fallback

Нужны Python 3.12, Git и CUDA-совместимая сборка PyTorch. Для BF16-запуска в проверенном окружении использовалась A100/A800 80 GB. Сначала установите PyTorch под CUDA вашей машины, затем:

```bash
git clone https://github.com/Davidkaaa33/avito-ds_bootcamp_2027_1.git
cd avito-ds_bootcamp_2027_1

python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install -r leaderboard_fusion/requirements-qwen.txt

python leaderboard_fusion/run_public_qwen4b_inference.py \
  --archive "/path/to/stepik-development.zip" \
  --work-dir "/workspace/experiments/qwen3-fallback" \
  --mode fallback \
  --no-4bit \
  --chunk 4
```

Архив должен содержать по одному файлу `train.csv`, `val.csv` и `test.csv`. Скрипт загружает закреплённый upstream-код и публичные веса, калибрует пороги на `val.csv`, формирует `answer.csv` и запускает проверку. Результаты сохраняются в `--work-dir`, а не в Git.

После успешного запуска сохраняются `answer.csv`, `report.json`, `inference_only_manifest.json` и `reproducibility_manifest.json`. Последний фиксирует SHA256 входных и выходных файлов, commit проекта и upstream, параметры запуска и сведения об окружении. Для 4-bit режима уберите `--no-4bit` и установите совместимый `bitsandbytes`.

Подробности: [отчёт о fallback](QWEN3_4B_FALLBACK_RESULTS.md) и [инструкция воспроизведения](docs/REPRODUCIBILITY.md).

## Структура

| Путь | Содержимое |
| --- | --- |
| `leaderboard_fusion/` | Runner для Qwen3-4B fallback |
| `hybrid_cpu/` | CPU-ансамбль и эксперименты с ранжированием |
| `solve.py`, `model.py`, `lexical_rank.py` | Исходный CPU baseline |
| `docs/assets/` | Пример задачи и график истории |

## Документация

- [Model Card](MODEL_CARD.md) — архитектура, метрики, пороги и ограничения модели.
- [Data Card](DATA_CARD.md) — происхождение, состав и правила обращения с данными.
- [Architecture](docs/ARCHITECTURE.md) — схема inference pipeline.
- [Reproducibility](docs/REPRODUCIBILITY.md) — запуск, проверки и состав артефактов.
- [Roadmap](ROADMAP.md), [Experiment Register](docs/EXPERIMENT_REGISTER.md) и [Decision Log](docs/DECISIONS.md) — история разработки и обоснование выбора.

## Автоматические проверки

CPU-проверки не требуют загрузки модели или GPU:

~~~bash
python -m pip install numpy==2.3.5
python -m compileall -q leaderboard_fusion hybrid_cpu tests
python -m unittest discover -s tests -v
~~~

GitHub Actions выполняет эти проверки при push и pull request. Они проверяют вспомогательный код и формат ответа на синтетических примерах; это не заменяет оценку Macro-F1 на Stepik.

## История разработки

Полная хронология, сохранённые экспериментальные ветки и причины выбора финальной конфигурации вынесены в отдельные документы:

- [Roadmap](ROADMAP.md) — этапы разработки от CPU baseline до подтверждённого Qwen fallback.
- [Experiment register](docs/EXPERIMENT_REGISTER.md) — метрики, история отправок и каталог всех сохранённых веток.
- [Decision log](docs/DECISIONS.md) — отрицательные абляции, ошибки и решения, повлиявшие на направление работы.

Для проверки качества использовались cross-fitted / half-split validation, отдельная проверка полноты `chat_id` и проверка того, что предсказанная цена является точным фрагментом buyer-side сообщения. Full-validation score после подбора порогов отмечается как оптимистичный. Пример измеренной проблемы Services и выводы из неё приведены в [Decision Log](docs/DECISIONS.md).

## Предыдущие эксперименты

- [Hybrid v6](HYBRID_V6_RESULTS.md) — локальные эксперименты с ранжированием и ручной семантической проверкой.
- [Hybrid v4](HYBRID_V4_RESULTS.md) — предыдущая итерация эксперимента.
- [CPU и LLM](CPU_AND_LLM_RESULTS.md) — результаты локальной валидации.
- [LLM experiment](LLM_EXPERIMENT.md) — незавершённый эксперимент с внешними inference endpoints.

Исходный CPU baseline показывал 0.8496 Macro-F1 на cross-fitted validation. Это локальная метрика, её нельзя напрямую сравнивать с результатами Stepik.

## Ограничения

Архив диалогов, веса моделей, приватные предсказания и тестовые CSV не хранятся в репозитории. Код upstream и модельные артефакты имеют собственные условия использования; перед распространением проверьте лицензии.