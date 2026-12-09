# Обучение и проверка модели цены торга

Работайте из корня репозитория. Все команды читают архив локально. Каталог
`work` предназначен для промежуточных результатов и разметки переписок.

```bash
python -m pip install -r requirements.txt
archive=/path/to/data.zip
mkdir -p work
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m price_experiment --archive "$archive" baseline --output work/baseline.json
python -m price_experiment --archive "$archive" sparse --output work/sparse.json
python -m price_experiment --archive "$archive" trees --output work/trees.json
python -m price_experiment --archive "$archive" retrieval --output work/retrieval.json
```

В эксперименте 5/7 групп из `train` используются для обучения, 1/7 для
калибровки и 1/7 для фиксированной проверки. Повторные `chat_id` и группы
совпадающих диалогов остаются вместе. В отдельной оценке `val` исключены
диалоги из групп `train`. Выбор модели по вертикали и порогов использует
только калибровку. Отчёт включает парный групповой бутстрэп и разбивку
переходов между правильными, ошибочными и пустыми ответами.

## Разметка ролей

```bash
python -m price_experiment --archive "$archive" mine --limit 1500 --output work/queue.json
```

Очередь формируется по отложенным прогнозам на обучающей части. Для сравнения
с полной моделью можно добавить `--strong`. В каждом проверенном вхождении
заполните поле `role` и укажите `source: "human"` на уровне диалога.
Допустимые роли — `offer`, `rejected`, `quoted`, `materials`,
`unit_rate`, `quantity`, `time`, `other`. У неподтверждённых вхождений
оставьте `role: null`. Поле `suggested_role` помогает проверке. Исходный
`target` используется в точной задаче, в том числе когда сумма за единицу
принимается разметкой задачи.

```bash
python -m pip install -r price_experiment/requirements-neural.txt
# Установите PyTorch для своей версии CUDA, чтобы обучать крупные модели.
python -m price_experiment --archive "$archive" teacher --quantize --queue work/queue.json \
  --reviewed work/reviewed.json --output work/teacher.json --audit-report work/teacher-audit.json
python -m price_experiment --archive "$archive" encoder --bf16 \
  --annotations work/reviewed.json --annotations work/teacher.json \
  --output work/encoder.json --checkpoint work/encoder.pt
python -m price_experiment --archive "$archive" llm --quantize \
  --annotations work/reviewed.json --annotations work/teacher.json \
  --output work/llm.json --checkpoint work/llm-adapter
```

Для `--quantize` дополнительно нужен пакет `bitsandbytes` в CUDA-окружении.
Учитель оценивает роли с двумя порядками вариантов. Дополнительные метки
используются только для ролей, прошедших проверку на ручной разметке.
Энкодер использует два конца точного фрагмента, представление окна и
числовые признаки. Для одинаковых строк объединяются оценки вхождений.
LLM LoRA выбирает из допустимых однотокенных идентификаторов. Обе модели
добавляют контрастные пары только в обучение.

На CPU можно использовать `--model cointegrated/rubert-tiny2 --device cpu
--bf16 --length 192` для энкодера и `--focus Services --focus Realty`
для профильного эксперимента. Флаг `--train-last-layers 4` снижает стоимость
дообучения большого энкодера. `--training-queue work/queue.json` ограничивает
обучение отобранными диалогами, `--score-focus` ограничивает прогноз выбранными
вертикалями. Для повторного получения прогнозов используйте
`encoder --score-only --init-checkpoint work/encoder.pt` или
`llm --adapter work/llm-adapter` с моделью, токенизатором и разбиением
соответствующего обучения. Флаги `--screen-baseline work/baseline.json
--screen-limit 128` оставляют до 128 диалогов на вертикаль и выборку,
отсортированных по расстоянию до порога baseline на калибровке.
Для воспроизведения укажите фиксированные
ревизии через `--revision`. При ограничении памяти запускайте компоненты
последовательно.

## Сравнение и итоговый CSV

```bash
python -m price_experiment --archive "$archive" evaluate \
  --baseline work/baseline.json \
  --expert sparse-0.0007=work/sparse.json --expert sparse-0.002=work/sparse.json \
  --expert tree-all=work/trees.json --expert tree-services-realty=work/trees.json \
  --expert encoder=work/encoder.json --expert llm=work/llm.json \
  --output work/answer_experiment.csv --report work/quality.json
python verify_answer.py --archive "$archive" --answer work/answer_experiment.csv
```

Если доступны только CPU-компоненты, опустите аргументы для энкодера и LLM.
Независимый поиск похожих диалогов включается аргументом
`--expert retrieval=work/retrieval.json`.
Для полного обучения повторите выбранные компоненты с глобальным флагом
`--deployment` перед подкомандой. В этом режиме все строки `train`
используются для обучения, а очищенный `val` используется для калибровки.
Затем запустите `evaluate` с тем же флагом, с новыми файлами оценок и
`--locked-report work/quality.json`. Состав моделей и правило выбора
зафиксированы экспериментальным отчётом.

## Сравнение уверенности по сумме и записи

Сохраняем исходные баллы всех кандидатов из ансамбля и воспроизводим
оценку baseline. Модель сравнивает штраф за все близкие строки и штраф
за варианты, которые относятся к разным суммам.

```bash
python -m price_experiment.traces --archive "$archive" --deployment \
  --output work/traces.json
python -m price_experiment.amount_groups --archive "$archive" --traces work/traces.json \
  --output work/answer_amounts.csv --report work/amounts.json
```

В отчёте `nested_selected` отражает выбор метода во внутренних фолдах.
`descriptive_best_per_vertical` показывает результат подбора по всем
отложенным прогнозам этой же выборки и подходит для диагностики.

## Проверка с локальной Qwen

Для GGUF используется `llama-cpp-python==0.3.16`. Чекпойнт
`Qwen3-4B-Instruct-2507-Q4_K_M.gguf` из
`unsloth/Qwen3-4B-Instruct-2507-GGUF` зафиксирован на ревизии
`a06e946bb6b655725eafa393f4a9745d460374c9`. Оценки по диалогам
записываются по мере готовности, поэтому прогон можно продолжить с кэша.

```bash
python -m price_experiment.llama_rank --archive "$archive" --base work/baseline.json \
  --expert sparse-0.0007=work/sparse.json --expert tree-all=work/trees.json \
  --expert encoder-tiny=work/encoder.json --model work/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
  --output work/judge --quota Goods=0 --quota Transport=0 --quota Realty=75 \
  --quota Services=165 --split cal --split hold --split val --split test
python -m price_experiment.adjudicate --archive "$archive" --baseline work/baseline.json \
  --full-baseline work/full-baseline.json --judge-dir work/judge \
  --report work/judge-quality.json --output work/answer_judge.csv
```

Модель оценивает только разрешённые буквы для исходных строк и `NONE`.
`adjudicate` выбирает правило на группированной калибровке из `train`.
Цена из группы `test` проверяется через обычный `verify_answer.py`.

## Сравнение по отложенным оценкам двух обучений

```bash
python -m price_experiment.traces --archive "$archive" --output work/reduced-traces.json
python -m price_experiment.trace_stack --archive "$archive" \
  --traces work/reduced-traces.json --full-traces work/traces.json \
  --report work/trace-stack-quality.json --output work/answer_trace_stack.csv
```

Метамодель обучается на оценках меньшего ансамбля из отдельных групп
`train`. Для итоговой калибровки она дополнительно использует часть
`val.csv`. Выбор правила по вертикали фиксируется на калибровке
из `train`. Добавление `--judge-dir work/judge` включает сохранённые
оценки Qwen.

Для отдельного контроля можно запустить `price_experiment.thresholds`,
`price_experiment.offer_gate`, `price_experiment.semantic_gate` и
`price_experiment.neighbor_gate`. Последний строит индекс из окружений
размеченных ценовых фрагментов в `train` и проверяет поправку к уверенности
на близких к порогу диалогах Realty и Services. Флаг `--verify-top1` в
GGUF-скрипте ограничивает задачу проверкой лучшего исходного кандидата.
Добавьте `--focused --context 1024`, чтобы подавать выделенную сумму и
соседние реплики. Для Qwen3-8B используйте `--no-think`.

## Смена написания цены при фиксированном решении о выдаче

```bash
python -m price_experiment.boundary_head --archive "$archive" \
  --traces work/reduced-traces.json --full-traces work/traces.json \
  --freeze-acceptance --report work/boundary.json --output work/answer_boundary.csv
```

Парная модель сравнивает написания внутри одной группы суммы. Флаг
`--freeze-acceptance` сохраняет исходное решение о выдаче цены.

В `offer_gate --commitment` проверяется поправка по признакам текущего
предложения, явного отказа и цены предыдущей покупки. Вес поправки
по каждой вертикали выбирается на группированной калибровке из `train`.

```bash
python -m price_experiment.offer_gate --commitment --archive "$archive" \
  --baseline work/baseline.json --full-baseline work/full-baseline.json \
  --answer work/answer_commitment.csv --report work/commitment.json
python -m price_experiment.merge_predictions --archive "$archive" \
  --base work/answer_boundary.csv --override Services=work/answer_commitment.csv \
  --output work/answer.csv
python verify_answer.py --archive "$archive" --answer work/answer.csv
```

Для отдельной модели Realty используйте `realty_stack`. Признак выдачи
исходной цены вычисляется по порогу, обученному в каждом внутреннем
фолде. Все варианты, включая порог итоговой модели, сравниваются по
отложенным прогнозам.

```bash
python -m price_experiment.realty_stack --archive "$archive" \
  --baseline work/baseline.json --full-baseline work/full-baseline.json \
  --expert sparse-0.0007=work/sparse.json --expert sparse-0.002=work/sparse.json \
  --expert tree-all=work/trees.json --expert tree-services-realty=work/trees.json \
  --expert encoder-tiny=work/encoder.json \
  --full-expert sparse-0.0007=work/full-sparse.json --full-expert sparse-0.002=work/full-sparse.json \
  --full-expert tree-all=work/full-trees.json --full-expert tree-services-realty=work/full-trees.json \
  --full-expert encoder-tiny=work/full-encoder.json \
  --output work/answer_realty.csv --report work/realty.json
```

Чтобы добавить эту модель к общему CSV, передайте
`--override Realty=work/answer_realty.csv` в `merge_predictions`.

После первого прогона Qwen на `cal` флаг `--service-gate-reference
work/judge/cal.json` ограничивает следующие прогоны диалогами Services
вокруг порога, зафиксированного на калибровке. Решение рассчитывается
по оценкам модели и границе её поправки.

При работе с полным обучением укажите отдельный каталог оценок
`--deployment-judge-dir` в `adjudicate` и `trace_stack`. Его оценки
для `cal` и `test` создаются через `llama_rank --deployment` на полном
baseline. `--screen-file` принимает зафиксированные на обучающей
калибровке поля `thresholds` и `service_gate_cut`. С ним выбор
диалогов для Qwen на `val.csv` не зависит от её эталонных ответов.

`judge_gate` сочетает признаки текущего предложения с небольшой поправкой
Qwen к первому кандидату. При наличии явного признака в Services решение
использует этот признак. Команда с `--screen` сохраняет диапазоны, в которых
максимальная поправка Qwen способна изменить решение на `test.csv`.

Сначала оцените `--split cal` с baseline, обученным на 5/7 групп `train`, и
`--write-training-screen work/judge_val_screen.json`. Для оценки `val.csv`
запустите `llama_rank --deployment --split cal` с полным baseline, полными
файлами экспертов, `--output work/full-judge` и
`--screen-file work/judge_val_screen.json`.

```bash
python -m price_experiment.judge_gate --archive "$archive" \
  --baseline work/baseline.json --full-baseline work/full-baseline.json \
  --judge-dir work/judge --deployment-judge-dir work/full-judge \
  --report work/judge_gate.json --screen work/judge_test_screen.json
```

Выполните `llama_rank --deployment --split test` с теми же источниками
оценок и `--screen-file work/judge_test_screen.json`. Выставьте лимиты
`--quota Goods=0 --quota Transport=0 --quota Realty=1000 --quota Services=1000`,
чтобы обработать все диалоги внутри рассчитанных границ. Затем повторите
`judge_gate` с `--output work/answer_judge_gate.csv`. В `merge_predictions`
эта модель задаёт источники Realty и Services.
