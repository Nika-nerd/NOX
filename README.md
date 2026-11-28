# NOX

Исследовательский проект на Python для сравнения **Cognitive Learning Loop (CLL)** и классического **LoRA SFT** на локальной модели `gemma4:e4b` (macOS / MLX).

## Структура проекта

- `data/` — генератор тематических пластов (`ThematicStratum`) и раундов (`RoundSample`).
- `memory/` — строгие DB-агностичные схемы данных, промежуточный буфер эпизодов (`EpisodeBuffer`), постоянная память (`PermanentMemoryStore`) и управляемый триггер буфера (`BufferTrigger`).
- `loop/` — активная фаза `Wake` и офлайн-консолидация `Sleep`.
- `baselines/` — обёртка для LoRA SFT через `soup-cli` / MLX.
- `experiments/` — раннер 5 экспериментов и подсчёт метрик.
- `tests/` — unit-тесты валидации схем, сериализации и ссылочной целостности.

## Базовые схемы данных (`memory/schemas.py`)

- `PredictionEpisode` — вход (`input_text`), ожидание модели (`model_expectation`), эталон (`actual_reference`), ошибка предсказания (`prediction_error`), контекстные теги (`context_tags`) и точные фрагменты (`exact_fragments`).
- `LiteralNode` — `id`, дословный текст/цитата/формула (`content`), метаданные (`topic`, `source`, `version`, `round_index`), статус (`VERIFIED`, `CONTESTED`, `SUPERSEDED`, `INVALIDATED`) и причина ревизии (`revision_reason`).
- `RuleChainNode` — `id`, условие (`condition`), следствие (`consequence`), список исключений (`exceptions`), ссылки на `literal_ids` (без дублирования текста `LiteralNode`), `version`, `status` и `revision_reason`.

## Запуск тестов

```bash
python3 -m unittest discover -s tests -v
```
