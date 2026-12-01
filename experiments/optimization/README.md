# Реєстр експериментів оптимізації SAI-18.5

Канонічний індекс — `registry.jsonl`, артефакти великих запусків — у локальному
`runs/optimization/<experiment_id>/` та MLflow. Детальна методика/етапи —
`docs/Оптимізація_SAI-18.5.md`. Не зберігати відео/токени в індексі.

Кожна спроба: experiment_id, parent/reference_id, статус
(planned/running/run_completed/completed/failed/rejected/adopted), гіпотеза, один змінений фактор,
час початку/кінця, config path/hash, seed, split і точні ID відео/інтервали,
weights/checkpoint/source hashes, versions/hardware, precision/batch/threads,
cache state, export policy, repeats/warmup, ліміти часу/диска.

Посилання на raw logs, timings, CPU/GPU telemetry, predictions/quality metrics,
peak RAM/VRAM, еквівалентність/відхилення, run_id MLflow; причина прийняття,
відмови/OOM/зупинки й межі висновків. Planned не позначати виконаним.
Попередні записи не переписувати під новий результат: додавати новий запис
стану з тим самим experiment_id та нові артефакти; останній стан — актуальний.

Початковий historical-reference запис посилається на вже наявний звіт.
Він не означає, що reference повторено або нову оптимізацію виміряно.
