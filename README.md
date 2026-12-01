# Video Event Highlights

Дипломный исследовательский проект: автоматическое обнаружение событий
и выделение значимых фрагментов видео на основе пространственно-временных моделей.

Текущее состояние: каркас (SAI-5) и GPU/видеоокружение (SAI-6) готовы.
Есть CLI для диагностики среды. Обучение, поиск событий
и API ещё не реализованы.

## Начало работы после переустановки Windows

Все команды ниже выполняются в PowerShell из корня проекта.
Сначала проверьте интерпретатор:

```powershell
python --version
python -m pip --version
```

Для каркаса нужен Python 3.11 или новее. Python 3.12.10 проверен для каркаса;
совместимость ML-стека ещё предстоит проверить в SAI-6.
Не копируйте виртуальное окружение между установками Windows:
создавайте его заново. Старое неработоспособное `.venv` для Python 3.11
удалено; рабочее окружение проекта — `.venv-dev`.

```powershell
python -m venv .venv-dev
& .\.venv-dev\Scripts\python.exe -m pip install -e .
& .\.venv-dev\Scripts\python.exe -m video_event_highlights --help
& .\.venv-dev\Scripts\veh.exe --version
```

Активация окружения не требуется; это также не требует изменения ExecutionPolicy.
При первой установке pip загружает build-зависимость setuptools.
Прямых runtime-зависимостей у базового CLI нет; `dependencies = []` не является
перечнем зависимостей ML-системы. Установка и проверка GPU/видеобиблиотек описаны
в [инструкции по среде](docs/Середовище_розробки.md); они устанавливаются отдельно
в то же `.venv-dev` и фиксируются после smoke tests.

Проверка импорта:

```powershell
& .\.venv-dev\Scripts\python.exe -c "import video_event_highlights; print(video_event_highlights.__version__)"
```

Диагностика окружения без скачивания весов и чтения датасетов:

```powershell
& .\.venv-dev\Scripts\veh.exe doctor --models --output .cache/environment-models.json
```

Эта команда требует установленного GPU/видеостека. Она проверяет арифметику CUDA,
преобразования PyTorchVideo, синтетическое видео и forward моделей со случайными
весами. Команды обучения и обработки пользовательского видео появятся позже.

## Структура

```text
src/video_event_highlights/
  data/         dataset adapters, manifests, splits, clip sampling
  video/        metadata, decoding, timestamps, export
  features/     frozen extractors and feature caches
  models/       pooling, temporal Transformer, prediction heads
  training/     training loops, losses, checkpoints, seed
  evaluation/   metrics, resource benchmarks, reports
  inference/    window predictions, postprocessing, event pipeline
  api/          local FastAPI and simple interface
  cli.py        command line entry point
configs/        shared configurations and local path example
tests/          tests added with implemented behavior
experiments/    lightweight run descriptions and report scripts
scripts/        existing document and illustration tools
docs/           agreed plan, technical plan and status
research/       source register, notes and papers
writing/        existing practice and learning texts
```

Предлагаемые команды следующих этапов: `inspect-data`, `prepare-manifest`,
`extract-features`, `train`, `evaluate`, `benchmark`, `process-video`, `serve`.
Пока это план, а не доступные команды.

## Данные и артефакты

Имеющиеся `SoccerNet/` и `data/SportsAction/` не перемещаются и исключены
из Git. Датасет, классы и единица события ещё не выбраны.
`configs/local.example.toml` показывает предполагаемые пути;
загрузчик конфигурации ещё не реализован.

Веса, кеши, MLflow, результаты и видео остаются локальными. В Git допускаются
исходники, небольшие конфигурации, документы, иллюстрации и реестр литературы.
`.gitignore` исключает окружения, локальные настройки, `.env`, приватные
ключи и типовые крупные файлы. Перед каждым добавлением проверяйте список:
произвольные секреты, записанные в обычный исходник, Git автоматически не распознаёт.

## Контроль версий

Локальный репозиторий создан с основной веткой `main`.
Удалённый репозиторий не настроен. Перед первым добавлением:

```powershell
git status --short --untracked-files=all
git add --dry-run .
git check-ignore .venv/pyvenv.cfg .venv-dev/pyvenv.cfg SoccerNet/ data/ .env
```

После проверки списка можно сделать первый коммит. Имя и email автора
нужно задавать своими; они не подставляются автоматически.
Первый коммит ещё не создан; выполнена проверка `git add --dry-run`.
В текущей песочнице Codex запись `.git/index.lock` блокируется даже при dry-run:
для этой проверки потребовался отдельно разрешённый запуск вне песочницы.
При отказе в доступе к TEMP см. [диагностику команд](docs/Діагностика_команд_Windows.md).
Если `git` не находится в вашем терминале, установите Git for Windows
и откройте новый терминал. В текущей сессии Git доступен из runtime Codex;
доступность в обычном пользовательском PowerShell отдельно не подтверждена.

## Следующие шаги

SAI-6 завершена: native Windows, Python 3.12.10, PyTorch 2.14.1+cu126,
torchvision 0.29.1+cu126 и фиксированный PyTorchVideo проверены на RTX 2060;
FFmpeg/ffprobe 9.0.2 — в `.tools`. Точные зависимости —
`requirements/windows-py312.lock.txt`, результаты — в инструкции по среде.
SAI-7 завершена: [аудит данных и разметки](docs/Аудит_датасетів_SAI-7.md).
SAI-8 завершена: SoccerNet, четыре класса и multi-label/point постановка
зафиксированы в [спецификации](docs/Постановка_задачі_SAI-8.md) и `configs/task.toml`.
SAI-9 завершена: [протокол](docs/Протокол_експериментів_SAI-9.md), начальные
параметры в `configs/protocol.toml`, проверенные split и пилот 64/32 в
`experiments/manifests/soccernet-v1/`. Команда: `veh prepare-protocol`.
SAI-11 завершена: [загрузчик и декодирование](docs/Завантаження_відео_SAI-11.md),
все 96 окон пилота проверены командой `veh check-clips`. Максимальная ошибка
выбора PTS — 20 мс, все 17 тестов прошли. Веса и обучение ещё не использовались.
SAI-12 завершена: [конфигурации и локальный MLflow](docs/Запуски_та_MLflow_SAI-12.md).
Команды: `veh check-run`, `veh run-smoke`, `veh mlflow-ui`. Два диагностических
запуска воспроизведены, checkpoint восстановлен, все 22 теста прошли.
SAI-13 завершена: [замороженный ResNet и кеш](docs/Ознаки_ResNet_SAI-13.md),
96 последовательностей [16,512], проверенные pretrained-веса и повторное использование.
Команда: `veh cache-features`. SAI-14 завершена: [пилот temporal pooling](docs/Пілот_pooling_SAI-14.md),
обучение 64/32, сохранённый checkpoint, воспроизводимость и 29 успешных тестов.
Команда: `veh train-pooling`. SAI-15 завершена: [CLI-прототип видео → события → клипы](docs/Прототип_відео_SAI-15.md).
Пример: `veh analyse-video video.mp4 --duration-seconds 60 --output outputs/demo`.
SAI-16 завершена: [замороженные X3D-S/SlowFast-R50](docs/Відеоекстрактори_SAI-16.md),
GPU-приёмка и видеокеши проверены. Команда: `veh check-video-extractors`.
SAI-17 завершена: [ресурсные замеры и бюджет](docs/Ресурсний_пілот_SAI-17.md).
Пользователь утвердил `configs/budget.json`: 4096 train, 2/2 valid/test-матча,
seed42, hard cap48 ч/20 GiB. Основные запуски ещё не начаты;
далее SAI-18, обучающий пилот Transformer, затем SAI-19 с контролем лимитов.
SAI-10 (литература и исследовательский вопрос) можно вести независимо.
Полные запуски — только после ресурсного пилота и определения бюджета.

Согласованные модели: ResNet-18 + pooling, тот же ResNet-18 + малый временной
Transformer, X3D-S, SlowFast-R50. Сначала замороженные экстракторы и кеши;
затем выборочное дообучение. Ресурсный ориентир — RTX 2060, 6 GB VRAM.
Локальная офлайн-обработка одного видео; Docker и FastAPI появятся позже.

## Документация и задачи

- [Основной план](docs/План_диплому_та_статті.md)
- [Технический план](docs/Технічний_план_реалізації.md)
- [Текущее состояние](docs/STATUS.md)
- [Установка и диагностика среды](docs/Середовище_розробки.md)
- [Аудит SoccerNet и MultiSports](docs/Аудит_датасетів_SAI-7.md)
- [Согласованная постановка задачи](docs/Постановка_задачі_SAI-8.md)
- [Проект Linear](https://linear.app/saiberia/project/video-event-highlights-diplom-i-statya-85fe9ba4b610)

Основной план хранит согласованные решения, Linear — актуальные задачи и статусы.
Пакет приложения пока не зависит от исторических скриптов подготовки документов.
