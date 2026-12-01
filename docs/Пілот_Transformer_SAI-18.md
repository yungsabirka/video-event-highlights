# SAI-18: навчальний пілот часового Transformer

4 листопада 2026 року. Технічний пілот, не фінальна оцінка якості диплома.

## Реалізація та відтворення

`models/temporal_transformer.py`: проєкція512→128, навчувані позиційні
вектори16×128,2 pre-norm encoder layers /4 attention heads, feed-forward256,
dropout0.1, masked mean та Linear128→4. Разом333188 навчуваних параметрів.
ResNet заморожений, тут не завантажується й не донавчається.

Конфігурація `configs/runs/transformer-pilot.toml`; запуск:

```powershell
.venv-dev/Scripts/python.exe -m video_event_highlights train-transformer
```

Спільний тренер `training/pooling.py` підтримує обидві голови, без дублювання
логіки checkpoint/оцінювання. CLI залишає `train-pooling` та додає
`train-transformer`. Seed42, CUDA FP32, CPU threads2, Adam0.001, batch16,
BCEWithLogitsLoss, максимум100 епох, patience15. Вибір checkpoint за valid-BCE,
поріг метрик0.5 для обох моделей, без підбору нових порогів.

Той самий ResNet-кеш64 train /32 valid, ключ
`07f2b6865eac26b407fd45e85dda6336d45724c09e7fedd157a98f7ef9ae8311`.
SHA-256 index.json:
`2c7e00c197aef82c94472deadc38784f7d13c433c2795aa3f17bc384435898fa`.
Перевірено code/transform/manifest hashes кеша, SHA index попереднього pooling-run,
точний перелік/порядок вікон, seed і спільний поріг. Transformer отримує
послідовність16×512 і padding mask до усереднення. Наявні кеші не перезаписували.
Test не читали, відео повторно не декодували.

## Фактичні результати

| Показник на32 validation-вікнах | Pooling SAI-14 | Transformer SAI-18 |
| --- | --- | --- |
| Найкраща BCE | 0.302511 | 0.295694 |
| Віконна mean AP | 0.585578 | 0.609991 |
| Macro-F1, поріг0.5 | 0.350000 | 0.259804 |
| Найкраща епоха | 98 | 11 |
| Виконані епохи | 100 | 26 |

Transformer: початкова train-BCE0.727955, остання0.001179.
Окрема діагностика запам’ятовування8 train-вікон: за16 кроків BCE
0.663044→0.013342; її ваги не використовуються в основному пілоті.
Після11-ї епохи validation-BCE погіршується при зменшенні train-BCE:
це ознака перенавчання на малій вибірці; відновлено checkpoint11-ї епохи,
а не останні ваги. Графік `checks/transformer-pilot.windows.png`
перевірено візуально.

Тривалість5.65с після завантаження кеша, з навчанням/overfit/checkpoints/local
tracking у межах таймера; це не повний час процесу чи аналізу відео.
Peak CUDA allocation87285248байт (~83.2MiB) лише для послідовностей і голів.
CPU максимум69.5°C у спільному2с спостереженні навколо двох запусків,
pooling regression і перевірок. GPU41°C — окреме показання після першого
запуску, не виміряний максимум. Монітор завершено; живлення/охолодження/температурні
пороги не змінювали. Повний відеошлях Transformer тут не вимірювався.

## Перевірки та артефакти

42 тести успішні. Маска виключає padded кадри; градієнти доходять до проєкції
та позицій; перестановка кадрів змінює прогноз; all-padding/завелика довжина
відхиляються. Відновлена модель дає ідентичні прогнози вибраного checkpoint.
Незалежний повтор seed42 дав точно ті самі history/predictions/метрики.
Контрольне перенавчання pooling новим спільним тренером точно відтворило
історію, прогнози та метрики попереднього SAI-14.

Звіти: `docs/checks/transformer-pilot.windows.json`,
`transformer-repeat.windows.json`, `transformer-verification.windows.json`,
`pooling-regression-sai18.windows.json`. Конфігурації, snapshots коду,
версії бібліотек, split, RNG/model/optimizer checkpoint, history й predictions
збережені в `runs/transformer/` і локальному MLflow.

MLflow run IDs: `518600726ffe43cf87e10bb7e74e29f8` та
`10912a3d3c8240d1a70556e965eec024`.

## Межі висновків і наступна робота

Mean AP трохи вища, F1 при0.5 нижча: не стверджуємо, що Transformer кращий.
Це мала збалансована вибірка, один seed та віконні метрики, не spotting mAP,
не test і не оцінка всіх матчів. Достатньо для перевірки працездатності SAI-18.
Широкого пошуку гіперпараметрів не проводили.

Далі — повний вимір відеошляху ResNet+Transformer/X3D-S/SlowFast-R50 та
перевірка вимоги RTF≤1. До SAI-19 потрібні launcher із контролем сумарного
часу/кеша та інтеграція прискореного ResNet-шляху для розширеної вибірки.
Основне порівняння4096 train/2 valid/2 test,48год/20GiB ще не починалося.
