# SAI-41 — підтвердження Goal на нових validation-матчах

Дата: 19 листопада 2026. Експериментальні GPU-команди виконує користувач.

**Поточний стан:** B user-run розпочався й перервався на тимчасовій файловій помилці; CPU I/O-repair перевірено, кеш збережено. Продовження тепер через `scripts/resume_sai_goal_confirmation.py --resume --session-minutes 30`, докладно наприкінці. Original plan/IDs/models/budget12год/4GiB збережені. Агент GPU не запускав; розділи підготовки нижче є історією протоколу.

## Завершення SAI-40: кандидати й виходи зафіксовано

Після негативного bounded multi-event циклу основний фокус — Goal. Водночас чотирикласова training-голова може мати корисний вихід Goal: її не відкидаємо лише через слабкість інших класів. Фіксуємо **два повні набори чотирьох конфігурацій**, без змішування найкращих моделей між наборами:

| Конфігурація | Основний набір `binary` | Додатковий набір `joint_goal` | Спільні ознаки |
|---|---|---|---|
| ResNet-18 pooling | SAI-39, H04 binary-control | SAI-40A, Goal row0 | crop224, sparse32с,32×512 |
| ResNet-18 Transformer | SAI-39, H06 hard4096 | SAI-40A, Goal row0 | той самий ResNet crop bank |
| X3D-S | SAI-39, H04 contextual | SAI-40A, Goal row0 | crop182, sparse32с,6×2048 |
| SlowFast-R50 | SAI-39B, full-frame+contextual | SAI-40A, Goal row0 | full-frame fit256, sparse32с,6×2304 |

Усі checkpoints уже навчені, seed42 фіксований;43/44 лишаються дослідними повторами, best seed не обираємо. Вісім маленьких голів не потребують8backbone passes: три embedding banks спільні між heads; ResNet bank також спільний для pooling/Transformer. Обидва набори показуємо окремо, primary comparison — binary. Joint training використовувало інші класові мітки та інший epoch criterion, тому це порівняння рецептів, а не чистий причинний ефект архітектури чи числа класів. Адаптацію E і невдалі інші weights не додаємо.

Скрипт CPU-фіксації `scripts/prepare_sai_goal_confirmation.py`; основний freeze — `runs/sai-goal-confirmation-freeze/plan.json`, proof `verification.json`, logs. Збережено original weight paths/SHA, score sources, модулі моделей, config/weights/preprocessing, аудіо й offset provenance. Виконано strict-load8head checkpoints, bounded synthetic CPU-forward2samples кожної голови та strict-load audio/offset; CUDA не ініціалізована. П'ять нових CPU-тестів перевіряють fit/tie/missingaudio, exact/off-grid scheduling, deduplicated bank layouts, resource-case pause/resume та rejection чужої identity. Підсумок спільного набору тестів фіксується в STATUS/registry.

Вихід системи: лише **Goal**, timestamp у мілісекундах від початку half, confidence від sigmoid або frozen video/audio fusion, фрагмент10с до й10с після з обрізанням до меж відео. Confidence не оголошуємо каліброваною ймовірністю правильності. Технічно joint checkpoint зберігає4outputs, але downstream використовує лише column0. Старі багатокласові manifests/weights не переписуємо.

## Параметри до відкриття confirmation

Для кожного з8кандидатів зафіксовано окремо video-only і video+audio:

- Smoothing/NMS та використання offset успадковані з frozen SAI-39 recipes. Offset regressor H03 лише для сумісних crop ResNet pooling inputs; для Transformer/X3D/full-frame SlowFast — center.
- Один спільний **старий Goal audio CNN** з H02, а не слабший новий4-output audio. Audio weight grid0/0,25/0,5/0,75; unavailable audio підміняється video score перед smoothing/NMS.
- Audio weight і thresholds **один раз підібрані на всіх6старих development-матчах**, за правилом maxTP → minFP → min audio weight, primary `max_1_fp_per_match`. Video-only має weight0. Усі scalar values містяться в freeze, повторного fitting на новій панелі не буде.
- Ці development-fit counts є **in-sample**, не попередніми LOMO metrics і не незалежною якістю.1FP/match — обмеження fitting-панелі, а не гарантія на нових матчах. Окремі frozen thresholds `max_f1`, `max_2_fp_per_match`, `max_4_fp_per_match` лишаються допоміжними; primary після оцінювання не підміняємо.

Нова панель уже була вибрана незалежно від predictions13листопада: `experiments/manifests/quality-cycle/confirmation-valid.json`,6матчів/12halves/~9,12год відео/26Goal. Її match IDs не перетинаються зі старими6development, initial manifest також виключає2calibration. На цьому кроці перевірено лише існування/mtime/bytes metadata. Нових predictions немає, її Goal annotations для fitting не використовувалися. Test залишається закритим.

Після freeze SAI-40 завершено. SAI-41 триває; його full evaluation ще не запущено. Після перегляду confirmation панель не можна повторно називати незалежним підтвердженням для нових підборів. Обидва заздалегідь задані набори й усі4конфігурації мають бути збережені у звіті; вибір deployment-кандидата за confirmation не є незалежною оцінкою цього вибору — остаточний test залишається окремим.

## SAI-41A — короткий ресурсний замір перед повним бюджетом

Код `scripts/run_sai_goal_confirmation_probe.py`, config `configs/goal-confirmation-probe-budget.json`. Докази підготовки — `runs/sai-goal-confirmation-probe/`. Full-run runner і його бюджет ще не готові: спочатку потрібні реальні bank timings.

**User-run inference only, без навчання.** Фіксовані60старих development windows із start60–119с, stride1с/8с window/32с contextual sampling. Це не нова confirmation-панель. Послідовні три cases:

1. ResNet crop bank:182unique frame timestamps; спільні features для обох pooling/Transformer lanes.
2. X3D crop bank:264unique native intervals.
3. SlowFast full-frame bank:264unique native intervals.

Декодування й перетворення відповідають frozen recipes; FP32, spatial reuse/native batches за чинним config. ResNet обробляє pooled frames пачками, X3D batch2, SlowFast batch1. Це технічні режими inference при тих самих temporal inputs. Один CPU-thread, bank chunks64, короткий2token warmup перед timed extraction. У timing банку входять decode/preprocessing/backbone/CPU transfer; heads вимірюються окремо зі strict-load. Predictions відкидаються, embedding banks probe не зберігаються як dataset caches. Перевіряються shape/finite/masks/Goal outputs; training/backward немає.

Для майбутньої full панелі пораховано ключі **з кінцевим off-grid window**, як у чинному schedule: ResNet65914, X3D131062, SlowFast131062. Nominal FP32 embedding banks2 416 752 640bytes (~2,25GiB), без audio/score/filesystem overhead. Це оцінка майбутнього обсягу, а не команда на його створення.

Probe hard cap **5хв загалом/64MiB нових reports**, орієнтир1–5хв попередній. Після кожного family зберігається завершений JSON-case. Якщо Ctrl+C/сесійна пауза всередині family — поточний case повторюється при resume, завершені пропускаються. Спільні5хв не обнуляються; при вичерпанні cap спочатку перевіряємо часткові результати, автоматичного подовження немає.

```powershell
Set-Location -LiteralPath 'D:\ML\Pycharm\video-event-highlights'
.\.venv-dev\Scripts\python.exe .\scripts\run_sai_goal_confirmation_probe.py --session-minutes 5
```

За потреби продовження тією ж командою з `--resume`. Успіх:

```text
SAI-41A resource probe complete: ...\runs\sai-goal-confirmation-probe\summary.json
```

Екстраполяція масштабує час на число unique keys, а не просто кількість heads або windows. **Audio decode/log-mel/inference, offset inference, filesystem writes, retries PTS і тривала термостабільність тут не вимірюються.** Один старий match не гарантує однакового throughput усіх відео. Full-run час/диск/caps/session checkpoints й повний launcher готуємо після аудиту probe, врахувавши ці додаткові витрати; старі3–5год — лише початкова оцінка, не зафіксований новий cap.

## A завершено й перевірено — 19 листопада

User-run active ledger **52,594с**. Усі3cases завершені,8head contracts `[60,1]`, no training/new-panel predictions. CPU verifier `scripts/verify_sai_goal_confirmation_probe.py` звірив protocol/frozen sources/case identities/memory/budget і точно перерахував прогноз. Доказ — A `verification.json`.

| Family | Час probe bank | Прогноз bank на6нових матчах |
|---|---:|---:|
| ResNet crop |2,625с|15хв51с|
| X3D crop |9,094с|1год15хв15с|
| SlowFast full-frame |37,297с|5год08хв36с|
| Разом |49,016с|6год39хв41с|

Прогноз23 981,354с стосується лише embedding banks. Head timer X3D повернув0с через роздільність вимірювання: це не нульова вартість або нескінченна швидкість. Probe не доводить повну product latency чи температурну стабільність. Загальний full-run орієнтир **7–10год**, із запасом для audio/heads/offset/I/O/retries і зміни швидкості. Hard cap12год — зупинка зі збереженням даних, не гарантія завершення до cap.

## B — full frozen Goal confirmation готовий до ручного запуску

Код `scripts/run_sai_goal_confirmation.py`, config `configs/goal-confirmation-budget.json`, тести `tests/test_goal_confirmation_full.py`. Protocol/CPU-proof/tests — `runs/sai-goal-confirmation/`. A source і всі completed40/41A артефакти не змінені.

- **Дані:**6зафіксованих confirmation validation-матчів/12halves/32 763windows/26Goal, існуючі224p videos. Grid8с/stride1с, включно з останнім off-grid window, sparse32с contextual recipe й spatial preprocessing незмінні. Test не використовується.
- **Моделі:**усі8frozen heads з двох зафіксованих lanes, старий Goal audio CNN і сумісний pooling offset regressor. Жодного training/backward/нового source selection. Пороги, audio weights, smoothing/NMS з freeze переносяться буквально.
- **Послідовність:**audio всіх12halves →ResNet banks+4heads/offset →X3D banks+2heads →SlowFast banks+2heads →fixed evaluation. Усередині family оброблення йде за half1…12, features не копіюються для кожної голови. Один CPU-thread, FP32, measured bank chunks64.
- **Довговічні checkpoint-и:**bank64keys, audio128windows; кожен `.pt` публікується атомарно з sidecar SHA. Resume перевіряє SHA/identity/shape, готові chunks не перераховує. Якщо перервано створення chunk до публікації SHA, він обчислюється повторно; невідповідність існуючого SHA зупиняє прогін. Head probabilities й offsets зберігаються по half. Перервані unfinished head/offset half outputs повторюються, backbone bank залишається.
- **Decode policy:**відомий timestamp-gap ізолюється на окремих native/frame keys. Недоступні flank tokens маскуються all-or-nothing як раніше; недоступний central token зупиняє прогін. Вікна/події не викидаються й silently не замінюються.
- **Звіт:**Goal annotations читаються для final report тільки після наявності scores всіх8кандидатів, перевіряються12halves і всі26унікальнихreferences. Primary±2,5с, frozen max1FP/match threshold; усі4frozen threshold policies, per-match TP/FP/FN/F1/precision/recall/FP-match і той самий local tight AP/grid. Ніякого fitting на confirmation. Обидва lanes показуються окремо, auxiliary policy не підміняє primary.
- **Бюджет:**runtime12год сумарно після preflight, усі caches/reports в4GiB. Nominalbanks2,25GiB, audio spectra не пишуться як великий повторюваний window cache: зберігаються тільки probabilities/coverage. Перед запуском перевіряється вільний диск; на підготовціD: було~605,6GiB. Прогноз7–10год — одноразовий прохід усіх3banks для двох lanes, не8окремих відеопрогонів.

CPU preparation перевірила A proof/усі pinned extraction sources, frozen candidates, metadata videos/версії пакетів, label-manifest SHA без new-panel fitting, exact schedules/bank counts і новий protocol SHA. Дев'ять нових/усі58вибранихCPU-тестів успішні: bank/audio/head resume, Goal column0, checksum/identity rejection, incomplete publication, fixed-threshold evaluation з fitting-trap, central-token stop/flank masking, known-gap isolation, truth-read ordering і artifact cap. CUDA не ініціалізована; реальних B predictions, caches або ledger ще немає. Перевірки synthetic CPU не є новим навчанням чи confirmation-оцінкою.

Перший запуск:

```powershell
Set-Location -LiteralPath 'D:\ML\Pycharm\video-event-highlights'
.\.venv-dev\Scripts\python.exe .\scripts\run_sai_goal_confirmation.py --session-minutes 30
```

Продовження після паузи:

```powershell
.\.venv-dev\Scripts\python.exe .\scripts\resume_sai_goal_confirmation.py --resume --session-minutes 30
```

Кожен resume дає нову сесію до30хв у межах загальних12год. Можна завершити сесію й продовжити іншого дня. Ctrl+C **один раз** запитує паузу: слід дочекатися збереженої межі та повернення PowerShell prompt перед закриттям процесу/вимкненням ноутбука. Пауза між запусками не витрачає ledger; аварійно перерваний процес може залишити зарезервований60с інтервал зарахованим. Загальний cap автоматично не подовжується.

Progress містить audio window counts, bank family/half/key counts і повідомлення про saved head scores. Після успіху:

```text
SAI-41B Goal confirmation complete: ...\runs\sai-goal-confirmation\summary.json
```

Далі потрібний окремий CPU-аудит probabilities/offsets/masks/метрик і незмінності thresholds. Нові тести/перенавчання за confirmation автоматично не додаємо; наступний SAI-22 (швидкість фінальних кандидатів) — після результатів. Тепловий режим за коротким A probe не оголошуємо перевіреним на12год; підтримка пауз дозволяє виконати обсяг кількома сесіями.

## I/O-repair після Windows PermissionError — 19 листопада

User-run зупинився під час read-back SHA нового `cache/banks/x3d_s/half-04/006848.pt`, після успішного atomic write, але до публікації sidecar. Під час перевірки файл уже читався; конкретний процес, що блокував його раніше, не встановлений. Права доступу, захист Windows і dataset не змінювалися.

Прогрес на момент repair: усі266audio chunks,1034ResNet bank chunks/48head-half outputs/12offset outputs,4готовіX3D halves/8head-half outputs, частина п'ятогоX3Dhalf; SlowFast ще не починався. Ledger3758,047с (~1год02хв38с), цей час лишається зарахованим у total12год.

Додано `scripts/resume_sai_goal_confirmation.py`: окремий I/O-wrapper, **original frozen launcher і його tests/config/plan не редагувалися**. Wrapper до9разів повторює лише `PermissionError` з обмеженою затримкою0,1…1с; persistent denial, corruption, missing required files, wrong identity/SHA не приховуються. Новий save рахує SHA з тих самих serialized bytes, що були fsync/atomic-written, без негайного read-back під можливим Windows scanner lock. На resume фактичні disk bytes знову перевіряються за SHA. Atomic replace, JSON і weights-only tensor reads мають bounded retry; параметри inference/thresholds/labels/cache IDs не змінюються.

CPU `--check` точно відтворив **старий** plan SHA/metadata і підтвердив незмінність original launcher. Provenance винятку окремо у `io-repair.json`/`io-repair-verification.json`, з SHA wrapper/tests/original protocol. НезавершенийPT перевірено на identity, exact64native keys, shape`[64,2048]`/float32/finite/usable masks і валідовано наCPU; bytes не змінено, sidecar відновлено. Запис `io-orphan-recovery.json` пояснює його пізнішу публікацію. Нічого не перераховували на GPU.

П'ять нових/63CPU-тести успішні: transient read/replace locks, bounded persistent denial, actual tensor-open retry, no read-back під час нового save, збережений checksum/identity rejection і restoration patched functions. Лог `io-repair-tests.log`; початковий `tests.log` з58тестами збережено. Для поточного запуску використовувати **нову команду**:

```powershell
Set-Location -LiteralPath 'D:\ML\Pycharm\video-event-highlights'
.\.venv-dev\Scripts\python.exe .\scripts\resume_sai_goal_confirmation.py --resume --session-minutes 30
```

Продовжує той самий кеш із п'ятогоX3Dhalf, пропускаючи завершене. Загальний бюджет не обнуляє; no training/refit, test закритий. Якщо доступ заборонено постійно, після bounded retry буде нова помилка для окремої діагностики, а не небезпечне обходження перевірок.
