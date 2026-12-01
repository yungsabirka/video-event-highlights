# SAI-39 — поєднання покращень і додаткові seed

18 листопада 2026 року. Статус: **A, B і C завершено й перевірено; SAI-39 завершено**. Підсумок C — наприкінці документа. Команди й підготовчі записи нижче збережено як історію; повторно запускати завершені фази не потрібно. Наступний погоджений крок — SAI-40, чотири класи. T-DEED лишається окремим зовнішнім орієнтиром.

## Послідовність

1. **A: CPU-перевірка 21 сумісного поєднання** за готовими seed42 probabilities, H03 offsets і H09 postprocessing. Результат — попередні кандидати.
2. **B: два seed42 combined-loss head-досліди** за готовими ознаками: X3D hard4096 + contextual negative weighting; SlowFast full-frame + contextual weighting. Для mined rows ваги втрат перераховуються за фактичними замінами, не старими індексами. Порівняння зі збереженими BCE-контролями та однакова ініціалізація; нову GPU-команду готуємо після A.
3. **C: freeze recipes і вісім head-повторів43/44** для чотирьох конфігурацій. Рецепти й mode-specific постобробку фіксуємо до цих повторів, усі seed-результати зберігаємо без best-seed selection. Показуємо розкид за seed і матчами, повтори43/44 також окремо від development-вибраного seed42.

Backbones, аудіо-CNN та перевірені offset-регресори фіксовані: вимірюємо умовний розкид classification heads, не всього pipeline. Нової feature extraction чи великого backbone-training цей крок не передбачає. Попередній орієнтир усього SAI-39 лишається 2–4 год за готових ознак, уточнюється після A/B.

## Зафіксовані CPU-випадки A

Ті самі 6 development-матчів, 16 Goal, 33 107 aligned вікон. Жодного відеодекодування/model forward/навчання.

| Source, контекст 32 с | Комбінації | Кількість |
| --- | --- | --- |
| H04 pooling binary-control/crop | control/smooth5 × center/H03 offset | 4 |
| H06 Transformer hard4096/crop | control/no_smoothing, без offset | 2 |
| H04 X3D contextual/crop | control/smooth5/hard6s, без offset | 3 |
| H04 SlowFast contextual/crop | control/smooth5/no_smoothing × center/H03 offset | 6 |
| H06 SlowFast expanded8192/crop | control/hard6s × center/H03 offset | 4 |
| H07 SlowFast full-frame BCE | control/smooth5, без crop-offset | 2 |

Разом **21 випадок**, video-only та video+audio кожного. Control — smooth3/hard4s/center; smooth5 змінює згладжування, hard6s — NMS radius, offset — timestamps перед NMS. Відхилені VLAD/learned fusion/Soft-NMS не додаються автоматично. H08 adapted ResNet не показав переконливої переваги над H04 pooling за primary fusion/AP, тому нового великого вилучення його ознак тут не плануємо.

H03 crop-offset застосовується лише до pooling-H04 і двох crop-SlowFast sources. Перевіряємо спільний H01 feature identity, offset/weights/source SHA та порядок rows. На full-frame SlowFast цей регресор не переноситься; Transformer/X3D не отримують offset, який H03 не підтвердив для них. Зсунуті timestamps можуть змінювати порядок і збігатися, NMS це враховує.

## Оцінювання та provisional selection

Для кожного fixed case LOMO підбирає аудіовагу `{0,0.25,0.5,0.75}` та пороги **лише на інших п'яти матчах**. Це відрізняється від H09 з фіксованими аудіовагами. Шість center/control cases мають точно відтворити попередні source reports, інакше зупинка. Primary `max_1_fp_per_match`, допуск ±2,5 с, додатково AP/per-match/інші попередні policy.

Anchors: H04 pooling binary, H06 Transformer hard, H04 X3D contextual, H04 SlowFast contextual. Для одного classifier/training source дозволяємо різну постобробку video та fusion. Усередині mode ранжуємо primary F1, потім AP; точні ties віддаємо center/control. Source допустимий лише якщо F1 **обох** modes не нижчі відповідних anchor. Між sources ранжуємо fusion F1/AP, потім video F1/AP, у точному tie лишаємо anchor. AP-компроміси зберігаємо явно; автоматичної production-заміни немає.

Вибір recipe за всіма шістьма development-матчами є tuning; LOMO після такого recipe selection не є незалежною оцінкою самого вибору. Test/confirmation закриті. `selection.json` має `provisional=true`, `final_repeat_recipe_frozen=false`: після A ще потрібен B, а не негайні43/44.

## Ручний запуск A

```powershell
Set-Location -LiteralPath 'D:\ML\Pycharm\video-event-highlights'
.\.venv-dev\Scripts\python.exe .\scripts\run_sai_goal_combinations.py --session-minutes 10
```

Орієнтир **2–10 хв CPU**, один потік, GPU не використовується. Спільний cap A — **30 хв/32 MiB**, imports/provenance preflight поза таймером. Прогрес і checkpoint після кожного випадку. Ctrl+C — пауза на збереженій межі. Продовження з тієї самої папки:

```powershell
.\.venv-dev\Scripts\python.exe .\scripts\run_sai_goal_combinations.py --resume --session-minutes 10
```

Кожна сесія до10 хв у межах спільних30, готові випадки не повторюються. Успіх:

```text
SAI-39A screening complete: ...\runs\sai-goal-combinations\summary.json
```

Після нього перевіряємо `summary.json`/`selection.json`, потім готуємо GPU-команду двох combined-loss голівок. Ця команда **не запускає повтори43/44**.

## Підготовчі докази

Код `scripts/run_sai_goal_combinations.py`, grid/budget `configs/goal-combinations-budget.json`, тести `tests/test_goal_combinations.py`; протокол і докази — `runs/sai-goal-combinations/plan.json`, `preparation-verification.json`. П'ять CPU-тестів пройшли: fixed-grid/offset compatibility, shifted NMS проти незалежної legacy-реалізації, audio availability, heldout threshold/weight isolation, provisional mode-specific selection із відхиленням lower video F1. На першому реальному таймі кандидати всіх шести sources точно збігаються з H09. Джерела/weights/offset/code SHA перевірені, CUDA не ініціалізувалась. Повного sweep/case-кешу/ledger/selection ще немає.

SAI-39 In Progress; тривалі команди й усі GPU-експерименти запускає користувач. Старі H01–H10 артефакти й скрипти збережені.

## Перевірений результат A

Усі 21 випадок повторно обчислено на CPU зі source scores, шість контролів і provisional selection точно відтворені. Перевірені SHA/provenance, thresholds/audio weights/folds/AP і budgets. 29,422 с активного часу, 0,163 MiB case-кешу, без model inference/навчання/GPU. Verifier — `scripts/verify_sai_goal_combinations.py`, докази — `runs/sai-goal-combinations/analysis.json`, `verification.json`.

| Попередній спільний training source | Video F1 | Video+audio F1 | Video AP | Video+audio AP |
| --- | --- | --- | --- | --- |
| Pooling H04 binary + smooth5/H03 offset | 0,6667 | 0,9032 | 0,5378 | 0,7101 |
| Transformer H06 hard4096, control video/no_smoothing fusion | 0,3200 | 0,8667 | 0,2383 | 0,7049 |
| X3D H04 contextual, smooth5 video/hard6s fusion | 0,6897 | 0,8000 | 0,5568 | 0,7154 |
| SlowFast H07 full-frame BCE + smooth5 | 0,6667 | 0,8485 | 0,4988 | 0,7145 |

Нового найбільшого fusion F1 немає: pooling лишився 14 TP/1 FP/2 FN і F1 0,9032, але AP виріс із H04 0,6575 до 0,7101. У Transformer video-only все ще слабкий (4/5/12), сильніший fusion не приховує цього. X3D з smooth5 має кращий video F1, але гірший fusion F1, тому режими мають різну постобробку.

Для SlowFast crop-context + smooth5 + offset отримано video F1 **0,8000**, AP **0,7504**, проте fusion F1 0,7742. За наперед визначеним fusion-first правилом спільного training source обрано full-frame BCE + smooth5 (fusion 0,8485). Crop-варіант збережено як альтернатива, не відкинуто як універсально гірший. Порівняння залишається development-tuning одного seed, не остаточним рішенням чи оцінкою узагальнення.

## B: нові combined-loss головки — готово до ручного запуску

```powershell
Set-Location -LiteralPath 'D:\ML\Pycharm\video-event-highlights'
.\.venv-dev\Scripts\python.exe .\scripts\run_sai_goal_combined_loss.py --session-minutes 30
```

Орієнтир **10–30 хв**, спільний cap **60 хв/128 MiB нових артефактів**, включно з last/best/checkpoint-файлами. CPU-потік один; використовуємо RTX 2060 для **двох малих classification heads**, а не для повторного витягування ознак чи навчання backbone. У кожному досліді ті самі 4096 train-вікон із 411 Goal-позитивами й 10 937 calibration-вікон. Seed42, Adam0,001, batch16, до100 epochs/early stopping15, вибір за незваженою calibration BCE з допустимою epoch0.

- **X3D hard4096 + contextual loss.** Точні H06 mining pairs і готові crop32s-ознаки, BCE-контроль — завершений H06 hard4096. Ваги negatives обчислюються за фактичними заміненими rows, positive weights1; поза8 с від Goal —1, від2,5 до8 с — лінійний перехід.
- **SlowFast full-frame + contextual loss.** Готові H07 full-frame32s-ознаки та незмінний base4096, BCE-контроль — завершений H07 full-frame. Та сама функція втрат, без несумісного crop-offset.

Нові головки ініціалізуються заново з тими самими станами, що парні BCE-контролі; не стартують із best-класифікатора контролю. Backbones, аудіомодель і regressors не оновлюються. Обидва набори ваг мають 252 downweighted negatives. Формула `sum(w*BCE)/sum(w)` у minibatch та правила selection успадковані від перевіреного H04; це адаптація за мотивами CALF, не відтворення повної CALF-системи.

Після навчання — відеопрогнози на тих самих 6 development-матчах. Для X3D фіксовано три postprocessing cases control/smooth5/hard6s, для SlowFast — control/smooth5. LOMO audio weight/thresholds знову вибираються тільки на інших5 матчах. Після перевірки B поєднуємо їхні результати зі збереженими A-кандидатами, фіксуємо рецепти й лише тоді готуємо repeats43/44. `summary.json` B має `recipes_frozen=false`, `repeat_training_started=false`.

### Читання кешу й паузи

Source feature caches доступні лише для читання: спроба запису або виклику extractor-factory зупиняє скрипт із вимогою відновити cache. Немає прихованого fallback на відеодекодування/новий backbone inference. Прогрес `H06 ... extra32 cache` / `H07 full ... train` / `bank` стосується читання готових ознак. `H04 epoch` — спільний перевірений trainer; нові результати записуються тільки у `runs/sai-goal-combined-loss/`.

Модель/optimizer/RNG зберігаються після epoch; прогнози SlowFast також після кожного тайму. Ctrl+C запитує паузу на збереженій межі; незавершена epoch після аварійного переривання повторюється. Продовження з кореня проєкту:

```powershell
.\.venv-dev\Scripts\python.exe .\scripts\run_sai_goal_combined_loss.py --resume --session-minutes 30
```

Кожна сесія до30 хв, спільні60 хв не обнуляються. Успіх усієї фази:

```text
SAI-39B complete: ...\runs\sai-goal-combined-loss\summary.json
```

### Що перевірено перед GPU

Код `scripts/run_sai_goal_combined_loss.py`, бюджет `configs/goal-combined-loss-budget.json`, тести `tests/test_goal_combined_loss.py`. Протокол/CPU-докази/логи — `runs/sai-goal-combined-loss/`. Чотири нові тести (всього9 SAI39-тестів) успішні: перерахунок weights після заміни rows, duplicate mining rejection, read-only factories/відновлення, artifact-cap з last/best поза feature-cache.

Реально прочитано готові train/calibration набори обох моделей у забороненому для extraction режимі. X3D input shapes `[4096,6,2048]` / `[10937,6,2048]`, SlowFast `[4096,6,2304]` / `[10937,6,2304]`; labels і masks перевірені вихідними loaders. Початкові state SHA збігаються з controls. CPU initial calibration BCE **точно** дорівнює контрольній: X3D0,6408386827, SlowFast0,6201085448. На CPU виконувалися лише початкові forward для перевірки, optimizer steps/training/GPU не запускалися. CUDA не ініціалізована, нових best/last/scores/budget-ledger немає; старі дослідні скрипти й артефакти незмінні.

Test/confirmation-відео закриті. SAI-39 лишається In Progress.

## Перевірений підсумок B та фіксація рецептів

Два seed42 навчання завершені за **418,140 с (~6 хв 58 с)** активного бюджету. X3D пройшов27 epochs, за calibration BCE вибрано12; SlowFast пройшов19, вибрано4. Різні підсумкові epochs спричинені одним правилом early stopping15, не різними лімітами навчання. Source/control/checkpoint/scores SHA і модельні стани перевірені. Ваги `best.pt` точно збігаються з `last.pt['best']`, мінімум calibration BCE/вибір epoch відтворені. Selected calibration BCE повторно обчислено на реальних CPU-кешах: відхилення в обох випадках 1,86×10⁻⁹.

Усі5 precommitted postprocessing event-звітів B точно перераховані зі збережених scores. SlowFast half checkpoints точно складають фінальний aligned score tensor. Нового GPU inference/навчання агент не виконував. Verifier — `scripts/verify_sai_goal_combined_loss.py`; докази — `runs/sai-goal-combined-loss/analysis.json`, `verification.json`.

| Комбінація | Video F1 | Video+audio F1 | Fusion AP | Рішення |
| --- | --- | --- | --- | --- |
| X3D hard4096+contextual, найкращі B variants за mode | 0,6452 | 0,7778 | 0,7205 | Не замінює A contextual/base: F1 нижча за 0,6897/0,8000, попри AP-компроміс |
| SlowFast full-frame+contextual+smooth5 | 0,7059 | 0,8485 | 0,7253 | Замінює full-frame BCE перед repeats: videoF1/AP вище, fusionF1 незмінна/AP вище |

Для нового SlowFast smooth5: video12 TP/6 FP/4 FN, fusion14/3/2. Попередній full-frame BCE/smooth5 мав video11/6/5 і той самий fusion14/3/2, AP fusion0,7145 проти нового0,7253. Для X3D новий hard+contextual дає у найкращому fusion14/6/2 проти обраного раніше12/2/4: більше TP, але й більше FP, primary F1 нижча. Не підміняємо критерій після отримання результату.

Наперед визначене A-правило застосовано до об'єднаних **21 A +5 B cases**. Остаточна фіксація перед43/44 збережена **окремо** в `runs/sai-goal-combined-loss/recipes.json` (`provisional=false`, `final_repeat_recipe_frozen=true` для всіх4 моделей). Початкові A selection/B summary лишилися історичними записами, не переписані.

| Основна конфігурація | Train-рецепт | Video postprocessing | Fusion postprocessing | Seed42 video/fusion F1 |
| --- | --- | --- | --- | --- |
| ResNet pooling | base4096/crop32s/BCE | smooth5 + fixed H03 offset | smooth5 + fixed H03 offset | 0,6667 / 0,9032 |
| ResNet Transformer | H06 hard4096/crop32s/BCE | smooth3/center | без smoothing/center | 0,3200 / 0,8667 |
| X3D | base4096/crop32s/contextual | smooth5/hard4s | smooth3/hard6s | 0,6897 / 0,8000 |
| SlowFast | base4096/full-frame32s/contextual | smooth5/hard4s | smooth5/hard4s | 0,7059 / 0,8485 |

NMS за замовчуванням4с, лише X3D fusion6с. Crop-SlowFast video0,800 лишається записаною альтернативою, але не є основним frozen source за fusion-first правилом. У Transformer video-only усе ще слабкий — цю обставину не приховуємо сильнішим fusion.

## C: вісім head-повторів43/44 — готово до ручного запуску

```powershell
Set-Location -LiteralPath 'D:\ML\Pycharm\video-event-highlights'
.\.venv-dev\Scripts\python.exe .\scripts\run_sai_goal_repeats.py --session-minutes 30
```

По два fresh classification-head training для кожної з4 конфігурацій, порядок pooling43/44 → Transformer43/44 → X3D43/44 → SlowFast43/44. Рецепти, train/mining pairs, feature extractors, contextual radii та postprocessing **не підбираються за43/44**. Audio CNN та H03-регресор також фіксовані. Epoch обирається тільки за незваженою calibration BCE (epoch0 допустима); LOMO аудіоваги/пороги для кожного нового seed калібруються за тим самим правилом лише на інших5 development-матчах. Числові аудіоваги/пороги не копіюються із42, заморожене правило їхнього вибору.

Орієнтир **30–90 хв**, спільний cap C **150 хв/512 MiB** нових артефактів. Одна сесія до30 хв. Фактичний час залежить від early stopping; до100 epochs/patience15, Adam0,001/batch16/FP32 однакові. Один CPU-потік; GPU навчає лише невеликі heads. Ознаки повторно не витягуються, source-cache writes/extractor factories залишаються забороненими. Кожний head отримує той самий розмір4096 і411 positive train windows, з належними frozen hard replacements тільки для Transformer. X3D повертається до base4096 contextual, новий невдалий hard/contextual у repeats не входить.

Модель/optimizer/RNG зберігаються після epoch; готові head-seed stages не повторюються, оцінювання SlowFast зберігається також по таймах. Ctrl+C чекає збереженої межі. Продовження з кореня проєкту:

```powershell
.\.venv-dev\Scripts\python.exe .\scripts\run_sai_goal_repeats.py --resume --session-minutes 30
```

Поновлення дає нову сесію до30 хв у межах спільних150, не обнуляє total cap. Неповна epoch після аварії повторюється. Повідомлення успіху всіх8 stages:

```text
SAI-39C complete: ...\runs\sai-goal-repeats\summary.json
```

Зберігаємо кожен seed і його folds. Підсумок показує mean/sample std/min/max F1/AP за43/44, seed42 як **development-вибраний контроль окремо**, а mean/std усіх3 лише як описову статистику. Не вибираємо найкращий seed і не змінюємо recipes за повторами. Два нових seed не є незалежними матчами, статистична невизначеність умовна щодо frozen backbones/audio/offset/data selection. Final test та confirmation-матчі закриті.

Код — `scripts/run_sai_goal_repeats.py`, бюджет — `configs/goal-repeat-budget.json`, тести — `tests/test_goal_repeats.py`. Докази — `runs/sai-goal-repeats/plan.json`, `preparation-verification.json`, `tests.log`, `cpu-input-check.log`. Чотири нові/всі13 SAI39 CPU-тестів успішні: маршрути base/hard/full і weighting, незалежні/відтворювані43/44 init, незмінна mode-specific постобробка, коректний sample std без best-seed selection. Реально прочитано train/calibration усіх4 моделей у read-only режимі; labels/weights/masks перевірені, 8 initial state SHA відповідають плану, на реальних calibration samples виконано лише початковий CPU-forward із finite outputs. Optimizer/GPU-повтори не запускалися, CUDA не ініціалізована. Нових C best/last/scores/ledger ще немає.

На момент підготовки після C була потрібна окрема перевірка checkpoint/epoch/score/metric/statistics і рішення про стійкість рецептів. Цю перевірку завершено нижче.

## Перевірений підсумок C та завершення SAI-39

Усі8 head-повторів43/44 завершено за **3422,219 с (~57 хв 02 с)** активного бюджету C, сумарно197 epochs. Артефакти перед додаванням аналізу —15,57 MiB, нижче512 MiB cap. Повторного вилучення ознак не було. Загальний активний час A+B+C — близько64 хв30 с; це час цього етапу на готових ознаках, без попередніх дослідів та розробки.

Окремий CPU-verifier `scripts/verify_sai_goal_repeats.py` перевірив SHA/provenance, усі8 best/last states і вибір epochs, відтворив calibration BCE (найбільша абсолютна похибка3,73×10⁻⁹) та точно перерахував усі16 mode-звітів із scores. У SlowFast half-checkpoints точно складають підсумкові scores. Підтверджено різні ваги й прогнози43/44, незмінність recipes, статистику seed і кожного матчу. GPU агент не використовував. Докази — `runs/sai-goal-repeats/analysis.json`, `verification.json`; перевірка тривала46,781 с CPU.

Ті самі6 development-матчів/16 Goal, primary `max_1_fp_per_match`, допуск±2,5с. Таблиця показує **середнє ± вибіркове стандартне відхилення двох нових seed43/44**. Результат42, за яким обирали рецепти, наведений окремо. AP — наш local tight AP, не офіційний SoccerNet17-class mAP.

| Конфігурація | Video F1,43/44 | Video+audio F1,43/44 | Fusion AP,43/44 | Fusion F1 обраного42 |
| --- | --- | --- | --- | --- |
| ResNet pooling | 0,6468 ±0,0576 | 0,8360 ±0,0176 | 0,7136 ±0,0047 | 0,9032 |
| ResNet Transformer | 0,3215 ±0,0690 | 0,8527 ±0,0198 | 0,7003 ±0,0273 | 0,8667 |
| X3D-S | 0,6897 ±0,0000 | 0,8000 ±0,0000 | 0,7154 ±0,00005 | 0,8000 |
| SlowFast-R50 | 0,6765 ±0,0416 | 0,7824 ±0,0250 | 0,7131 ±0,0154 | 0,8485 |

Fusion F1 за43/44 відповідно: pooling0,8485/0,8235; Transformer0,8667/0,8387; X3D0,8000/0,8000; SlowFast0,8000/0,7647. У X3D однаковий дискретний F1 не означає однакові прогнози: максимальна різниця probability43/44 —0,0683, AP теж різниться.

| Конфігурація |43: epochs / best|44: epochs / best|
| --- | --- | --- |
| ResNet pooling |18 /3|17 /2|
| ResNet Transformer |21 /6|23 /8|
| X3D-S |42 /27|41 /26|
| SlowFast-R50 |18 /3|17 /2|

Піки pooling0,9032 і SlowFast0,8485 **не відтворилися** на обох нових seed. Transformer має найбільше fusion-середнє цієї малої панелі, але слабкий video-only; універсального переможця за цим не визначаємо. X3D зберігає F1, однак два seed і16 подій недостатні для висновку про стабільність на нових матчах. Розкид умовний щодо фіксованих backbones/audio/offset/data selection; development багаторазово використаний для tuning, це не незалежний test і не довірчий інтервал.

**Рішення:** завершити SAI-39, зберегти всі4 рецепти й усі seed як дослідні кандидати без вибору найкращого seed або нового підбору recipes за43/44. Далі SAI-40: перенести рецепти на Goal, Substitution, Corner, Shots on target; перевірити баланс/дублікати/support, порівняти всі4 конфігурації за класами й повторно перевірити Goal у спільному режимі. Орієнтир SAI-40 —2–6 год активного часу ПК за готових ознак, до ресурсного уточнення; команди запускає користувач. Confirmation та final test залишаються закритими.
