# SAI-40 — спільний режим чотирьох класів

19 листопада 2026 року. **A/B/C завершено й перевірено. Користувач обрав короткий цикл покращення наших multi-event моделей із fallback Goal-only; D ресурсний probe X3D підготовлено; SAI-40 In Progress.** Актуальна D-команда — наприкінці. A/B/C повторно не запускати. Докази — `runs/sai-multilabel/`, `runs/sai-multilabel-factorial/`, `runs/sai-tdeed-multilabel/`; D підготовка — `runs/sai-x3d-adaptation-probe/`.

## Домовленість і послідовність

Користувач погодив спробувати спільний режим і використати обґрунтовані покращення. Якщо після таких експериментів решта класів залишиться слабкою, фінальний застосунок можна обмежити Goal. Це умовна зміна обсягу; зараз класи не прибираємо. Рішення не приймаємо за одним початковим запуском або лише за macro F1: потрібні результати кожного класу, false positives, часові помилки й контроль Goal.

1. **A — перенесення поточних рецептів.** Чотири відеоконфігурації та одна окрема аудіо-CNN з чотирма sigmoid-виходами; готові кеші. Фіксований seed42, без нового пошуку рецептів чи вибору seed. Після ручного запуску — перевірка checkpoint/epoch/scores/звітів і порівняння з Goal-контролями.
2. **B — обмежені покращення за підтвердженими помилками.** Спочатку відокремити нестачу позитивних прикладів/дисбаланс, вплив спільного вибору epoch, часове зміщення/NMS і взаємодію класів. За результатом готувати окремі парні перевірки: ваги класів або sampling; class-specific smoothing/NMS; за потреби окремі виходи/класифікатори. Нові labels/прогнози не вгадувати; збільшення даних або feature extraction — лише після перевірки наявності кешів та часу/диска. Цей пункт ще не реалізовано й не запущено.
3. **Фіксація результату SAI-40.** Порівняти всі4 конфігурації на однакових validation-матчах за класами. Визначити схему виходів, перевірити стійкість прийнятих змін та зафіксувати development-кандидатів. Якщо зберігаємо лише Goal, явно відобразити рішення в плані, застосунку й дослідженні, зберігши негативні результати решти класів. Confirmation/final test залишаються окремими наступними етапами.

## Що саме класифікуємо

Порядок виходів: **Goal, Substitution, Corner, Shots on target**. Кожний вихід — незалежна sigmoid probability, background — чотири нулі. Одне вікно може містити кілька типів подій, зокрема Goal та Shots on target. Softmax між подіями не використовуємо. Мітка позитивна, якщо до точкової анотації класу від центру вікна не більше2500мс включно. Вхідні відеовікна8с, готові ознаки містять32с розрідженого контексту; аудіо — центральні8с.

Для pooling/X3D/SlowFast вихідні лінійні рядки не мають спільних навчуваних часових шарів, тож сама поява інших sigmoid-виходів не створює конкуренції за ймовірність Goal. Змінюються цільова функція та спільний вибір epoch. У Transformer й аудіо-CNN також спільні навчувані шари, тому вплив спільного навчання перевіряємо експериментально.

## Дані та аудит

Train — ті самі4096 унікальних вікон із офіційного train. Calibration —2 матчі/10 937 вікон, development —6 інших матчів/33 107 вікон. Перетинів match_id між трьома частинами немає. Test та незалежна confirmation-панель не використовуються.

| Частина/рецепт | Goal-positive windows | Substitution | Corner | Shots on target |
| --- | --- | --- | --- | --- |
| Base4096: pooling, X3D, SlowFast, вихідний audio sample |411|315|351|650|
| Transformer: успадкований H06 hard4096 |411|321|381|698|
| Calibration |20|45|85|110|
| Development |80|150|270|385|

У base4096 є342 вікна з кількома позитивними класами. H06 mining орієнтований на Goal і вже змінює підтримку інших класів; не називаємо це ідентичною train-вибіркою всіх моделей. Це перенесення модельних рецептів SAI-39, а не ізоляція лише архітектури. Аудіо доступне для3875 із4096 train-вікон; після availability-фільтра positives387/298/336/615. Calibration audio доступне для всіх10 937 вікон. Відсутнє аудіо не замінюється фальшивими негативами.

| Частина | Унікальні Goal timestamps | Substitution | Corner | Shots on target |
| --- | --- | --- | --- | --- |
| Calibration |4|9|17|23|
| Development |16|34|54|79|

У development є35 сирих Substitution-записів, один з яких повторює той самий клас/відео/час. Для задачі пошуку подій сцени однакові timestamps одного класу об'єднуються; близькі різні timestamps лишаються окремими. Джерельні manifests не змінюються. Не трактуємо кілька записів на одному timestamp як кілька видимих моментів і не об'єднуємо різні класи.

Три унікальні Substitution мають timestamp0 на початку другого тайму. Найближчий центр наявних8с вікон —4000мс, поза tight-допуском. Усі34 reference timestamps залишаються в primary; це обмежує center-grid recall до31/34≈0,9118 ще до NMS/класифікації. Решта класів у цих validation-панелях не має таких недосяжних центрам timestamps. Це геометричний діагностичний факт, не твердження про візуальну спостережуваність замін; довільного виключення складних подій немає. Деталі з відео/часом — `data-audit.json`.

## Фіксований запуск A

Відеорецепти успадковані від SAI-39: pooling base/crop/BCE; Transformer hard4096/crop/BCE; X3D base/crop/contextual; SlowFast base/full-frame/contextual. У contextual-рецептах negative-distance weights обчислюються **окремо для кожного класу**, не за відстанню до Goal для всіх виходів. Positive weights1; перехід2,5–8с. Backbones заморожені.

Fresh heads seed42, Adam0,001, batch16, до100 epochs, early stopping15, FP32. Найкраща спільна epoch обирається за середньою незваженою calibration BCE чотирьох виходів, epoch0 допустима. Не вибираємо epoch за development F1. Goal-рядок і спільні початкові шари точно успадковують **початковий**, не навчений, binary control; розширення виходів не змінює CPU RNG stream. Усі5 реальних CPU sample checks дали максимальну різницю Goal logits **0**.

Окрема fresh аудіо-CNN також має4 виходи й навчається за готовими log-mel кешами (40×200 uint8, availability≥95% з попереднього протоколу). Це той самий тип CNN, не передавання спектрограми у SlowFast. Нових спектрограм/відеоознак не створюємо. Source-cache writes та missing-cache extraction заборонені; за відсутності потрібного кешу скрипт зупиняється.

Оцінювання: video-only, audio-only і video+audio для кожного класу. Для Goal залишаємо frozen mode-specific smoothing/NMS та сумісний H03 offset pooling; Goal-регресор не застосовуємо до інших подій. Для решти класів початково smooth3/hard NMS4с/центр. Пороги й аудіоваги `{0,0.25,0.5,0.75}` вибираються **окремо за класами, лише на інших5 матчах** LOMO. Primary `max_1_fp_per_match` — обмеження на fitting-панелі для кожного класу, не гарантія≤1 FP на held-out матчі і не загальний бюджет усіх4 класів. Також зберігаємо max-F1/2/4 FP policies, TP/FP/FN, precision/recall, local tight AP і fold-діагностику.

Для Goal додатково рахуємо fusion **нового video-head зі старою замороженою Goal-аудіомоделлю**: це допомагає відокремити перенесення video-head від зміни audio CNN. Окремо показуємо обраний за development binary seed42 і середнє/розкид43/44; новий одиничний42 не підміняє seed-перевірку. Наша local tight AP не є офіційним SoccerNet17-class test mAP. Після повторного development-tuning це не незалежна оцінка на нових матчах.

## Команди та паузи

GPU-запуск виконує користувач. Порядок5 навчань: **audio → ResNet pooling → ResNet Transformer → X3D → SlowFast**. Попередня оцінка A — **1–3 год активного часу ПК**, залежить від epochs; жорсткий cap6год та512MiB нових артефактів. Це не прогноз вартості нового вилучення ознак. Загальний SAI-40 із подальшими дослідами оцінювався2–6год за ready features, перед B оцінку/бюджет уточнюємо; це не додатково погоджений безмежний бюджет. Один CPU-потік, head/audio-CNN training на RTX2060. Imports/provenance preflight перед guard не входять до ledger.

```powershell
Set-Location -LiteralPath 'D:\ML\Pycharm\video-event-highlights'
.\.venv-dev\Scripts\python.exe .\scripts\run_sai_multilabel.py --session-minutes 30
```

Одна сесія до30хв із паузою на збереженій межі. Model/optimizer/RNG/checkpoint — після epoch, SlowFast assessment також після кожного тайму. Ctrl+C запитує паузу; аварійно незавершена epoch повторюється. Продовження:

```powershell
.\.venv-dev\Scripts\python.exe .\scripts\run_sai_multilabel.py --resume --session-minutes 30
```

Нова сесія додає до30хв у межах спільних6год; total cap не обнуляється. Готові stages не повторюються. `H04 epoch ...` — повідомлення спільного перевіреного trainer; `context/cache/bank` у цьому скрипті означає читання готових ознак. Повідомлення завершення всієї A:

```text
SAI-40A complete: ...\runs\sai-multilabel\summary.json
```

## Що вже перевірено

Код `scripts/run_sai_multilabel.py`, бюджет `configs/multilabel-budget.json`, тести `tests/test_multilabel.py`; незалежний metadata-аудитор `scripts/audit_sai_multilabel.py`. Дев'ять нових і всі22 вибрані SAI39/40 CPU-тести успішні: одночасні мітки/межі, exact-duplicate policy, class-specific context weights, Goal init/RNG, незалежні лінійні виходи, held-out label isolation, availability та probability shape, точне відновлення невеликого synthetic CPU-навчання з dropout/optimizer/RNG. Це тест trainer, не навчання на датасеті.

На реальних кешах прочитано train/calibration всіх4 відеорецептів та аудіо, перевірено dimensions/masks/labels/positive support і initial forward4 samples. Незалежним прямим annotation-loop відтворено всі4 train-мітки всіх5 моделей. Зіставлено row keys/time/source mtime для трьох feature families у всіх3 частинах, підтверджено відповідність validation-order та відсутність split overlap. У protocol зафіксовано SHA616 log-mel cache files. CUDA не ініціалізована, optimizer steps на реальних даних0. Research best/last/scores/ledger ще немає. Результати A будуть відомі після ручного запуску й наступної перевірки; SAI-40 ще не завершено.

## Перевірений результат A

Користувач завершив усі5 навчань за **1609,594с (~26хв50с)** активного бюджету, сумарно154 epochs. Audio32/best17, pooling41/best26, Transformer23/best8, X3D29/best14, SlowFast29/best14. Early stopping і вибір за macro calibration BCE відповідають протоколу. Артефакти до додавання аналізу —12,84MiB; нової feature extraction не було. Це час навчання/оцінювання на готових кешах, не вимірювання повної обробки нового відео.

Новий `scripts/verify_sai_multilabel.py` перевірив provenance/identity/SHA, best/last/model/init states, epoch selection, stopping rules та SlowFast half-score composition. Calibration BCE відтворено наCPU для всіх5 моделей; найбільше абсолютне відхилення2,24×10⁻⁸. Усі **40 event-звітів** точно перераховані зі scores, включно з thresholds/audio weights/folds/AP/діагностикою, перевірено macro-статистику й старі Goal references. Додатково виконано лише CPU-forward вибраних heads на реальних train/calibration та діагностику часових помилок. Жодних optimizer steps або GPU агент не виконував. Перевірка154,297с; докази — `analysis.json`, `verification.json`.

### Чотири класи

Primary LOMO F1 video+**нове чотирикласове audio**, допуск±2,5с, пороги за іншими5 development-матчами:

| Конфігурація | Goal | Substitution | Corner | Shots on target | Macro F1 |
| --- | --- | --- | --- | --- | --- |
| ResNet pooling |0,8235|0,1860|0,4390|0,3048|0,4383|
| ResNet Transformer |0,8000|0,1569|0,2466|0,3853|0,3972|
| X3D-S |0,7097|0,3333|0,5238|0,3238|0,4727|
| SlowFast-R50 |0,8235|0,0500|0,6000|0,3269|0,4501|

X3D має найбільший macro F1 цього одиничного перенесення; це не підтвердження універсальної переваги архітектури. Найкращий strict Substitution —8TP/6FP/26FN у X3D; Shots —21/9/58 у Transformer; Corner —27/9/27 у SlowFast. Цього недостатньо для якісного кінцевого режиму всіх4 подій. Перехід до LOMO max-F1 policy підвищує, наприклад, X3D Corner до0,6903 і pooling Shots до0,4852, але змінює режим кількості помилок; ним не підміняємо primary.

Аудіо окремо: Goal F1 **0,4828** (7/6/9), Substitution0, Corner0, Shots0,2268 (11/7/68). Нуль TP у strict policy не означає математично нуль інформації: local tight AP Substitution0,0158/Corner0,0126 і обрані пороги теж збережені. Нова аудіомодель не є покращенням frozen Goal-аудіо: у попередньої Goal F1 **0,5926** (8/3/8), AP0,4925 проти нового0,4227. Не замінюємо старий Goal-аудіокомпонент автоматично. Fusion не завжди покращує ranking: у SlowFast Corner F1 зростає0,5517→0,6000, але local tight AP падає0,5458→0,4259; компроміс зберігаємо явно.

### Чи пошкодив спільний режим Goal

| Конфігурація | Binary42 video F1 | Joint42 video F1 | Binary42 + old audio | Joint42 + old audio |
| --- | --- | --- | --- | --- |
| ResNet pooling |0,6667|0,5806|0,9032|0,8750|
| ResNet Transformer |0,3200|0,7273|0,8667|0,9032|
| X3D-S |0,6897|0,6667|0,8000|0,8387|
| SlowFast-R50 |0,7059|0,6667|0,8485|0,9032|

Голови joint Transformer/SlowFast із **незмінним old Goal audio** дають14TP/1FP/2FN; це16 Goal на тих самих6 development-матчах. Отже, сам факт кількох sigmoid-виходів не доведений причиною загальної невдачі. У частині відеорецептів є невелике погіршення Goal, у Transformer помітне покращення цього seed; спільний training/epoch selection потребує парної перевірки. Обраний development seed42 та повтори43/44 з SAI-39 залишаються окремими контролями. Нові0,9032 не називаємо типовою якістю чи незалежним test-результатом.

### Що встановила діагностика

- **Голови навчаються на train.** Наприклад, window AP X3D за Goal/Substitution/Corner/Shots —0,9487/0,9153/0,9801/0,9046. На calibration —0,5987/0,1556/0,5572/0,1950. Долі positive train і calibration різні, тому AP-gap сам по собі не доводить overfitting. Збережено також positive/negative BCE, середні scores та prevalence; висновок лише про засвоєння train ranking і недостатнє практичне перенесення за event-метриками.
- **Проблема не зводиться до дрібного time offset.** На тих самих primary-selected video predictions, без зміни порогів, розширення matching до±10с змінює X3D Substitution F1 0,3043→0,4348, але Shots лишається0,1304. SlowFast Substitution0,0833→0,2083 і Shots0,1978→0,2198. Це лише діагностика, primary tolerance лишається±2,5с. Три Substitution на0мс не пояснюють26–33 пропущені події класу.
- **Selection/дані/representation поки не ізольовані.** Вибір однієї epoch за macro BCE, спільні навчувані шари Transformer/audio та малий sampled train можуть впливати. Для лінійних pooling/X3D/SlowFast немає навчуваного спільного temporal encoder між класами: конкуренція softmax відсутня, але loss normalization/epoch selection змінюються. Не оголошуємо заморожені ознаки «випадковими» або датасет пошкодженим без доказів.

### Наступний обмежений дослід B — визначено, ще не підготовлено

Першим доцільно перевірити **X3D**, оскільки він має найкращий початковий чотирикласовий macro F1, швидку head-частину й готові H06 base/extra32s features. Потрібне парне порівняння **4096/8192 вікон × спільна4-output голова/чотири окремі binary heads** з контрольованою ініціалізацією, однаковими правилами optimizer/early stopping та окремим вибором epoch класу лише за calibration. Наявна A joint4096 — збережений контроль; нові runs не мають переписувати A. Незалежні heads дозволять прямо перевірити сумнів користувача, а фактор обсягу — не змішати його з нестачею даних. Це порівняння training/selection схем за однакового frozen backbone, не нових екстракторів. Старий Goal audio лишається контрольним; не перенавчати всю аудіосистему повторно без потреби.

На момент підсумку A перед GPU потрібно було зафіксувати labels/support/дублікати expanded sample, exact cached feature order, output-row init, бюджет і CPU/resume перевірки. Це виконано в наступному розділі. Після B — оцінити потребу в class-specific postprocessing/обґрунтованій зміні loss. Фінальний Goal-only fallback **ще не активовано**. SAI-40 залишається In Progress; test/confirmation закриті.

## B — X3D: обсяг даних та окремі класифікатори, готово до запуску

Користувач доручив виконати це порівняння. Нові код/бюджет/тести: `scripts/run_sai_multilabel_factorial.py`, `configs/multilabel-factorial-budget.json`, `tests/test_multilabel_factorial.py`. Протокол і докази — `runs/sai-multilabel-factorial/plan.json`, `preparation-verification.json`, `tests.log`. **GPU/навчання на дослідних даних ще не запускалися.**

### Матриця та контроль умов

| Training/selection схема |4096 вікон|8192 вікна|
| --- | --- | --- |
| Одна4-output голова, спільна epoch за macro calibration BCE |Завершений A-контроль, повторно не навчаємо|Одна нова голова|
| Чотири1-output голови, окрема epoch класу за його calibration BCE |Чотири нові голови|Чотири нові голови|

Разом **9 нових навчань**, порядок груп: joint8192 → binary4096 (Goal/Substitution/Corner/Shots) → binary8192 (той самий порядок). У кожній групі готові train/calibration ознаки завантажуються один раз і використовуються для всіх її heads; assessment також читається один раз за потреби. Завершені `best.pt` та score stages після resume повторно не обчислюються.

Backbone X3D-S заморожений, ті самі crop32s features6×2048/FP32. Не переходимо на full-frame, іншу роздільність або нове декодування. Seed42, batch16, Adam0,001, max100epochs/patience15 і contextual loss2,5–8с незмінні. Binary classifier починає **з відповідного рядка випадкової A4-output ініціалізації**, включно з classifier/order/outer; не з уже навченої голови й не з одного Goal-рядка для всіх класів. Початкові state SHA однакові між4096/8192 для кожної схеми; CPU RNG stream збережено. Epoch0 допустима; epoch selection використовує лише2 calibration-матчі, не development F1.

Це порівняння **training/selection схем**, а не доказ конкуренції подій за softmax: X3D temporal head містить незалежні лінійні рядки, спільних навчуваних temporal layers між класами немає. Binary loss нормалізується вагами свого класу, joint — усіма; окремі epochs також можуть різнитися. Обидва ефекти відрізняються від самої кількості outputs. За однакового cap epochs8192 допускає більше optimizer updates; обсяг даних тут не порівнюється за однакової кількості обчислень. Зберігаємо всі4 cells та per-class F1/AP contrasts, автоматичного вибору найкращого cell/seed немає.

### Розширена вибірка

H06 base4096 та extra4096 мають8192 унікальних exact window keys, лише official train, без перетину з calibration/development. Обидві частини походять із тих самих300 train-матчів: це більше вікон/покриття подій, не нові матчі. Вікна можуть перекриватися в часі; не трактуємо8192 як8192 незалежні події. Нових даних із validation/test до train не додаємо. Метадані, центровані4-class labels і context weights збережені з identity; SHA всіх4096 extra X3D cache files зафіксовано.

| Sample |Goal+ windows|Substitution+|Corner+|Shots+|Multi-label windows|
| --- | --- | --- | --- | --- | --- |
|Base4096|411|315|351|650|342|
|Extra4096|424|308|335|645|363|
|Expanded8192|835|623|686|1295|705|

Число унікальних покритих timestamps Goal/Substitution/Corner/Shots: base365/283/332/597 → expanded592/513/609/1023. Просте подвоєння вікон не подвоює підтримку унікальних подій.

### Оцінювання й бюджет

Ті самі6 development-матчів і support16/34/54/79, primary±2,5с/LOMO `max_1_fp_per_match` за класами. Три недосяжні center-grid Substitution на0мс зберігаються в primary. A postprocessing для кожного класу та mode не змінюється. У всіх4 cells використовуються **ті самі готові A4-output audio scores** і додатковий old frozen Goal-audio контроль; аудіо не перенавчається. Пороги/аудіоваги кожної голови калібруються за незмінним правилом лише на інших5 матчах. Показуємо окремо ефект4096→8192 для кожної схеми та joint→binary для кожного обсягу, включно з AP-компромісами. Це seed42/development screening, не незалежний test.

Орієнтир B — **20–60хв активного часу ПК**, до вимірювання; hard cap **2год/256MiB нових артефактів**, один CPU-потік, GPU лише для невеликих temporal heads. Наявні великі feature caches не копіюються. Разом із фактичним A26хв50с максимальний активний бюджет A+B становитиме близько2год27хв, без майбутніх незапланованих дослідів. Imports/provenance/hash preflight перед guard не входять до ledger. Missing-cache extraction/source writes заборонені. A-код, best/last/scores/summary/verification не переписуються; B закріпив SHA перевірених A-артефактів.

### Ручні команди

```powershell
Set-Location -LiteralPath 'D:\ML\Pycharm\video-event-highlights'
.\.venv-dev\Scripts\python.exe .\scripts\run_sai_multilabel_factorial.py --session-minutes 30
```

Ctrl+C запитує паузу на збереженій межі. Model/optimizer/RNG і history зберігаються після epoch; незавершена epoch після аварії повторюється. Готові head-training та assessment score files використовуються повторно. Продовження:

```powershell
.\.venv-dev\Scripts\python.exe .\scripts\run_sai_multilabel_factorial.py --resume --session-minutes 30
```

Кожна сесія додає до30хв у межах спільних2год, total cap не обнуляється. Прогрес `H04 epoch...` — спільний перевірений trainer, `cache/context` — читання готових ознак. Повне завершення9 нових trainings і4-cell comparison:

```text
SAI-40B complete: ...\runs\sai-multilabel-factorial\summary.json
```

### Перевірено перед GPU

Реально прочитано expanded train `[8192,6,2048]` і calibration `[10937,6,2048]` через fail-closed read-only loaders, перевірено source identity/row keys/dtype/masks і Goal-label order старого H06. Усі8192 чотирикласові targets незалежно відтворено прямим annotation-loop. Initial forward8 реальних calibration samples для joint та кожного binary точно збігається з відповідними joint outputs: максимальна похибка0, усі5 initial states відповідають плану. CPU CUDA не ініціалізована, optimizer steps на реальних даних0.

Шість нових/усі28 вибраних SAI39/40 CPU-тестів успішні: відповідність initial rows/RNG, відхилення duplicate/non-train expansion,9-stage scope із reuse A-control, factorial F1/AP deltas без best-cell selection, пауза між binary stages без повторного навчання готової голови, відновлення оцінювання зі збережених scores без завантаження ознак/CUDA. Попередній тест trainer із точним epoch/optimizer/dropout/RNG resume також пройшов. Synthetic CPU test optimization не є навчанням на дослідній вибірці. Нових B best/last/scores/budget-ledger ще немає; наступний крок — ручний запуск користувачем, потім перевірка всіх результатів. SAI-40 лишається In Progress, Goal-only fallback не активовано.

## Перевірений підсумок B — 19 листопада

Користувач завершив усі9 нових trainings/assessment за **2264,891с (~37хв45с)** активного бюджету, сумарно259 epochs. Разом із A — приблизно1год04хв34с на готових ознаках. B-артефакти перед додаванням аналізу —5,12MiB. Нової feature extraction немає.

`scripts/verify_sai_multilabel_factorial.py` перевірив source/protocol/initial/checkpoint SHA, best/last states, вибір epochs, early stopping та calibration BCE усіх9 heads наCPU (max абсолютна похибка7,45×10⁻⁹). Усі27 нових event-звітів точно перераховані з probabilities,4 cells/macro-статистика й факторні F1/AP contrasts незалежно відтворені. Перевірка51,484с CPU, без GPU/optimizer. Докази — `runs/sai-multilabel-factorial/analysis.json`, `verification.json`. Старі A-протокол і докази незмінні.

Особливо важливий контроль: binary4096 Goal відтворив попередню single-event X3D/contextual модель **точно за всіма вагами**, не лише за F1/AP; максимальна різниця параметрів0. Із frozen old Goal audio повторено F1 0,8000/AP0,7154. Порівняння head-training не втратило старий контроль.

Чотири окремі linear heads можна скласти в один4-output X3D temporal head без повторного backbone inference. На всіх10 937 calibration-вікнах максимальна різниця probability merged/окремих heads —3,73×10⁻⁹ для4096 і3,64×10⁻¹² для8192. Це перевірка лінійної еквівалентності, не нова production-модель або benchmark повної швидкості.

### Результати чотирьох cells

Primary F1 video+**однакові A4-output audio scores**, ті самі6 development-матчів,±2,5с:

| X3D training/selection | Goal | Substitution | Corner | Shots on target | Macro F1 | Macro local tight AP |
| --- | --- | --- | --- | --- | --- | --- |
|Joint4096, A-контроль|0,7097|0,3333|0,5238|0,3238|0,4727|0,4325|
|Joint8192|0,7586|0,2609|0,6444|0,3168|0,4952|0,4221|
|Binary4096|0,6429|0,4000|0,5238|0,3137|0,4701|0,4357|
|Binary8192|0,6875|0,2353|0,6517|0,3434|0,4795|0,4163|

- **Дані:** joint4096→8192 піднімає macro F1 лише0,4727→0,4952; macro AP водночас падає0,4325→0,4221. Основний приріст — Corner. Video-only Corner зростає0,5185→**0,6813** (31TP/6FP/23FN, AP0,6159), fusion0,5238→0,6444. Для binary Corner fusion0,5238→0,6517, але Substitution0,4000→0,2353; збільшення sampled train не є універсальним виправленням.
- **Розділення класів:** за4096 macro fusion0,4701 замість joint0,4727, за8192 —0,4795 замість0,4952. Binary4096 Substitution покращується до0,4000 (10/6/24), однак решта показників не демонструє загальної переваги separate heads. Це не доказ шкідливості кількох outputs; class-wise loss normalization/epoch selection залишаються частиною порівняння.
- **Удари:** найбільший strict fusion у B0,3434 (binary8192,17TP/3FP/62FN): precision0,85, але recall лише0,2152. Проблема значною мірою в пропусках за заданого FP-режиму. Підміна primary policy результатом max-F1 не допускається.
- **Goal:** best B cell за новим audio0,7586, а з old Goal audio joint8192/binary8192 —0,6667 проти A joint4096/old audio0,8387. Тому не замінюємо Goal-кандидатів автоматично більшою вибіркою. У B не покращено попередні A/SAI-39 Goal результати; всі вони лишаються окремими source controls.

Один seed/шість development-матчів не дозволяють заявити насичення навчання або непридатність усього датасету. Встановлено лише те, що конкретне подвоєння cached sample і ці training/selection схеми не дають достатньої якості всіх4 класів. Немає автоматичного best-cell selection чи зміни production scope. Goal-only fallback поки умовний.

## C — чотири класи T-DEED за збереженими scores, готово до CPU-запуску

Під час аналізу встановлено: H10 зберіг **усі18 виходів** (Background+17 подій) для кожного native sample, хоча раніше оцінював лише Goal. Це дає додатковий зовнішній орієнтир для інших подій без нових відеоознак, inference, model construction, downloads або training. Спробувати цей дешевий діагностичний крок до рішення про Goal-only доцільніше, ніж одразу запускати новий великий GPU-дослід. Чотири core-конфігурації не замінюємо T-DEED.

Код `scripts/run_sai_tdeed_multilabel.py`, config `configs/tdeed-multilabel-budget.json`, тести `tests/test_tdeed_multilabel.py`; protocol/CPU proofs/log — `runs/sai-tdeed-multilabel/`. Зіставлення з перевіреним авторським class.txt/CPU-report: Goal3, Substitution4, Corner14, Shots on target6. Підтверджені SHA H10-protocol/proof/checkpoint/source/class mapping та всіх16 final-score files, відповідність тих самих2calibration+6development матчів із A/B. Canonical4-class truth і support16/34/54/79 збережені.

Native actual-PTS grid близько480мс, без smoothing, hard NMS4с — той самий H10 contract. Для кожного класу незалежний LOMO threshold fit лише на інших5 матчах, primary±2,5с/max1FP fitting budget; додатково thresholds із2 calibration-матчів переносяться незмінно, fixed0.5. Goal мусить **точно** відтворити всі раніше перевірені H10 metrics/folds/thresholds/AP/calibration-transfer до прийняття решти звітів. Без нового пошуку variants/weights.

Обмеження зовнішнього орієнтира: футбол-спеціалізовані ready weights, інший training/data budget і архітектура, native point grid замість наших center windows; development матчі належать до author-validation, використаної для checkpoint selection. Це не незалежний test, не рівний за ресурсами architecture comparison і не доказ, що одна зміна backbone сама спричиняє різницю. На native grid можуть бути досяжними timestamps0, недосяжні центрам наших8с вікон; усі reference events лишаються в primary. Local tight AP не є офіційним17-class mAP.

**Перевірено перед запуском:** усі16 final-score tensors валідні (22 839 calibration+69 133 development samples,18 виходів, timestamps/support/probability range перевірені). На першому реальному таймі Goal candidates точно збігаються зі старим H10 adapter. Чотири нові/32 усіх вибраних CPU-тести пройшли: class mapping, вибір правильного score-column/native timestamp, rejection некоректних кешів, held-out threshold та calibration-transfer label isolation. CUDA не ініціалізована; модель не створювали, training/inference не виконували. Повного C-оцінювання ще не було, class reports/summary/ledger ще немає.

Ручний **CPU-only** запуск, оцінка **1–3хв**, cap10хв/32MiB reports:

```powershell
Set-Location -LiteralPath 'D:\ML\Pycharm\video-event-highlights'
.\.venv-dev\Scripts\python.exe .\scripts\run_sai_tdeed_multilabel.py --session-minutes 10
```

Checkpoint після кожного класу, Ctrl+C — пауза на межі. За потреби продовження тією самою командою з `--resume`; готові class reports не повторюються, спільні10хв не обнуляються. Завершення:

```text
SAI-40C complete: ...\runs\sai-tdeed-multilabel\summary.json
```

Після C — перевірка звітів і рішення про межі кінцевої системи/доцільність подальших bounded змін. До цього не відкривати test/confirmation й не оголошувати SAI-40 завершеним.

## Перевірений підсумок C — 19 листопада

Користувач завершив CPU-перерахунок чотирьох класів за **2,141с активного ledger**, не враховуючи imports/provenance preflight. Це час оцінювання вже готових probabilities, **не** час обробки відео або T-DEED inference. Попередня full-video H10 швидкість лишається окремим вимірюванням; нових training/forward/decoding/GPU не було.

`scripts/verify_sai_tdeed_multilabel.py` перевірив class report identity/SHA, input/protocol/budget, повторно сформував predictions із усіх16 final-score tensors і точно відтворив усі4 LOMO/AP та calibration-transfer звіти, macro-статистику. Goal повністю збігається зі старим H10, включно з thresholds/folds/AP/transfer. Primary matching незалежно перевірено за обраними подіями; розібрано missed events, zero-timestamp references і relaxed timing без зміни primary. CPU verifier2,187с, CUDA не ініціалізована. Докази — `runs/sai-tdeed-multilabel/analysis.json`, `verification.json`.

### Зовнішній T-DEED reference, primary LOMO

Ті самі6 development-матчів, canonical support і±2,5с, class-wise max1FP fitting policy:

| Подія | TP | FP | FN | Precision | Recall | F1 | Local tight AP |
| --- | --- | --- | --- | --- | --- | --- | --- |
|Goal|15|2|1|0,8824|0,9375|**0,9091**|0,8279|
|Substitution|28|3|6|0,9032|0,8235|**0,8615**|0,7205|
|Corner|53|1|1|0,9815|0,9815|**0,9815**|0,8795|
|Shots on target|20|5|59|0,8000|0,2532|**0,3846**|0,5398|

Macro F1 **0,7842**, macro local tight AP **0,7419**. Calibration-only primary threshold transfer дає F1 Goal0,9032 (14/1/2), Substitution0,7636 (21/0/13), Corner0,9908 (54/1/0), Shots0,4038 (21/4/58). Це різні способи вибору порогів; не підміняємо LOMO рядок кращим transfer-результатом. Для Substitution відмінність між LOMO й transfer показує чутливість до малої calibration-панелі.

Три Substitution на timestamp0 **усі пропущені** і цим native-grid reference. Отже, перевага T-DEED над нашими Substitution heads на цій панелі не пояснюється тим, що він знайшов саме ці три недосяжні center-grid події. Primary support34 незмінний, жодного виключення boundaries немає.

### Чому Shots має низький strict F1

Для58 із59 missed Shots існує NMS-кандидат у±2,5с, але його score нижчий за LOMO-поріг; ще один above-threshold кандидат використаний matching для іншої близької reference-події. На тих самих selected predictions розширення допуску до±5/±10с не змінює20TP/5FP/59FN: це не проста помилка timestamp на кілька секунд.

Режим із більшим recall покращує F1 ціною FP: LOMO max-F1 дає54TP/40FP/25FN, F1 **0,6243**. Поріг max-F1, вибраний лише на2 calibration-матчах (0,3891), дає57TP/37FP/22FN, F1 **0,6590**, precision0,6064/recall0,7215. Primary calibration threshold0,8207 дає лише21TP/4FP/58FN. Це встановлений confidence/operating-point компроміс; не оголошуємо0,6590 результатом при попередньому FP-бюджеті й не приймаємо нові thresholds як кінцевий product recipe.

### Інтерпретація та невирішений вибір

На цій панелі спеціалізований багатоподійний T-DEED має сильні результати Goal/Substitution/Corner за тими самими224p відео. Тому сама кількість класів або роздільність224p не є достатнім поясненням слабких core-результатів. Водночас це не доводить придатність кожної анотації, достатність наших4096/8192 sampled windows або окрему причину розриву: відрізняються football-specific training, обсяг/бюджет, архітектура, contextual/native-grid pipeline. Frozen core backbones не є випадковими, але їхній перенос зі shallow heads тут обмежений. Висновок про одну «неправильну модель» чи гарантований результат після unfreezing не встановлено.

Reference залишається зовнішнім: author-validation checkpoint-selection overlap означає, що0,909/0,862/0,981 **не є незалежною якістю на нових матчах**. Core-порівняння чотирьох конфігурацій зберігаємо, T-DEED автоматично не замінює їх і не стає основним застосунком.

Після C користувач обрав продовжити покращення **наших моделей для кількох подій**, орієнтуючись на T-DEED, але перейти лише до Goal, якщо в найближчому bounded циклі результату не буде. T-DEED залишається external reference, автоматичного deployment чи заміни4core-моделей немає. Для завершення SAI-40 ще потрібно зафіксувати схему виходів/кандидатів; test і confirmation залишаються закритими.

## D та короткий цикл адаптації — рішення користувача19 листопада

Первинну статтю, pinned training code/config і фактичні core-модулі зіставлено в [окремому аудиті](../research/notes/SAI40_TDEED_gap.md). Найбільші відмінності — football-trained end-to-end representation проти frozen ImageNet/Kinetics,100 dense temporal outputs проти6 pooled X3D/SlowFast tokens, SGP multi-scale decoder, per-frame classification+displacement, full-frame input, pixel augmentations і checkpoint selection. Це перевірені відмінності; їхній індивідуальний причинний внесок не встановлено. Авторська конфігурація500000frame presentations/epoch та100epochs не є підтвердженням точного номера epoch checkpoint або числа унікальних кадрів.

Першим перевіряємо selective fine-tuning X3D, бо збільшення sample й розділення heads B уже не дали універсального ефекту. Візуальні weights не випадкові, але в A/B вони взагалі не адаптувалися до football labels. При цьому зберігаємо4класи, поточні метрики/FP policy, validation/test separation та всі frozen baselines. Full-frame X3D — наступний окремий spatial control, якщо знадобиться й вкладеться в той самий короткий цикл; H07 full-frame раніше стосувався ResNet/SlowFast. Не змінюємо crop/learning status/label definition непомітно одночасно.

### Межі циклу й stop-gates

1. **D resource gate, до5хв:** однаковий32с контекстний input із6 native X3D clips, frozen control проти trainable last residual stage. Перевіряємо backward, реально оновлені weights, VRAM/time. Це не quality training.
2. **Один bounded quality pilot після D:** frozen/adapt suffix на однаковому невеликому train-only стратифікованому sample й однаковій calibration-панелі, source head/init/precision/inputs/optimizer зафіксувати перед запуском. Візуальні feature caches A/B не містять графа або prefix maps; вони самі не дозволяють донавчити backbone. Для pilot потрібні нові train/calibration image або prefix inputs, їхній обсяг/час і вільний диск перевірити за D перед окремим протоколом. Робочий cap quality-pilot — до2год активного ПК; нові caches не створювати без конкретного size budget. За потреби full-frame control допускається лише як явна парна зміна в цьому ж обмеженому циклі.
3. **Одна full-event перевірка лише за позитивного сигналу pilot:** незмінні6development-матчів/±2,5с/FP-policy, Goal guardrail, TP/FP/FN/F1/AP кожного класу. Робочий додатковий cap — до2год за реальним прогнозом швидкості; інакше обсяг переглядається до запуску. Selected-window AP не підміняє full-match event F1.

Інженерний screen для pilot: парний приріст mean calibration-window AP для Substitution/Corner орієнтовно≥0,05, без падіння GoalAP>0,03; це попередній gate, не статистичний доказ і не production acceptance. Exact sample/seed/epochs/sampler/gates зафіксувати в quality-протоколі **до** навчання. Для повного event-етапу окремо фіксуємо F1/AP guardrails; не вважаємо вдалим більше FP при незмінній чутливості.

Якщо немає вимірюваного корисного прогресу або допустимий час/диск не дозволяє перевірку, не розширюємо автоматично обсяг до великого retraining/нових архітектур. За прямою вказівкою користувача основний режим тоді обмежується Goal, інші результати лишаються дослідними. Якщо pilot покращує лише window metrics, рішення про product scope чекає event-перевірки.4core frozen comparison не замінюємо непомітно selective-adapted результатом: adapted variant має окремий рядок і бюджет. Досягнення T-DEED-level не обіцяємо: reference author-validation-biased, інший training budget, Shot у strict режимі сам має лише0,3846.

### D: ресурсний probe підготовлено

Код `scripts/run_sai_x3d_adaptation_probe.py`, бюджет `configs/x3d-adaptation-probe-budget.json`, тести `tests/test_x3d_adaptation_probe.py`. Протокол/докази/лог — `runs/sai-x3d-adaptation-probe/`. Користувач запускає GPU сам.

Два short cases з однаковими початковими backbone/head states: frozen та unfreeze `backbone.blocks[4]` (**1 347 440 backbone parameters**). Для кожного лише1warmup+3measured optimizer steps на одному official-train window із Corner label, не epoch-навчання. Увесь наш6-token input:6×13RGB frames,182crop, FP32, effective window batch1; native clips обробляються послідовно, gradients з6suffix graphs зберігаються до спільного four-output BCE/backward. HeadLR0,001/suffixLR0,00001. Source weights, frozen prefix і BN running buffers мають лишитися незмінними; suffix update обов'язковий у adapted case. Temporary parameters відкидаються, production weights/feature caches не зберігаються.

За замовчуванням strict deterministic ops; лише під час adapted backward дозволено scoped warn-only для відомого `avg_pool3d_backward_cuda`, інші warnings зупиняють case. Flags відновлюються після backward навіть за помилки. Це відома межа CUDA-операції з H08, не обіцянка bitwise GPU-відтворюваності. OOM зберігається як результат resource gate; не приховуємо memory failures.

На CPU strict-завантажено фактичний X3D checkpoint, перевірено raw-head activation=None і suffix-only trainable set, реально декодовано всі6 інтервалів обраного32с window без padding. Входи `[3,13,182,182]`×6 finite, SHA кожного tensor і джерела збережені; forward/backward/CUDA не виконувалися. Чотири нові/усі36 вибраних CPU-тестів успішні: suffix-only gradients через6clips, frozen control, BN buffers, scoped determinism restoration і rejection сторонніх warnings. Synthetic CPU gradients не є quality training на відеоданих. D GPU cases/ledger/summary ще немає.

Ручний запуск, орієнтир1–3хв, hard cap5хв/32MiB reports:

```powershell
Set-Location -LiteralPath 'D:\ML\Pycharm\video-event-highlights'
.\.venv-dev\Scripts\python.exe .\scripts\run_sai_x3d_adaptation_probe.py --session-minutes 5
```

Ctrl+C/ліміт — пауза на step boundary, завершені cases не повторюються; перерваний короткий resource case після resume виконується заново. Продовження тією самою командою з `--resume`, спільні5хв не обнуляються. Успіх:

```text
SAI-40D resource probe complete: ...\runs\sai-x3d-adaptation-probe\summary.json
```

Mean step time не включає CPU-decode всього майбутнього sample; full-window batch1 probe не доводить batch16/тривалу стабільність. Після D вимірюємо й фіксуємо бюджет малого quality-pilot, а не запускаємо повне навчання автоматично. Test/confirmation закриті, Goal-only fallback поки не активовано.

### D завершено й перевірено — 19 листопада

Користувач виконав обидва cases без OOM. Mean measured step: frozen **0,1877с**, adapt **0,2240с** (+19,4% за трьома замірами). Peak allocated GPU tensors — **162,89/389,94MiB**, reserved — **186/490MiB**. Окремі1warmup+3steps, а не оцінка тривалого навчання чи температури; decode/I/O не включені у step timing. Ledger активної GPU-фази3,375с також не є повною тривалістю команди з imports/preflight.

Pinned launcher підтвердив оновлення у suffix із1 347 440 trainable parameters, незмінність frozen parameters/BN buffers; лише очікуване `avg_pool3d_backward_cuda` warning у scoped backward. Перевірка update вимагає зміни хоча б одного trainable tensor, не доводить зміну кожного scalar parameter. Новий CPU verifier `scripts/verify_sai_x3d_adaptation_probe.py` відтворив protocol і SHA реальних6inputs, перевірив paired identities, runtime assertions, арифметику та budget. Докази `runs/sai-x3d-adaptation-probe/analysis.json`, `verification.json`, час verifier10,266с, GPU не використовувався. Тимчасові ваги D не збережено, тому незалежно переграти parameter updates з checkpoints неможливо: це перевірені runtime assertions, не повторне GPU-виконання. Якість D не вимірював. Resource gate пройдено; D повторювати не потрібно.

### E: парний пілот якості готовий до ручного запуску

Код `scripts/run_sai_x3d_adaptation_pilot.py`, budget `configs/x3d-adaptation-pilot-budget.json`, тести `tests/test_x3d_adaptation_pilot.py`; protocol, CPU proofs/logs — `runs/sai-x3d-adaptation-pilot/`. Це один обмежений contrast **frozen suffix vs train blocks[4]**, а не новий великий search або заміна4core configurations.

- **Спільні inputs:**224p, існуючий182center-crop і32с/six native clips. Full-frame/аудіо/нову архітектуру одночасно не додаємо. Frozen prefix blocks0..3 кешуємо до pooling у FP32: `[6,96,13,12,12]` на window. Обидва arms отримують ті самі maps/masks; frozen blocks5 проводять gradients до blocks4. Старі2048вектори не дозволяють такого backward, тому вони не підміняють prefix maps. Старі features могли бути отримані FP16-профілем: новий FP32 paired control не заявлено bitwise-identical до старих B features.
- **Дані:**512 унікальних train windows із241 official-train матчу, max4windows/match, без overlap>4с у межах half. Позитивні квоти за різними найближчими timestamps Goal64/Substitution96/Corner96/Shots64; решта — background без жодної4мітки й без contextual ambiguity. Actual positive-window support64/96/96/64.128 calibration windows із тих самих2окремих calibration матчів: найближче доступне window для кожного reference event плюс distant background; positive-window support7/9/18/27. Це не7незалежних голів: reference Goal4/Sub9/Corner17/Shots23, один event може позначати кілька відібраних windows. Development6матчів і confirmation/test для E не відкриваємо.
- **Ініціалізація:**однаковий pretrained Kinetics X3D suffix і вже навчений B joint8192 head. Початкові weights/SHA однакові, epoch0 може бути обраний. Не починаємо backbone з нуля.
- **Навчання:**seed42, FP32, microbatch1window, effectivebatch16 шляхом накопичення gradients. Weighted BCE нормується на суму contextual weights усієї групи16, а не окремо по window. Adam headLR0,0003/suffixLR0,00001, max10epochs/patience3; checkpoint selection — unweighted4-class BCE на fixed128 calibration windows. BN buffers/frozen parameters перевіряються, scoped warning policy D збережено. Час і memory останньої completion session записуються окремо від загального ledger.
- **Screen зафіксований до запуску:**adapt−frozen mean window AP(Sub,Corner)≥0,05 і Goal window AP не падає більш ніж0,03. Це engineering gate на stratified calibration panel, не незалежний test і не доказ досягнення якості T-DEED. Epoch selection/BCE та gate/AP використовують ту саму невелику calibration panel, тому позитивний результат потребує окремої full-event перевірки. Усі4 per-class AP зберігаємо, product mode автоматично не змінюємо.
- **Ресурси:**nominal prefix cache2 760 376 320bytes (**2,57GiB**), total artifact hard cap4GiB, total active runtime hard cap2год після preflight, разом cache+обидва arms. На D: є~611GiB вільного простору під час підготовки; перед user-run вільний простір перевіряється повторно. Орієнтир45–90хв попередній, CPU-decode ще не заміряний для всього sample; D timing не гарантує цей прогноз. Якщо cap вичерпано, не розширюємо автоматично.

Реальні старі train8192/calibration10937 caches прочитано read-only для узгодження rows/labels/masks. CPU strict-load і один bounded real forward підтвердили розмір prefix map та **нульову похибку split-vs-whole X3D**.8нових/44вибраних CPU-тестів успішні: weighted accumulation еквівалентне batch objective, mask/gradient через frozen post-block, BN, deterministic sampling, calibration reference coverage, artifact accounting, відмова old pooled cache, interrupted-epoch resume з точним відтворенням weights/history/Adam state. CUDA під час підготовки/тестів не ініціалізована. GPU prefix cache й реальне E навчання ще не виконувалися.

Запуск E (30хв — тривалість однієї сесії, не всього експерименту):

```powershell
Set-Location -LiteralPath 'D:\ML\Pycharm\video-event-highlights'
.\.venv-dev\Scripts\python.exe .\scripts\run_sai_x3d_adaptation_pilot.py --session-minutes 30
```

Порядок: prefix train512 → prefix calibration128 → frozen head training/evaluation → adapted suffix+head training/evaluation → paired summary. Progress друкує cache counts та epochs/AP. Ctrl+C запитує паузу на window/optimizer-group boundary. Prefix cache зберігається по window; training model/optimizer/RNG — по завершеній epoch. Перервана epoch після resume повторюється повністю з останнього checkpoint, тобто кілька хвилин роботи можуть повторитися; завершені arms не перенавчаються. Кожен resume дає нові30хв сесії в межах спільних2год:

```powershell
.\.venv-dev\Scripts\python.exe .\scripts\run_sai_x3d_adaptation_pilot.py --resume --session-minutes 30
```

Успіх: `SAI-40E paired quality screen complete: ...\runs\sai-x3d-adaptation-pilot\summary.json`. Після цього перевіряємо checkpoints/logits/selection/gate, а не запускаємо наступний GPU автоматично. Лише за позитивного сигналу готуємо одну full-event validation із окремим обґрунтованим бюджетом≤2год. Без корисного прогресу повертаємося до погодженого Goal-only фокусу; негативний малий pilot не є доказом неможливості більшого end-to-end навчання.

### E завершено й перевірено — 19 листопада; перехід до Goal-only фокусу

Користувацький E завершився повністю за **1100,609с (~18хв21с)** активного часу: prefix640windows —678,968с (~11хв19с), frozen arm150,218с (~2хв30с), adapt270,828с (~4хв31с). Обидва arms виконали3epochs/96Adamsteps і зупинилися за patience3, а не через time cap або помилку. До10epochs — це максимум, обов'язку виконати всі10 не було. Peak allocated GPU tensors frozen84,12MiB/adapt343,56MiB; це не вимірювання загальної VRAM або температури.

| Calibration BCE | Epoch0 (спільна) | Epoch1 | Epoch2 | Epoch3 | Обрана epoch |
|---|---:|---:|---:|---:|---:|
| Frozen |0,118742|0,139984|0,134576|0,140838|0|
| Adapt suffix |0,118742|0,138573|0,136794|0,150272|0|

Донавчання справді змінювало suffix у last checkpoint; frozen parameters і BN buffers залишилися незмінними. Проте жодна нова epoch не покращила наперед зафіксований calibration BCE. Тому selected best weights обох arms **точно збігаються між собою й із warm-start epoch0**, selected logits також однакові. Це очікуваний відкат до кращого початкового стану, а не пропуск training. Підміни criterion на AP після результату не робимо.

Selected-window AP Goal/Sub/Corner/Shots =1,0000/0,9675/0,8495/0,8681 в обох arms, усі paired deltas0; gate meanSub/Corner≥+0,05 не пройдено. Високі AP на128stratified windows не є повноматчевими F1/AP: тут усі calibration events представлені найближчими windows і distant background, а тисячі інших, зокрема складних негативних windows, відсутні. Це не спростовує раніше встановлених слабких event metrics інших класів.

Новий незалежний CPU verifier `scripts/verify_sai_x3d_adaptation_pilot.py` за34,031с перевірив protocol/provenance/640prefix SHA, identities, best/last states, early stopping, Adam step counts, фактичні suffix changes/frozen weights/BN. Метрики зі збережених128×4logits і gate відтворені точно. Повторний CPU forward **усіх128calibration windows** від saved best weights має maxabs5,72e-6 відносно GPU logits; один forward-pass використано для обох ідентичних моделей. GPU/нове training агент не запускав. Докази — E `analysis.json`, `verification.json`.

**Рішення за погодженим bounded циклом:** адаптацію не приймаємо; gated full-event adaptation run не готуємо, оскільки сигналу немає. Відповідно до умовної вказівки користувача основний продуктовий фокус повертається до **Goal-only**, а чотирикласові A/B/C/E результати й T-DEED лишаються дослідними матеріалами. Малий512window pilot не доводить, що ширше football fine-tuning ніколи не спрацює; велике retraining або новий search у цьому циклі не додаємо. Назва диплома/статті та чотири core configurations збережені; готові4-output checkpoints не переписуємо.

Перед SAI-41 потрібно окремо зафіксувати остаточний Goal candidate/weights/audio/postprocessing кожної4core configurations за development та явну схему Goal-only outputs. SAI-40 залишається In Progress до цього freeze. Потім SAI-41 перевіряє frozen candidates на6додаткових validation-матчах за окремим протоколом/ресурсним прогнозом. Confirmation/test зараз не відкривалися; нової GPU-команди після E немає.

### Завершення SAI-40 після freeze — 19 листопада

Freeze виконано в `runs/sai-goal-confirmation-freeze/plan.json`/`verification.json`: primary4binary +secondary4jointGoal із current SAI-40A, seed42, один старий Goal audio, mode-specific postprocessing/compatible offset та development-only scalar thresholds/audio weights. Обидва повні lanes зберігаються окремо; нових training або best-seed selection немає.8head strict checks/2sampleCPUforwards, audio/offsetstrict та49CPUтестів успішні. Product output contract Goal/time/confidence/±10с зафіксований. **SAI-40 завершено**, негативні й позитивні результати збережено. Наступний [SAI-41A resource probe](SAI41_Підтвердження_Goal.md) підготовлений настаромуvideo/cap5хв, full-confirmation бюджет/launcher після заміру; GPU запускає користувач, confirmation quality/test зараз закриті.
