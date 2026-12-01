# Реєстр джерел для звіту з практики та навчального документа

## Джерела першої конференційної редакції — 16 листопада 2026 року

Для `writing/Стаття_конференція_2026.md` перевірено первинні публікації SoccerNet-v2 та аудіовізуального spotting Vanderplaetse–Dupont; повторно звірено бібліографію ResNet, Transformer, X3D та SlowFast із використанням S1/S3/S5/S6. Нумерація [1]–[6] належить саме статті. Статус — частково опрацьовано; повноту читання користувачем не стверджуємо. Точні URL, місця ключових тверджень і межі інтерпретації — [картка джерел статті](notes/Conference_article_sources_2026.md). Літературну унікальність усього питання ще не встановлено.

## Конференційні приклади — 16 листопада 2026 року

| ID | Джерело | Статус і призначення | Картка |
| --- | --- | --- | --- |
| C24 | «Системні науки та інформатика», III конференція, 25–29 листопада 2024 року, 462 с.; PDF надано користувачем | Частково опрацьовано: вихідні відомості, оглавлення, три статті повністю; приклад формату, не підтвердження нашої новизни | [Спільна картка](notes/Conference_proceedings_2024_2025.md) |
| C25 | «Системні науки та інформатика», IV конференція, 1–5 грудня 2025 року, 347 с.; PDF надано користувачем | Частково опрацьовано: вихідні відомості, оглавлення, три статті повністю; приклад формату, не актуальні правила подання | [Спільна картка](notes/Conference_proceedings_2024_2025.md) |

Детальні сторінки й межі перевірки наведено в картці. Бібліографічні посилання самих доповідей окремо не перевірялися; ці джерела не додано автоматично до бібліографії майбутньої статті.

Дата перевірки: 10 жовтня 2026 року.

Реєстр фіксує роботу над текстами, а не підтверджує читання джерел користувачем. Для статей перевірено бібліографію та релевантні розділи методу; статус — **частково опрацьовано**. Для документації перевірено потрібні сторінки й розділи. Жодну роботу не позначено повністю прочитаною. Препринт і конференційна публікація можуть мати різну пагінацію, тому твердження прив'язано насамперед до розділів, формул, таблиць і рисунків.

URL/метадані перевірялися через вебінструмент. Частина адрес CVF повертала 403; релевантний текст прочитано в первинних arXiv-версіях. Картки вказують фактично використану версію. DOI не додається, якщо його окремо не перевірено.

## Первинні дослідження

| ID | Джерело | Роль у нашій роботі | Статус | Місце твердження | Картка |
| --- | --- | --- | --- | --- | --- |
| S1 | [Deep Residual Learning for Image Recognition](https://openaccess.thecvf.com/content_cvpr_2016/html/He_Deep_Residual_Learning_CVPR_2016_paper.html) | Просторовий екстрактор для двох базових підходів. | Частково опрацьовано | §3.1–3.3; equations (1)–(2); Figure 2; Table 1 | [Картка](notes/S1.md) |
| S2 | [Long-term Recurrent Convolutional Networks for Visual Recognition and Description](https://arxiv.org/abs/1411.4389) | Теоретичний контекст часових модулів, не додаткова обов'язкова модель. | Частково опрацьовано | §2 Background; §3 LRCN model; Figure 1 | [Картка](notes/S2.md) |
| S3 | [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Математична основа малого часового Transformer на ознаках кадрів. | Частково опрацьовано | §3.2.1–3.2.2; equation (1); §3.5 Positional Encoding | [Картка](notes/S3.md) |
| S4 | [Quo Vadis, Action Recognition? A New Model and the Kinetics Dataset](https://arxiv.org/abs/1705.07750) | Теоретичне пояснення переходу від 2D до 3D. | Частково опрацьовано | §2.4 The New: Two-Stream Inflated 3D ConvNets; Figure 1 | [Картка](notes/S4.md) |
| S5 | [X3D: Expanding Architectures for Efficient Video Recognition](https://openaccess.thecvf.com/content_CVPR_2020/html/Feichtenhofer_X3D_Expanding_Architectures_for_Efficient_Video_Recognition_CVPR_2020_paper.html) | Погоджений просторово-часовий підхід X3D-S. | Частково опрацьовано | §3 X3D Networks; network expansion axes; Figure 1; Table 1 | [Картка](notes/S5.md) |
| S6 | [SlowFast Networks for Video Recognition](https://openaccess.thecvf.com/content_ICCV_2019/html/Feichtenhofer_SlowFast_Networks_for_Video_Recognition_ICCV_2019_paper.html) | Погоджений підхід SlowFast-R50. | Частково опрацьовано | §3.1–3.4; Figure 1; description of α and β | [Картка](notes/S6.md) |
| S7 | [Is Space-Time Attention All You Need for Video Understanding?](https://proceedings.mlr.press/v139/bertasius21a.html) | Контекст повного відеотрансформера та відмінності від часового модуля на ResNet-ознаках. | Частково опрацьовано | §3 Proposed Method; divided space-time attention; Figure 2 | [Картка](notes/S7.md) |
| S8 | [ActionFormer: Localizing Moments of Actions with Transformers](https://arxiv.org/abs/2202.07925) | Контекст прямої часової локалізації на відміну від класифікації ковзних кліпів. | Частково опрацьовано | §3.1–3.3; equations (1)–(5); Figure 2; §3.4 Inference; первинний metrics.py: compute_average_precision_detection / interpolated_prec_rec | [Картка](notes/S8.md) |
| S9 | [ByteTrack: Multi-Object Tracking by Associating Every Detection Box](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/315_ECCV_2022_paper.php) | Додатковий напрям траєкторій та ознак руху. | Частково опрацьовано | §3 BYTE; association of high- and low-score detections; Algorithm 1; первинний код BYTETracker / STrack; KalmanFilter.predict / update | [Картка](notes/S9.md) |

## Офіційна документація

| ID | Документ | Для чого перевірено | Місце | Картка |
| --- | --- | --- | --- | --- |
| S10 | [PyTorch documentation: autograd, mixed precision and CUDA semantics](https://docs.pytorch.org/docs/2.14/notes/autograd.html) | Перевірка принципів адаптації, навчальних фрагментів коду й протоколу ресурсних вимірювань. | Autograd: Locally disabling gradient computation / Evaluation Mode; AMP: Gradient accumulation; CUDA: Asynchronous execution | [Картка](notes/S10.md) |
| S11 | [torchvision.models.resnet18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html) | Просторовий екстрактор та узгодження передобробки. | Signature; weights; ResNet18_Weights; inference transforms | [Картка](notes/S11.md) |
| S12 | [Running a pre-trained PyTorchVideo classification model using Torch Hub](https://pytorchvideo.org/docs/tutorial_torchhub_inference) | Роль бібліотеки для X3D-S і SlowFast-R50. | Load Model; Input Transform; PackPathway; Get model predictions; model zoo | [Картка](notes/S12.md) |
| S13 | [FFmpeg documentation](https://ffmpeg.org/ffmpeg.html) | Декодування та формування відеодобірки. | §3.1 Streamcopy; §3.2 Transcoding; §5.4 Main options (-ss, -t); filters fps/scale/concat; concat demuxer | [Картка](notes/S13.md) |
| S14 | [Getting Started with Videos](https://docs.opencv.org/4.13.0/dd/d43/tutorial_py_video_display.html) | Пояснення покадрової обробки поряд із FFmpeg. | Capture Video from Camera / Playing Video from file; VideoCapture.read; release; VideoWriter | [Картка](notes/S14.md) |
| S15 | [MLflow Tracking](https://mlflow.org/docs/latest/ml/tracking/) | Відтворюваність і документування майбутніх експериментів. | Concepts (Runs / Experiments); Tracking Runs; Tracking UI; Backend Store / Artifact Store; Common Setups | [Картка](notes/S15.md) |
| S16 | [ONNX Concepts](https://onnx.ai/onnx/intro/concepts.html) | Додатковий напрям експорту моделі. | Graph; serialization; metadata; What is an opset version? | [Картка](notes/S16.md) |
| S17 | [ONNX Runtime Execution Providers](https://onnxruntime.ai/docs/execution-providers/) | Додатковий інференс і перевірка числової еквівалентності. | Execution Providers; Use Execution Providers; priority and fallback; quantization overview | [Картка](notes/S17.md) |
| S18 | [TensorRT documentation: Working with Quantized Types](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-with-quantized-types.html) | Додатковий напрям TensorRT та INT8. | Quantization Workflows; Quantization Schemes; Explicit Quantization | [Картка](notes/S18.md) |
| S19 | [Model Prediction with Ultralytics YOLO](https://docs.ultralytics.com/modes/predict/) | Необов'язковий навчальний блок YOLO + ByteTrack. | Inference Sources; Results; Boxes; coordinates, confidence, class identifiers | [Картка](notes/S19.md) |

## Що можна й чого поки не можна встановити

Огляд дає теоретичну основу залишкових ознак, часових модулів, просторово-часових мереж, локалізації й трекінгу. Порівняння ResNet-18 + pooling із ResNet-18 + часовим Transformer планується на однакових просторових ознаках. Міжсімейне порівняння також залежатиме від попереднього навчання, підготовки входу та режиму адаптації.

Власний внесок і новизну статті ще не встановлено. Цей реєстр не є вичерпним оглядом усіх близьких робіт. Наступне дослідницьке завдання — систематично прочитати джерела, доповнити близькі дослідження та визначити перевірювану прогалину. Дані авторів у джерелах не є вибором нашого датасету.

## Добір рисунків для нового плану звіту — 11 жовтня 2026 року

Через первинні arXiv-PDF перевірено підписи й місце рисунків: S1 Figure 2 (PDF с. 2), S3 Figure 2 (с. 4), S5 Figure 1 (с. 1), S6 Figure 1 (с. 1), додатково S2 Figure 1 у v4 (с. 1). Це вибір кандидатів для ілюстрування методів, а не повне читання статей; рисунки ще не вилучено й не вставлено. Точні URL, ролі та відмінність авторських схем від оригіналів наведено в розділі 8 `docs/practice/План_звіту_практики.md`.

## Використані рисунки у перебудованому звіті — 11 жовтня 2026 року

До звіту включено Figure 2 ResNet (S1), Figure 2 Attention (S3), Figure 1 X3D (S5), Figure 1 SlowFast (S6). Первинні PDF збережено в `research/papers/`, вирізані PNG — `writing/assets/practice/`; точні сторінки, координати та SHA256 — у `provenance.json`. Уривки переглянуто візуально й зіставлено з поясненням. LRCN Figure 1 залишається лише перевіреним кандидатом і не вставлявся; статус читання джерел не підвищено до повного.

## Джерела аудиту кандидатів даних — 4 листопада 2026 року

Окремі ідентифікатори D1/D2 стосуються технічного аудиту SAI-7; нумерацію S1–S19 та бібліографію звіту практики не змінено.

| ID | Джерела | Статус опрацювання | Картка |
| --- | --- | --- | --- |
| D1 | Офіційні SoccerNet Action Spotting, Data, Raw HQ та списки матчів SDK | Переглянуто відповідні розділи документації, списки зіставлено з локальними даними; статті повністю не прочитано | [Картка](notes/D1_SoccerNet.md) |
| D2 | Авторські MultiSports README, dataset page, карточка SportsAction/MultiSports, evaluator та Li et al., ICCV 2021 | Переглянуто відповідні розділи й частини коду, прочитано анотацію статті; повний текст не опрацьовано | [Картка](notes/D2_MultiSports.md) |

Звіт — `docs/Аудит_датасетів_SAI-7.md`. Наявність і дослідження кандидатів не є остаточним вибором даних; рішення — SAI-8.

## Джерела для перевірки якості пошуку подій — 6 листопада 2026 року

Частково опрацьовано методи й експерименти, пов'язані з вибіркою SAI-19 і діагностикою SAI-23. Нумерацію джерел звіту практики збережено.

| ID | Джерело | Що перевірено | Картка |
| --- | --- | --- | --- |
| Q1 | [Giancola et al., Towards Active Learning for Action Spotting in Association Football Videos](https://openaccess.thecvf.com/content/CVPR2023W/CVSports/papers/Giancola_Towards_Active_Learning_for_Action_Spotting_in_Association_Football_Videos_CVPRW_2023_paper.pdf) | Криві якості залежно від обсягу й методу відбору навчальних фрагментів, §4.1–4.2, рис. 3, табл. 3. | [Картка](notes/Q1.md) |
| Q2 | [Deliège et al., SoccerNet-v2](https://openaccess.thecvf.com/content/CVPR2021W/CVSports/papers/Deliege_SoccerNet-v2_A_Dataset_and_Benchmarks_for_Holistic_Understanding_of_Broadcast_CVPRW_2021_paper.pdf) | Точкова розмітка, видимість і межі повторів, §3, рис. 3–4. Розрізнення пошуку подій та прив'язки повторів, §4, рис. 5. | [Картка](notes/Q2.md) |
| Q3 | [Cioppa et al., A Context-Aware Loss Function for Action Spotting in Soccer Videos](https://openaccess.thecvf.com/content_CVPR_2020/papers/Cioppa_A_Context-Aware_Loss_Function_for_Action_Spotting_in_Soccer_Videos_CVPR_2020_paper.pdf) | Часові зони контексту й неоднозначність перед подією, §3.1–3.2, рис. 2. Порівняння контекстних і бінарних міток у допоміжній сегментації, табл. 2. | [Картка](notes/Q3.md) |
| Q4 | [Soares et al., Temporally Precise Action Spotting in Soccer Videos Using Dense Detection Anchors](https://arxiv.org/html/2205.10450v2) | Зсув перед NMS і внесок регресії у точність за вузьких допусків, §3.1, §5, рис. 1–2, табл. 2. | [Картка](notes/Q4.md) |
| Q5 | [Shrivastava et al., Training Region-Based Object Detectors With Online Hard Example Mining](https://openaccess.thecvf.com/content_cvpr_2016/papers/Shrivastava_Training_Region-Based_Object_CVPR_2016_paper.pdf) | Відбір прикладів за помилкою поточної моделі та усунення перекриття, §4.1. Дослідницький прецедент із детекції об'єктів у зображеннях. | [Картка](notes/Q5.md) |
| Q6 | [Soares and Shah, Action Spotting using Dense Detection Anchors Revisited](https://arxiv.org/pdf/2206.07846v2) | Підбір ширини hard NMS та лінійного Soft-NMS на validation, §5–6, табл. 1. | [Картка](notes/Q6.md) |

Для нашого першого порівняння фіксуємо спосіб відбору, архітектуру, критерій зупинки й validation та вимірюємо якість залежно від кількості вікон і унікальних подій. Вплив складних негативів перевірятимемо окремо за однакового обсягу. Кандидатів на складні негативи беремо з train після перевірки повторів, сусідніх міток і справжніх пропусків розмітки. Якщо на validation багато прогнозів правильного класу мають систематичний часовий зсув, спочатку порівнюємо правила вибору піка на тих самих scores, потім розглядаємо регресію зсуву на кешованих ознаках. Висновки для нашої системи залишаються гіпотезами до вимірювань.

## Відкриті реалізації SoccerNet — 9 листопада 2026 року

| ID | Джерело | Перевірений матеріал | Картка |
| --- | --- | --- | --- |
| Q7 | E2E-Spot, ECCV 2022 | Додаток A.3 і конфігурація відкритого чекпоінта SoccerNet-v2 | [Картка](notes/Q7.md) |
| Q8 | T-DEED Revisited | Розділи 4.2–4.5, таблиці 2–3, сценарій inference;19.11 додатково частково §3.1–3.4/Appendix B та training code | [Картка](notes/Q8.md), [аудит core/T-DEED](notes/SAI40_TDEED_gap.md) |
| Q9 | Baidu Soccer Embeddings і ASTRA | Походження ознак, протоколи regular та ultra, таблиця 2 Baidu, архітектура ASTRA | [Картка](notes/Q9.md) |
| Q10 | NetVLAD++ | Часове об'єднання ознак до й після події, рис. 1 і метод | [Картка](notes/Q10.md) |

Найближчий зовнішній контроль — відкритий SoccerNet-v2 checkpoint E2E-Spot із RegNetY-200MF. Заплановано зіставити `Goal` на наявних development-матчах із нашим протоколом і записати швидкість. Вибір чекпоінта авторами використовував офіційний validation. Ці матчі слугують діагностикою. Новий test відкриваємо лише після фіксації протоколу і перевірки походження ваг та ознак. Завантаження й прогони в цьому огляді не виконували.
