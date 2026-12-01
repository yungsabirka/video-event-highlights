# D2 — MultiSports: источники для аудита данных

Дата проверки: 4 ноября 2026 года. Статус: прочитаны релевантные разделы документации и аннотация статьи; полный текст статьи не прочитан в этой задаче.

- Li Y., Chen L., He R., Wang Z., Wu G., Wang L. MultiSports: A Multi-Person Video Dataset of Spatio-Temporally Localized Sports Actions. ICCV, 2021. [arXiv:2105.07404](https://arxiv.org/abs/2105.07404). Аннотация описывает многопользовательскую пространственно-временную локализацию; полный PDF через доступный просмотр не удалось получить.
- [Авторская страница](https://deeperaction.github.io/datasets/multisports.html): Abstract, иллюстрация/описание 25fps tubelets.
- [Авторский README](https://github.com/MCG-NJU/MultiSports): Download Data and Annotations, Evaluation Tools. Указана лицензия CC BY-NC 4.0.
- [Карточка SportsAction/MultiSports](https://huggingface.co/datasets/MCG-NJU/SportsAction): Data Instances/Fields/Splits и Licensing. Документирует PKL и индексирование кадров с 1, классов с 0.
- [evaluate_multisports.py](https://github.com/MCG-NJU/MultiSports/blob/main/evaluate_multisports.py): просмотрены отдельные части расчёта пространственно-временного AP; весь evaluator построчно не проверен.

Локальные факты: восемь TAR, 3200 клипов; train 1574, validation 555, test 1071. GT доступен для 2129 клипов, 24999 tubes. В отдельном test PKL только метаданные. Есть 66 названий классов, сильный дисбаланс и параллельные действия. Проверены все TAR-заголовки, соответствие всех ID, структура GT и 12 медиаобразцов.

В локальном README указаны 28514/10116 tubes для train/validation; прочитанный PKL даёт 18422/6577 и совпадает с кешированным LFS-хешем. [ПОТРІБНА ПЕРЕВІРКА] Причина расхождения и версия этих чисел; не считать их доказательством повреждения файла. Статистика статьи не подменяет локальные счётчики.

Интерпретация: для нашей задачи нужно согласовать производную постановку, параллельные метки/области людей и независимую финальную оценку. Удаление пространственной части не сохраняет исходный benchmark tube mAP. Датасет и классы ещё не выбраны.

Результат: `docs/Аудит_датасетів_SAI-7.md`, `docs/checks/dataset-audit.windows.json`.
