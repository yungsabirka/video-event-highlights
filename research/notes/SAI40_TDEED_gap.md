# SAI-40: відмінності core-схеми від T-DEED та короткий цикл адаптації

19 листопада 2026 року. Це аудит реалізацій і гіпотези, не встановлена причинна декомпозиція якості.

## Перевірені первинні джерела

- [T-DEED Revisited, авторський PDF](https://arturxe2.github.io/files/TDEED_Revisited.pdf): додатково частково опрацьовано §3.1–3.4, §4.2–4.3 і Appendix B, с.5–11,26–27. Повністю прочитаною статтю не позначаємо. §3.1: RegNetY+GSF; §3.2: multi-scale encoder-decoder/SGP-Mixer; §3.3–3.4: frame-level classification+displacement, CE+MSE, augmentations; Appendix B: positive CE weight5 та native extracted resolution SN-AS.
- [Зафіксований SoccerNet_big.json](https://github.com/arturxe2/T-DEED/blob/d953b4de8a2ad941c565e1683c5b07255cbe644e/config/SoccerNet/SoccerNet_big.json), поля `clip_len=100`, `epoch_num_frames=500000`, `num_epochs=100`, `warm_up_epochs=6`, `start_val_epoch=60`, `criterion=map`, `mixup=true`, `radi_displacement=3`. Це опублікована конфігурація; точний номер epoch вибраного checkpoint не встановлений.500000 означає frame presentations per epoch, не унікальні кадри та не500000 незалежних вікон.
- [train_tdeed.py того самого commit](https://github.com/arturxe2/T-DEED/blob/d953b4de8a2ad941c565e1683c5b07255cbe644e/train_tdeed.py): optimizer/schedule, warmup+cosine, вибір checkpoint за validation mAP після start_val_epoch; SN-AS inference stride12 та half-overlap. Не переносимо загальний опис paper75%/Soft-NMS на наш H10: у перевіреному адаптері50% overlap, hard NMS4с зафіксовані окремо.
- [model/model.py](https://github.com/arturxe2/T-DEED/blob/d953b4de8a2ad941c565e1683c5b07255cbe644e/model/model.py): `_features`, `_temp_fine`, `_pred_fine`, `_pred_displ`; optimizer-mode train/backward для спільної моделі, augmentation/mixup, per-frame losses. Локальна source-копія і конфіг перевірені SHA H10; вони не редагувалися.

## Порівняння з нашою фактичною реалізацією

| Аспект | Core-схема A/B | T-DEED reference |
| --- | --- | --- |
| Навчувана representation | ResNet ImageNet/X3D і SlowFast Kinetics backbones заморожені; у SAI-40 навчаються heads | Football-specific end-to-end representation; RegNetY+GSF і temporal encoder-decoder навчалися разом |
| Temporal resolution | X3D/SlowFast6 pooled subclip-векторів за sparse32с; ResNet32frame tokens, pooling або невеликий Transformer |100 frame tokens із dense per-position outputs; наш H10 actual-PTS крок≈480мс |
| Temporal head | Для X3D/SlowFast linear mean/before-after/outer context; не глибокий нелінійний temporal encoder | Multi-scale encoder-decoder/SGP-Mixer і skip connections |
| Простір | X3D center crop182×182; full-frame раніше перевіряли для ResNet/SlowFast, не X3D | Наш H10 зберігає398×224 full-frame |
| Ціль |4sigmoid outputs одного центрованого window, BCE/context weighting | Per-frame17events+background, softmax CE та displacement MSE |
| Дані/регуляризація | Фіксовані4096/8192cached windows, без нових pixel augmentations | Random clips, pixel augmentations/mixup, published larger training protocol |
| Checkpoint | Мінімальна незважена calibration BCE, epoch0/early stopping15 | Published config criterion validation mAP |

T-DEED processing100RGB frames і наші6×13X3D input frames не можна порівнювати як100 проти6 вхідних кадрів. Різниця — насамперед **100 temporal outputs проти6 уже pooled tokens**, їхня часова щільність, end-to-end навчання та representation. Так само не порівнюємо500000frame presentations з8192windows як однакові одиниці даних.

Факт, що specialized checkpoint показує0,909/0,862/0,981 для Goal/Sub/Corner на наших224p, не ізолює внесок backbone/даних/grid. Авторський checkpoint вибирався за author-validation, з якою перетинається development. Ці числа не є незалежним прогнозом production-якості.

## Гіпотези та порядок

1. Найбільш адресна гіпотеза: обмежена football adaptation заморожених візуальних ознак. Перевірити selective fine-tuning одного suffix X3D — найкращого чотирикласового macro-кандидата A/B — проти frozen control. Наявні H08 адаптації стосувалися ResNet/SlowFast і Goal, не X3D4class; вони не є позитивним доказом майбутнього ефекту.
2. Просторовий контекст: X3D crop може втрачати краї поля/графіку. Full-frame X3D має сенс як окремий парний spatial control, а не одночасна непомітна зміна з unfreezing. Інший spatial shape потребує окремого короткого resource check.
3. Dense temporal representation і SGP-like head — гіпотеза іншого масштабу: готові6pooled tokens не відновлюють втрачені per-frame сигнали. Не видавати малий MLP на тих самих6tokens за відтворення T-DEED. Transformer/NetVLAD/offset ideas раніше перевірялися для Goal; не обіцяємо їхнього універсального ефекту.
4. Не копіювати CE weight5 як BCE pos_weight5 автоматично: відрізняються per-frame/window targets, prevalence і sampler. Так само не замінювати multi-label BCE softmax лише через авторську реалізацію.

Деталі bounded cycle, stop-gates та D-команда — у головному [SAI-40 документі](../../docs/SAI40_Чотири_класи.md). Нових навчань/причинного підтвердження у цьому аудиті немає.
