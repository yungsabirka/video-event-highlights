# Experiment launchers

Each script here ran one experiment of the thesis. They are kept **byte-for-byte
unchanged**: run folders in `runs/` record the SHA-256 of the code that produced
them, and a resumed run refuses to continue if that code changed. New reusable
code goes into the `video_event_highlights` package instead; document and setup
helpers live in `tools/`.

Conventions shared by the launchers:

- `--session-minutes N` limits one session; `--resume` continues from the last saved boundary.
- Creating `runs/<run>/pause.request` stops a run cleanly at the next boundary.
- Time and cache limits come from the approved budget in `configs/*-budget.json`
  and are charged to `runs/<run>/budget-ledger.json` (see `video_event_highlights.common.budget`).
- `prepare_*` freezes inputs and metadata, `cache_*` extracts features, `run_*` trains or
  scores, `evaluate_*` computes metrics from saved scores, `verify_*` re-checks a finished
  run on CPU without the GPU.

Run them from the project root, e.g. `.\.venv-dev\Scripts\python.exe scripts\run_sai19.py --resume`.

## Index

| Stage | Scripts | Run folder | Report (`docs/`) |
|---|---|---|---|
| SAI-19 main comparison of the four models | `run_sai19.py` | `runs/sai19` | `Результати_SAI-19.md`, `Запуск_SAI-19.md` |
| SAI-23 event spotting and post-processing | `evaluate_sai19_spotting.py`, `evaluate_sai19_validation_postprocessing.py`, `evaluate_sai19_sdk.py` | `runs/sai19` | `Результати_spotting_SAI-23.md`, `Постобробка_validation_SAI-23.md` |
| Speed and optimisation O01–O06, SAI-35 | `run_spatial_experiment.py`, `benchmark_video_path.py`, `benchmark_inference.py` | `runs/optimization`, `outputs/o0*` | `Протокол_O0*.md`, `Результат_O0*.md`, `SAI-35.md`, `Прискорення_відео.md`, `Швидкість_відеошляху.md` |
| Goal-only model comparison | `run_sai_goal_extractors.py`, `run_sai_goal_matched.py`, `run_sai_goal_hypotheses.py`, `evaluate_sai_goal_full_matches.py`, `run_sai_goal_before_after.py`, `run_sai_goal_long_context.py`, `run_sai_goal_full_frame.py`, `run_sai_goal_centered.py`, `evaluate_sai_goal_centered_transfer.py`, `evaluate_goal_offsets.py`, `benchmark_goal_video.py` | `runs/sai-goal-*` | `Порівняння_моделей_Goal.md`, `Пілот_гіпотез_Goal.md`, `Аудит_даних_Goal.md` |
| Data scale and composition | `prepare_sai_quality_scale.py`, `run_sai_quality_scale.py`, `diagnose_sai_quality_scale.py`, `evaluate_quality_scale_postprocessing.py`, `prepare_sai_quality_composition.py`, `run_sai_quality_composition.py`, `evaluate_quality_threshold_transfer.py`, `evaluate_quality_goal_offset.py` | `runs/sai-quality-*` | `План_покращення_якості.md`, `Пілот_обсягу_SoccerNet.md`, `Пілот_складу_SoccerNet.md` |
| H01 long context | `run_sai_goal_context32.py` | `runs/sai-goal-context32` | `H01_Дальній_контекст.md` |
| H02 learned aggregation (NetVLAD) | `run_sai_goal_vlad.py`, `verify_sai_goal_vlad.py` | `runs/sai-goal-vlad` | `H02_Навчувана_агрегація.md` |
| H03 temporal offset | `run_sai_goal_offset.py`, `verify_sai_goal_offset.py` | `runs/sai-goal-offset` | `H03_Часовий_зсув.md` |
| H04 context-weighted loss | `run_sai_goal_context_loss.py`, `verify_sai_goal_context_loss.py` | `runs/sai-goal-context-loss` | `H04_Контекстні_втрати.md` |
| H05 learned score fusion (with audio) | `run_sai_goal_audio.py`, `run_sai_goal_fusion.py`, `verify_sai_goal_fusion.py` | `runs/sai-goal-audio`, `runs/sai-goal-fusion` | `H05_Навчуване_поєднання.md` |
| H06 training data volume and negatives | `prepare_sai_goal_data.py`, `cache_sai_goal_data.py`, `run_sai_goal_data.py`, `verify_sai_goal_data.py` | `runs/sai-goal-data` | `H06_Склад_та_обсяг.md` |
| H07 full frame vs centre crop | `prepare_sai_goal_frame_pilot.py`, `cache_sai_goal_frame_pilot.py`, `run_sai_goal_frame_pilot.py`, `verify_sai_goal_frame_pilot.py`, `prepare_sai_goal_frame_full.py`, `cache_sai_goal_frame_full.py`, `run_sai_goal_frame_full.py`, `verify_sai_goal_frame_full.py`, `benchmark_sai_goal_720p_pair.py`, `evaluate_sai_goal_720p_pair.py` | `runs/sai-goal-frame-*` | `H07_Повний_кадр.md` |
| H08 backbone fine-tuning | `run_sai_backbone_probe.py`, `run_sai_window_probe.py`, `run_sai_backbone_quality_pilot.py`, `cache_sai_backbone_full.py`, `run_sai_backbone_full.py`, matching `verify_*` | `runs/sai-backbone-*`, `runs/sai-window-probe` | `H08_Донавчання.md`, `H08_Повне_вікно.md`, `H08_Пілот_якості.md`, `H08_Повні_матчі.md` |
| H08A audio only | `evaluate_sai_audio_only.py` | `runs/sai-audio-only-audit` | `H08A_Лише_аудіо.md` |
| H09 post-processing ablation | `run_sai_goal_postprocessing.py`, `verify_sai_goal_postprocessing.py` | `runs/sai-goal-postprocessing` | `H09_Постобробка.md` |
| H10 external reference T-DEED | `prepare_tdeed_reference.py`, `tdeed_reference_runtime.py`, `run_sai_tdeed_probe.py`, `run_sai_tdeed_development.py`, `verify_sai_tdeed_*.py` | `runs/sai-tdeed-*` | `H10_TDEED.md` |
| External reference E2E-Spot | `check_e2e_spot_goal.py`, `evaluate_e2e_spot_validation.py` | `runs/e2e-spot-reference` | `Запуск_E2E-Spot.md` |
| SAI-39 combinations and seed repeats | `run_sai_goal_combinations.py`, `run_sai_goal_combined_loss.py`, `run_sai_goal_repeats.py`, matching `verify_*` | `runs/sai-goal-combinations`, `-combined-loss`, `-repeats` | `SAI39_Поєднання_та_seed.md` |
| SAI-40 four event classes | `run_sai_multilabel.py`, `audit_sai_multilabel.py`, `run_sai_multilabel_factorial.py`, `run_sai_tdeed_multilabel.py`, `run_sai_x3d_adaptation_probe.py`, `run_sai_x3d_adaptation_pilot.py`, matching `verify_*` | `runs/sai-multilabel*`, `runs/sai-x3d-adaptation-*` | `SAI40_Чотири_класи.md` |
| SAI-41 Goal confirmation on new matches | `prepare_sai_goal_confirmation.py`, `run_sai_goal_confirmation_probe.py`, `verify_sai_goal_confirmation_probe.py`, `run_sai_goal_confirmation.py`, `resume_sai_goal_confirmation.py` | `runs/sai-goal-confirmation*` | `SAI41_Підтвердження_Goal.md` |
| Reserved test panel | `run_sai_goal_test.py` | `runs/sai-goal-test` | `План_покращення_якості.md` |
| SAI-41C seed repeats on the confirmation panel | `run_sai_goal_confirmation_seeds.py` | `runs/sai-goal-confirmation-seeds` | `SAI42_Покращення_Goal.md` |
| SAI-42 Goal improvement and final test (normalisation, ensembles, more data) | `run_sai_goal_panel_banks.py`, `run_sai_goal_improve.py` | `runs/sai-goal-test-panel`, `runs/sai-goal-confirmation-rescore`, `runs/sai-goal-fresh-panel`, `runs/sai-goal-improve` | `SAI42_Покращення_Goal.md` |
| Full-match retraining of the four heads and learned fusion | `run_sai_goal_retrain.py` | `runs/sai-goal-retrain` | `SAI42_Покращення_Goal.md` |

`docs/STATUS.md` has the dated log of every run, including commands and checks.
