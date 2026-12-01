# Tools

Helper scripts that do not produce experiment results. Run from the project root,
e.g. `.\.venv-dev\Scripts\python.exe tools\install_ffmpeg.py`.
Until 2026-12-01 these lived in `scripts/`; older notes in `docs/` may still use that path.

## Environment setup

| Script | Purpose |
|---|---|
| `install_ffmpeg.py` | Download FFmpeg pinned by URL and SHA-256 in `configs/ffmpeg.windows.json` into `.tools/` |
| `download_torch_wheel.py` | Resumable, SHA-checked download of the official PyTorch wheel |
| `fetch_resnet18_weights.py`, `fetch_video_weights.py` | Download and verify pretrained ResNet-18 / X3D-S / SlowFast weights |
| `lock_environment.py` | Write `requirements/windows-py312.lock.txt` from the working environment |
| `check_mlflow_ui.py` | Check that the local MLflow UI starts |
| `thermal_observation.py`, `read_cpu_sensors.ps1`, `CpuSensorReader.cs` | Read-only CPU/GPU temperature telemetry around a bounded extraction workload |

## Reports and figures

| Script | Purpose |
|---|---|
| `write_resource_report.py` | Budget proposals from measured costs and real video durations |
| `write_dataset_audit_report.py`, `fetch_audit_references.py` | Dataset audit report |
| `generate_report_figures.py`, `build_practice_report_figures.py`, `prepare_short_article_figures.py` | Illustrations for the practice report and article |
| `build_source_register.py` | Literature register in `research/` |

## Practice documents (DOCX)

`prepare_practice_specification.py`, `update_current_practice_specification.py`,
`render_practice_specification.ps1`, `apply_specification_to_open_word.ps1`,
`prepare_practice_diary.py`, `format_practice_diary.py`,
`assemble_learning_report.py`, `rebuild_practice_report.py`, `export_practice_report_docx.py`,
`normalize_practice_report_docx.py`, `apply_practice_dstu_3008.py`, `render_practice_report.ps1`,
`format_report_inline_math.py`, `restore_report_tex_math.py`, `refine_practice_equation_layout.py`,
`check_report_materials.py`.

## Conference article

`prepare_conference_article.py`, `build_conference_docx.py`, `check_conference_article.py`,
`render_conference_math.py`, `native_article_equations.py`, `preview_article_flow.py`,
`revise_article_flow.py`.
