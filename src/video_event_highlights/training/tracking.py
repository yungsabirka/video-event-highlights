"""Explicit local SQLite MLflow client; no external tracking URI is used."""

import os
from pathlib import Path
from urllib.parse import unquote, urlparse


def local_client(directory: Path):
    # Set before importing MLflow; tracking remains explicit even if the shell has a remote URI.
    os.environ["MLFLOW_DISABLE_TELEMETRY"] = "true"
    from mlflow.tracking import MlflowClient

    directory.mkdir(parents=True, exist_ok=True)
    return MlflowClient(tracking_uri="sqlite:///" + (directory / "mlflow.db").as_posix())


class LocalRun:
    def __init__(self, directory: Path, experiment: str, name: str):
        self.directory, self.experiment, self.name = directory.resolve(), experiment, name

    def __enter__(self):
        self.client = local_client(self.directory)
        experiment = self.client.get_experiment_by_name(self.experiment)
        if experiment is None:
            ident = self.client.create_experiment(self.experiment,
                                                  artifact_location=(self.directory / "artifacts").as_uri())
        else:
            uri = urlparse(experiment.artifact_location)
            # Experiments reused from another setup must not redirect artifacts outside runs/.
            value = unquote(uri.path)
            if os.name == "nt" and value.startswith("/"):
                value = value[1:]
            if uri.scheme != "file" or uri.netloc or not Path(value).resolve().is_relative_to(self.directory):
                raise ValueError("Existing experiment has a nonlocal artifact store")
            ident = experiment.experiment_id
        self.run_id = self.client.create_run(ident, tags={"mlflow.runName": self.name,
                                                        "scope": "infrastructure_smoke_not_model_quality"}).info.run_id
        return self

    def param(self, name: str, value) -> None:
        self.client.log_param(self.run_id, name, str(value))

    def metric(self, name: str, value: float, step: int = 0) -> None:
        self.client.log_metric(self.run_id, name, float(value), step=step)

    def artifacts(self, folder: Path) -> None:
        self.client.log_artifacts(self.run_id, str(folder))

    def __exit__(self, kind, value, traceback):
        if kind:
            self.client.set_tag(self.run_id, "failure_type", kind.__name__)
        self.client.set_terminated(self.run_id, "FAILED" if kind else "FINISHED")


def ui_command(directory: Path, port: int = 5000) -> list[str]:
    import sys
    return [sys.executable, "-m", "mlflow", "server", "--host", "127.0.0.1", "--port", str(port),
            "--workers", "1",
            "--backend-store-uri", "sqlite:///" + (directory / "mlflow.db").as_posix(),
            "--default-artifact-root", (directory / "artifacts").as_uri()]
