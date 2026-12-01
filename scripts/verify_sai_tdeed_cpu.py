"""Verify H10 CPU report and on-disk source, dependency and checkpoint hashes."""
import tdeed_reference_runtime as runtime


def main():
    *_, evidence = runtime.verified_preparation()
    evidence.update(phase="H10_CPU_preparation_verified", checkpoint_load_repeated=False,
                    note="Audits the strict-load report and exact files; does not rerun inference or weight loading")
    path = runtime.preparation.WORK / "cpu-verification.json"
    runtime.preparation.atomic_json(path, evidence)
    print(f"H10 CPU artifacts verified: {path}")


if __name__ == "__main__":
    main()
