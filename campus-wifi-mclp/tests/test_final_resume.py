"""Regression checks for resume safety and sensitivity summaries."""
import json
import shutil

import pytest

import run_final_experiments as runner
from campus_wifi.instances import write_json
from plot_results import generate_sensitivity_table, read_csv


@pytest.fixture
def quick_output(tmp_path):
    output = tmp_path / "quick"
    runner.run(output, quick=True)
    return output


@pytest.mark.parametrize("key", ["os", "cpu", "python", "pulp", "cbc", "machine_id"])
def test_environment_mismatch_preserves_output(quick_output, key):
    path = quick_output / "environment.json"
    env = json.loads(path.read_text())
    env[key] = "different"
    write_json(path, env)
    before = {p.relative_to(quick_output): p.read_bytes()
              for p in quick_output.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="different environment.*--output-dir"):
        runner.run(quick_output, quick=True)
    assert before == {p.relative_to(quick_output): p.read_bytes()
                      for p in quick_output.rglob("*") if p.is_file()}


def test_configuration_and_late_hash_mismatch(quick_output):
    with pytest.raises(ValueError, match="different experiment configuration"):
        runner.run(quick_output, quick=True, time_limit=30)
    missing = quick_output / "exact/small_01_1.json"
    missing.unlink()
    late = quick_output / "heuristic/infeasible_01_1.json"
    saved = json.loads(late.read_text())
    saved["input_sha256"] = "incorrect"
    write_json(late, saved)
    with pytest.raises(ValueError, match="input_sha256.*--output-dir"):
        runner.run(quick_output, quick=True)
    assert not missing.exists()


def test_failed_missing_and_incomplete_runs_are_retried(quick_output):
    failed = quick_output / "exact/main_30_1.json"
    missing = quick_output / "greedy/main_30_1.json"
    incomplete = quick_output / "heuristic/main_30_1.json"
    untouched = quick_output / "exact/small_01_1.json"
    before = untouched.read_bytes()
    saved = json.loads(failed.read_text())
    saved.update(status="error_or_unknown", has_feasible_solution=False,
                 is_proven_optimal=False, objective=None, total_seconds=None)
    write_json(failed, saved)
    missing.unlink()
    incomplete.write_text("{", encoding="utf-8")
    config = json.loads((quick_output / "experiment_config.json").read_text())
    cases = [runner.ROOT / path for path in config["instances"]]
    rows = runner.summarize(quick_output, cases, config)
    main = next(row for row in rows if row["instance_id"] == "main_30")
    assert main["exact_failed_repetitions"] == main["heuristic_failed_repetitions"] == 1
    assert main["greedy_missing_repetitions"] == 1
    assert main["exact_status"] == "error_or_unknown"
    assert main["greedy_status"] == "incomplete"
    assert len(read_csv(quick_output / "all_runs.csv")) == 9
    rows = runner.run(quick_output, quick=True)
    main = next(row for row in rows if row["instance_id"] == "main_30")
    assert main["exact_status"] == "optimal"
    assert main["greedy_status"] == main["heuristic_status"] == "feasible"
    assert untouched.read_bytes() == before


def test_later_failed_repetitions_visible_and_excluded_from_runtime(tmp_path):
    source = runner.ROOT / "results" / "final"
    instance_path = runner.ROOT / "data/small_01.json"
    config = json.loads((source / "experiment_config.json").read_text())
    for method in runner.METHODS:
        (tmp_path / method).mkdir()
        for repeat in range(1, 6):
            name = f"small_01_{repeat}.json"
            shutil.copyfile(source / method / name, tmp_path / method / name)
    file = tmp_path / "exact/small_01_2.json"
    failed = json.loads(file.read_text())
    failed.update(status="error_or_unknown", total_seconds=1000, objective=None,
                  has_feasible_solution=False, is_proven_optimal=False)
    write_json(file, failed)
    (tmp_path / "exact/small_01_5.json").unlink()
    row, = runner.summarize(tmp_path, [instance_path], config)
    assert row["exact_status"] == "error_or_unknown"
    assert row["exact_repetitions"] == 3
    assert row["exact_failed_repetitions"] == row["exact_missing_repetitions"] == 1
    assert row["exact_expected_repetitions"] == 5
    assert row["exact_runtime_seconds"] < 1
    statuses = json.loads(row["exact_status_counts"])
    assert statuses == {"error_or_unknown": 1, "missing": 1, "optimal": 3}
    assert len(read_csv(tmp_path / "all_runs.csv")) == 15


def test_legacy_paths_and_incomplete_legacy_safety(quick_output):
    config_path = quick_output / "experiment_config.json"
    environment_path = quick_output / "environment.json"
    config = json.loads(config_path.read_text())
    config.pop("input_hashes")
    config["instances"] = [p.replace("/", "\\") for p in config["instances"]]
    environment = json.loads(environment_path.read_text())
    environment.pop("machine_id")
    environment["settings"] = config
    write_json(config_path, config)
    write_json(environment_path, environment)
    runner.run(quick_output, quick=True)
    (quick_output / "exact/main_30_1.json").unlink()
    with pytest.raises(ValueError, match="Legacy output.*--output-dir"):
        runner.run(quick_output, quick=True)


def test_sensitivity_both_cross_zone_variants(tmp_path):
    source = runner.ROOT / "results" / "final"
    config = json.loads((source / "experiment_config.json").read_text())
    paths = [runner.ROOT / runner.normalized_path(p) for p in config["instances"]
             if runner.is_sensitivity(runner.normalized_path(p).split("/")[-1].removesuffix(".json"))]
    for method in runner.METHODS:
        (tmp_path / method).mkdir()
        for path in paths:
            for file in (source / method).glob(f"{path.stem}_*.json"):
                shutil.copyfile(file, tmp_path / method / file.name)
    runner.summarize(tmp_path, paths, config)
    generate_sensitivity_table(tmp_path)
    for file in (tmp_path / "sensitivity_summary.csv", tmp_path / "tables/06_sensitivity.csv"):
        rows = {r["instance_id"]: r for r in read_csv(file)}
        assert len(rows) == 9
        for ident, expected in (("cross_zone_150", ("964", "923", "936")),
                                ("cross_zone_150_no_zone_minimums", ("1086", "1044", "1081"))):
            assert tuple(rows[ident][f"{method}_objective"] for method in runner.METHODS) == expected
