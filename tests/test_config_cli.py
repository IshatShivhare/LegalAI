import json

import pytest

from legalai import cli
from legalai.config import Paths, load_settings
from tests.conftest import REPO_ROOT


def test_repo_config_loads_and_resolves_paths():
    settings = load_settings(REPO_ROOT / "configs" / "pipeline.yaml", load_env=False)
    assert settings.paths.raw == (settings.root / "data" / "raw").resolve()
    assert settings.paths.processed_file("verifier", "X", "jsonl").name == "X.jsonl"
    assert settings.section("llm")["provider"] == "gemini"
    assert "Companies Act, 2013" in settings.excluded_documents


def test_cross_act_themes_name_real_documents():
    """Guards against YAML flow lists splitting 'Name, 1872' into two items."""
    settings = load_settings(REPO_ROOT / "configs" / "pipeline.yaml", load_env=False)
    pdfs = {p.stem for p in settings.paths.raw.glob("*.pdf")}
    themes = settings.section("synthetic")["cross-acts"]["themes"]
    for acts in themes.values():
        assert len(acts) >= 2
        assert set(acts) <= pdfs, set(acts) - pdfs


def test_paths_defaults(tmp_path):
    paths = Paths.from_mapping(tmp_path)
    assert paths.sft == (tmp_path / "data" / "sft").resolve()


def test_missing_config(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_settings(tmp_path / "nope.yaml")


def test_cli_models_and_status(capsys, monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    assert cli.main(["models"]) == 0
    models = json.loads(capsys.readouterr().out)
    assert models["llama"] == "meta-llama/Llama-3.1-8B-Instruct"

    assert cli.main(["status", "Indian Contract Act, 1872"]) == 0
    status = json.loads(capsys.readouterr().out)["Indian Contract Act, 1872"]
    assert status["extract"] and status["verify"] and status["multi-hop"]


def test_cli_requires_command():
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args([])
