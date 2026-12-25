"""The deployment settings file."""

import os

from src.runtime_config import DEFAULT_PATH, load_runtime_env, parse_env_text


def test_parsing_ignores_comments_and_blank_lines_and_strips_quotes():
    text = """
    # a comment
    PLAIN=value
    SPACED =  padded value
    QUOTED="in quotes"
    SINGLE='also quoted'
    export EXPORTED=1
    EMPTY=
    #COMMENTED_OUT=1
    not a setting line
    9BAD=1
    WITH_EQUALS=a=b
    """
    assert parse_env_text(text) == {
        "PLAIN": "value",
        "SPACED": "padded value",
        "QUOTED": "in quotes",
        "SINGLE": "also quoted",
        "EXPORTED": "1",
        "EMPTY": "",
        "WITH_EQUALS": "a=b",
    }


def test_environment_wins_over_the_file(tmp_path, monkeypatch):
    settings = tmp_path / "runtime.env"
    settings.write_text("MMR_TEST_ALREADY_SET=from-file\nMMR_TEST_NEW=from-file\n")
    monkeypatch.setenv("MMR_TEST_ALREADY_SET", "from-environment")
    monkeypatch.delenv("MMR_TEST_NEW", raising=False)
    applied = load_runtime_env(settings)
    try:
        assert applied == {"MMR_TEST_NEW": "from-file"}
        assert os.environ["MMR_TEST_ALREADY_SET"] == "from-environment"
        assert os.environ["MMR_TEST_NEW"] == "from-file"
    finally:
        os.environ.pop("MMR_TEST_NEW", None)


def test_override_replaces_existing_values(tmp_path, monkeypatch):
    settings = tmp_path / "runtime.env"
    settings.write_text("MMR_TEST_ALREADY_SET=from-file\n")
    monkeypatch.setenv("MMR_TEST_ALREADY_SET", "from-environment")
    assert load_runtime_env(settings, override=True) == {"MMR_TEST_ALREADY_SET": "from-file"}
    assert os.environ["MMR_TEST_ALREADY_SET"] == "from-file"


def test_missing_file_is_not_an_error(tmp_path):
    assert load_runtime_env(tmp_path / "absent.env") == {}


def test_alternative_file_can_be_named_in_the_environment(tmp_path, monkeypatch):
    settings = tmp_path / "other.env"
    settings.write_text("MMR_TEST_FROM_OTHER=yes\n")
    monkeypatch.setenv("MMR_RUNTIME_ENV", str(settings))
    monkeypatch.delenv("MMR_TEST_FROM_OTHER", raising=False)
    try:
        assert load_runtime_env() == {"MMR_TEST_FROM_OTHER": "yes"}
    finally:
        os.environ.pop("MMR_TEST_FROM_OTHER", None)


def test_the_shipped_settings_file_parses_and_only_sets_what_it_documents():
    values = parse_env_text(DEFAULT_PATH.read_text(encoding="utf-8"))
    assert set(values) == {"MMR_RERANK_IMAGES", "MMR_ROUTE_PROBE_REUSE",
                           "GENERATION_VISION_URL", "GENERATION_VISION_MODEL_ID"}, "every other line (including MMR_MEDIA_ROOTS and the reader address) must stay a commented default"
    assert values["MMR_RERANK_IMAGES"] == "none"
    assert values["MMR_ROUTE_PROBE_REUSE"] == "1"
