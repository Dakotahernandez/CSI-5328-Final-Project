"""Config loading, overlay merging, and validation."""

from __future__ import annotations

import pytest
import yaml

from unnamed.config import DEFAULT_CONFIG_PATH, Config, deep_merge, load_config


def test_default_config_loads_and_validates():
    cfg = load_config()
    assert cfg.seed == 42
    assert cfg.embedding.model


def test_paths_are_absolute_after_load():
    cfg = load_config()
    assert cfg.paths.database.is_absolute()
    assert cfg.paths.runs.is_absolute()
    assert cfg.paths.database.parent.name == "data"


def test_overlay_overrides_only_stated_keys(tmp_path):
    overlay = tmp_path / "bm25.yaml"
    overlay.write_text("retrieval:\n  mode: bm25\n")
    base = load_config()
    overlaid = load_config(overlay=overlay)
    assert overlaid.retrieval.mode == "bm25"
    # Unstated sibling keys are inherited, not reset to model defaults.
    assert overlaid.retrieval.top_k == base.retrieval.top_k
    assert overlaid.embedding.model == base.embedding.model


def test_deep_merge_replaces_lists_wholesale():
    merged = deep_merge({"a": {"b": [1, 2, 3], "c": 1}}, {"a": {"b": [9]}})
    assert merged["a"]["b"] == [9]
    assert merged["a"]["c"] == 1


def test_deep_merge_does_not_mutate_inputs():
    base = {"a": {"b": 1}}
    deep_merge(base, {"a": {"b": 2}})
    assert base == {"a": {"b": 1}}


def test_unknown_key_is_rejected():
    """A typo in YAML must fail loudly rather than being silently ignored."""
    with pytest.raises(Exception, match="extra"):
        Config(**{**yaml.safe_load(DEFAULT_CONFIG_PATH.read_text()), "embeddingg": {}})


def _base_dict() -> dict:
    return yaml.safe_load(DEFAULT_CONFIG_PATH.read_text())


@pytest.mark.parametrize(
    ("overlay", "match"),
    [
        # Removed sections are rejected rather than silently ignored.
        ({"chunking": {"overlap_tokens": 512}}, "chunking"),
        ({"embedding": {"dim": 384}}, "dim"),
        ({"retrieval": {"top_k": 0}}, "top_k"),
    ],
)
def test_invalid_configs_are_rejected(overlay, match):
    with pytest.raises(Exception, match=match):
        Config(**deep_merge(_base_dict(), overlay))


# --------------------------------------------------------------------------- #
# Citation check
# --------------------------------------------------------------------------- #


def test_citation_check_is_on_by_default():
    assert load_config().verify.citation_markers.enabled is True


def test_citation_pattern_needs_exactly_one_group():
    with pytest.raises(Exception, match="capture group"):
        Config(**deep_merge(_base_dict(), {"verify": {"citation_markers": {"pattern": r"\[.+\]"}}}))


def test_citation_pattern_must_compile():
    with pytest.raises(Exception, match="valid regex"):
        Config(**deep_merge(_base_dict(), {"verify": {"citation_markers": {"pattern": "[("}}}))


def test_default_citation_pattern_extracts_passage_ids():
    import re

    cfg = load_config()
    pattern = re.compile(cfg.verify.citation_markers.pattern)
    answer = "It held X [9437695_0] and Y [12]. Under [t]he rule, the [employee] may appeal."
    assert pattern.findall(answer) == ["9437695_0", "12"]
