"""I/O helpers — covers behaviors the orchestrators rely on."""

from __future__ import annotations

import pytest

from radmatch import io


def test_load_texts_reads_txt_files(tmp_path):
    (tmp_path / "b.txt").write_text("Follow-up hepatic mass", encoding="utf-8")
    (tmp_path / "a.txt").write_text("Trauma — r/o pneumothorax", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("", encoding="utf-8")
    (tmp_path / "c.json").write_text("{}", encoding="utf-8")  # ignored — wrong ext
    loaded = io.load_texts(tmp_path)
    assert loaded == {"a": "Trauma — r/o pneumothorax", "b": "Follow-up hepatic mass", "empty": ""}
    assert list(loaded) == ["a", "b", "empty"]


def test_load_texts_without_txt_files_raises(tmp_path):
    with pytest.raises(ValueError, match="No .txt files"):
        io.load_texts(tmp_path)
