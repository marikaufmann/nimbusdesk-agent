import pytest

from app.knowledge.chunking import chunk_text


def test_short_text_is_one_chunk():
    text = "Максимальный размер файла — 1024 МиБ. Граница включается."
    chunks = chunk_text(text, 700, 100)
    assert len(chunks) == 1 and chunks[0].char_start == 0
    assert text[chunks[0].char_start:chunks[0].char_end].strip() == chunks[0].text


def test_long_text_splits_with_overlap_and_links_back_to_source():
    text = " ".join(f"Предложение номер {i} про лимиты." for i in range(40))
    chunks = chunk_text(text, 200, 60)
    assert len(chunks) > 3
    for c in chunks:
        assert len(c.text) <= 200
        assert text[c.char_start:c.char_end].strip() == c.text
    for a, b in zip(chunks, chunks[1:]):
        assert b.char_start > a.char_start
        assert b.char_start < a.char_end
    assert chunks[-1].char_end >= len(text.rstrip())


def test_single_long_sentence_is_kept_whole():
    text = "слово " * 300
    chunks = chunk_text(text, 100, 10)
    assert "".join(c.text for c in chunks).replace(" ", "") == text.replace(" ", "")


def test_empty_and_bad_params():
    assert chunk_text("   ") == []
    with pytest.raises(ValueError):
        chunk_text("текст", 100, 100)
