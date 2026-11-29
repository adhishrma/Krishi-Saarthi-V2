import pytest

from krishi.chunking import chunk_pages, clean, split_text


def test_clean_rejoins_hyphenated_words():
    assert clean("ferti-\nlizer  dose") == "fertilizer dose"


def test_empty_text_gives_no_chunks():
    assert split_text("   \n\n ") == []


def test_chunks_respect_size():
    text = "Apply urea in two splits. " * 200
    chunks = split_text(text, size=300, overlap=50)
    assert len(chunks) > 1
    assert all(len(c) <= 300 for c in chunks)


def test_overlap_carries_context():
    text = " ".join(f"Sentence number {i}." for i in range(100))
    chunks = split_text(text, size=200, overlap=60)
    assert chunks[0][-30:] in chunks[1]


def test_hindi_danda_splits():
    text = "गेहूं की बुवाई नवंबर में करें। " * 60
    chunks = split_text(text, size=200, overlap=40)
    assert len(chunks) > 1


def test_long_unit_hard_split():
    chunks = split_text("x" * 1000, size=300, overlap=50)
    assert all(len(c) <= 300 for c in chunks)


def test_pages_numbered_from_one():
    chunks = chunk_pages(["page one text.", "page two text."], source="a.pdf")
    assert [c.page for c in chunks] == [1, 2]
    assert chunks[0].source == "a.pdf"


def test_bad_overlap_rejected():
    with pytest.raises(ValueError):
        split_text("abc", size=100, overlap=100)
