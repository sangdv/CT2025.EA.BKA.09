import pytest
from viet_speech.text_stream import TextSegmenter, segment_text


def test_incremental_split_and_flush():
    model = TextSegmenter()
    assert model.feed('Xin') == []
    assert model.feed(' chào. Hôm nay') == ['Xin chào.']
    assert model.feed(' rất đẹp!') == ['Hôm nay rất đẹp!']
    assert model.flush() == []


def test_unpunctuated_text_is_bounded_without_losing_text():
    text = ' '.join(['tiếng'] * 85)
    pieces = segment_text(text, max_chars=40)
    assert all(len(chunk) <= 40 for chunk in pieces)
    assert ' '.join(pieces) == text


def test_reset_and_invalid_length():
    s = TextSegmenter()
    s.feed('văn bản dở')
    s.reset()
    assert s.flush() == []
    with pytest.raises(ValueError):
        TextSegmenter(10)
