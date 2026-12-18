from backend.app.services.subtitle_pipeline import split_word_timestamps, validate_subtitles


def test_split_word_timestamps_uses_pause_and_sentence_punctuation():
    words = [
        {"word": "你好", "start": 0.0, "end": 0.3},
        {"word": "世界。", "start": 0.35, "end": 0.7},
        {"word": "下一句", "start": 1.6, "end": 2.0},
    ]
    records = split_word_timestamps(words)
    assert [record["text"] for record in records] == ["你好世界。", "下一句"]
    assert validate_subtitles(records) == []


def test_split_word_timestamps_limits_long_lines():
    words = [{"word": str(index), "start": index * 0.1, "end": index * 0.1 + 0.05} for index in range(25)]
    records = split_word_timestamps(words, max_chars=10)
    assert len(records) >= 3
    assert all(len(record["text"]) <= 10 for record in records)
