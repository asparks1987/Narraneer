from kokoro_hf.daw.spoken_verification import verify_clip_text, verify_spoken_text


def test_verification_ignores_case_and_punctuation():
    result = verify_spoken_text("Hello, brave world!", "hello brave world")
    assert result.ok
    assert result.score == 1.0


def test_verification_reports_missing_and_extra_words():
    result = verify_spoken_text("The red fox jumps", "The fox jumps jumps")
    assert "red" in result.missing
    assert "jumps" in result.extra
    assert not result.ok


def test_verification_uses_lexicon_resolved_text():
    result = verify_clip_text("Read Dr. Smith", {"lexicon": {"Dr.": "doctor"}}, "Read doctor Smith")
    assert result.ok
