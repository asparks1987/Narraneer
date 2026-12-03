from kokoro_hf.engine.manuscript_cleanup import cleanup_text
from kokoro_hf.engine.text_extraction import suggest_include_section


def test_common_navigation_and_front_matter_are_suggested_off():
    assert suggest_include_section("Chapter 1", "The story begins.")
    assert not suggest_include_section("Table of Contents", "Chapter 1 ...")
    assert not suggest_include_section("Sample Chapter", "A preview of the book.")


def test_manuscript_cleanup_repairs_hyphenation_and_line_wraps():
    cleaned, changes = cleanup_text("inter-\nnational\nnext sentence.", line_wraps=True)
    assert cleaned == "international next sentence."
    assert changes == 2


def test_manuscript_cleanup_removes_repeated_short_headers():
    cleaned, changes = cleanup_text("TITLE\nOnce upon a time.\nTITLE", line_wraps=False)
    assert cleaned == "Once upon a time."
    assert changes == 2
