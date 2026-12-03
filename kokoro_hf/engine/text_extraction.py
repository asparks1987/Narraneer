"""Extract ebook text and split multi-speaker scripts into renderable chunks."""
import os
import posixpath
import re
from typing import NamedTuple, Optional
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree
from zipfile import ZipFile

import pypdf
from bs4 import BeautifulSoup

# Same tag syntax `TextExtractionMixin.parse_multispeaker_text` matches -
# duplicated here deliberately rather than shared/refactored out of that
# method, so `find_character_fx_spans` below can never accidentally change
# what conversion.py/jit.py (parse_multispeaker_text's only callers) see.
_SPEAKER_FX_TAG_PATTERN = r"\[([^\]\n]{1,100})\]:\s*"
# `[pause:1.5]`: silence before the next clip. Auto-split leaves the marker
# untagged and gives the next clip `gap_before_s`; the whole-document path
# strips it so it's never spoken. Not a speaker tag (no trailing colon).
PAUSE_MARKER_PATTERN = r"\[pause:(\d+(?:\.\d+)?)\]"
_MARKUP = re.compile(f"{_SPEAKER_FX_TAG_PATTERN}|{PAUSE_MARKER_PATTERN}")


def suggest_include_section(title: str, text: str) -> bool:
    """Suggest excluding common navigation and front/back matter sections."""
    value = f"{title} {text[:500]}".casefold()
    excluded = ("table of contents", "contents", "navigation", "copyright", "also by",
                "preview", "sample chapter", "endnotes", "notes", "acknowledgments")
    return not any(term in value for term in excluded)


def strip_markup(text: str, with_origin: bool = False):
    """`text` without its `[Name]:`/`[Name:FX]:` tags and `[pause:x]`
    markers: what a clip speaks (grill TE11). A clip made from a tagged line
    covers its tag, so every clip path (generation, the dirty check, the
    segmenter, subtitles) reads its text through this first. A marker goes
    away entirely when whitespace already sits on either side of it, else it
    becomes one space so the words around it stay apart.

    `with_origin=True` returns `(text, origin)`: per character of the result,
    `(orig_start, orig_end, rid)`, the shape `lexicon.apply_lexicon` takes as
    `origin` to chain its spans onto these (`lexicon.spoken`)."""
    if "[" not in text:
        return (text, [(i, i + 1, None) for i in range(len(text))]) if with_origin else text
    parts, origin, last = [], [], 0
    for index, match in enumerate(_MARKUP.finditer(text)):
        start, end = match.span()
        parts.append(text[last:start])
        if with_origin:
            origin.extend((i, i + 1, None) for i in range(last, start))
        before = text[start - 1] if start else " "
        after = text[end] if end < len(text) else " "
        if not (before.isspace() or after.isspace()):
            parts.append(" ")
            if with_origin:
                origin.append((start, end, ("markup", index)))
        last = end
    parts.append(text[last:])
    stripped = "".join(parts)
    if not with_origin:
        return stripped
    origin.extend((i, i + 1, None) for i in range(last, len(text)))
    return stripped, origin


class InlineTagSpan(NamedTuple):
    """One `[Name]:`/`[Name:FX]:`-tagged run, with real (unstripped) offsets
    into the original text - unlike `parse_multispeaker_text`'s tuples,
    which discard offsets and strip/filter the segment text. Used by the
    Qt transcript editor's syntax highlighter (kokoro_hf/qt/transcript_editor.py),
    which needs exact `QTextDocument` character positions, not cleaned-up text.
    """

    start: int
    end: int
    speaker_name: str
    fx_name: Optional[str]


def find_character_fx_spans(text: str) -> list:
    """Offset-preserving sibling of `TextExtractionMixin.parse_multispeaker_text`
    for `[Name]:`/`[Name:FX]:` tags. Returns `[]` for tagless text (not
    `parse_multispeaker_text`'s `[(None, None, text)]` sentinel - a
    highlighter has nothing to paint when there's no tag at all). Each
    `InlineTagSpan` covers from its tag's own start through the character
    just before the next tag (or end of text) - the whole `[Name]: spoken
    text` run, unstripped, so it maps 1:1 onto document character positions.

    Module-level rather than a `TextExtractionMixin` method: this is a pure
    text-in/data-out utility with no need for a live engine instance.
    """
    matches = list(re.finditer(_SPEAKER_FX_TAG_PATTERN, text))
    spans = []
    for i, match in enumerate(matches):
        raw_name = match.group(1)
        speaker_name, fx_name = raw_name, None
        if ":" in raw_name:
            parts = raw_name.split(":", 1)
            speaker_name = parts[0].strip()
            fx_name = parts[1].strip()

        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        spans.append(InlineTagSpan(start=match.start(), end=end, speaker_name=speaker_name, fx_name=fx_name))
    return spans


def _epub_path(directory, href):
    url = urlsplit(href)
    if url.scheme or url.netloc:
        return None
    path = posixpath.normpath(posixpath.join(directory, unquote(url.path)))
    if path.startswith(("/", "../")) or path in (".", ".."):
        return None
    return path


def _epub_sections(fpath: str) -> list:
    """Extract eligible documents in EPUB spine order, then other manifest text."""
    sections = []
    with ZipFile(fpath) as book:
        def read(name):
            member = book.getinfo(name)
            if member.file_size > 32 * 1024 * 1024:
                raise ValueError(f"EPUB document is too large ({name}).")
            return book.read(member)

        container = ElementTree.fromstring(read("META-INF/container.xml"))
        rootfile = container.find(".//{*}rootfile")
        package_path = _epub_path("", rootfile.get("full-path", "")) if rootfile is not None else None
        if not package_path:
            raise ValueError("The EPUB is missing its package manifest.")
        package = ElementTree.fromstring(read(package_path))
        directory = posixpath.dirname(package_path)
        documents = {}
        for item in package.findall("./{*}manifest/{*}item"):
            if item.get("media-type") not in ("application/xhtml+xml", "text/html"):
                continue
            if "nav" in item.get("properties", "").split():
                continue
            path = _epub_path(directory, item.get("href", ""))
            if path and item.get("id"):
                documents[item.get("id")] = path
        order = [item.get("idref") for item in package.findall("./{*}spine/{*}itemref")]
        for item_id in dict.fromkeys([*order, *documents]):
            path = documents.get(item_id)
            if path is None:
                continue
            soup = BeautifulSoup(read(path), "html.parser")
            body = soup.body or soup
            for element in body.find_all(["script", "style"]):
                element.decompose()
            heading = body.find(["h1", "h2"])
            text = body.get_text(separator="\n\n", strip=True)
            title = heading.get_text(" ", strip=True) if heading is not None else ""
            if text:
                sections.append((title or f"Chapter {len(sections) + 1}", text))
    return sections


def _pdf_sections(fpath: str) -> list:
    """One `(title, text)` per top-level outline entry, from its page to the
    next entry's; the whole document as one section when there's no
    outline."""
    reader = pypdf.PdfReader(fpath)
    pages = [(page.extract_text() or "") for page in reader.pages]
    starts = []
    try:
        outline = reader.outline or []
    except Exception:
        outline = []
    for entry in outline:
        if isinstance(entry, list):
            continue  # nested entries belong to the chapter above
        try:
            starts.append((str(entry.title).strip(), reader.get_destination_page_number(entry)))
        except Exception:
            continue
    starts = sorted(((t, p) for t, p in starts if 0 <= p < len(pages)), key=lambda item: item[1])
    if not starts:
        text = "\n\n".join(p for p in pages if p).strip()
        return [(os.path.splitext(os.path.basename(fpath))[0], text)] if text else []
    sections = []
    for index, (title, first) in enumerate(starts):
        last = starts[index + 1][1] if index + 1 < len(starts) else len(pages)
        text = "\n\n".join(p for p in pages[first:max(last, first + 1)] if p).strip()
        if text:
            sections.append((title or f"Chapter {index + 1}", text))
    return sections


def extract_sections(fpath: str) -> list:
    """`[(title, text), ...]`: a book split at its chapters (grill NP8, the
    New-from-eBook path that makes one subproject each). EPUB: spine
    documents, titled by their first heading. PDF: the outline's top-level
    page ranges. Anything else, or a PDF without an outline: one section."""
    if not os.path.exists(fpath):
        raise FileNotFoundError("File does not exist.")
    lower = fpath.lower()
    if lower.endswith(".epub"):
        return _epub_sections(fpath)
    if lower.endswith(".pdf"):
        return _pdf_sections(fpath)
    with open(fpath, "r", encoding="utf-8") as f:
        text = f.read().strip()
    return [(os.path.splitext(os.path.basename(fpath))[0], text)] if text else []


def extract_text_from_file(fpath):
    """The text of a .txt, .pdf or .epub file. A module function: it never
    needed an engine (the GUI calls it without one)."""
    if not os.path.exists(fpath):
        raise FileNotFoundError("File does not exist.")

    text_data = ""
    lower_path = fpath.lower()

    if lower_path.endswith(".pdf"):
        reader = pypdf.PdfReader(fpath)
        for page in reader.pages:
            extracted = page.extract_text()
            if extracted:
                text_data += extracted + "\n\n"

    elif lower_path.endswith(".epub"):
        text_data = "\n\n".join(text for _, text in _epub_sections(fpath))
    else:
        # Assume text based
        with open(fpath, "r", encoding="utf-8") as f:
            text_data = f.read()

    return text_data


class TextExtractionMixin:
    def extract_sections(self, fpath):
        return extract_sections(fpath)

    def extract_text_from_file(self, fpath):
        return extract_text_from_file(fpath)

    def parse_multispeaker_text(self, text):
        """
        Parses text for [PresetName]: or [PresetName:FXPresetName]: syntax.
        Returns a list of (speaker_name, fx_name, text_segment)
        """
        # Regex to find [Name]: or [Name:FX]:

        # A `[pause:x]` marker has no clip to carry a gap on this path;
        # drop it so it's never read aloud.
        text = re.sub(PAUSE_MARKER_PATTERN, " ", text)
        pattern = r"\[([^\]\n]{1,100})\]:\s*"
        matches = list(re.finditer(pattern, text))

        if not matches:
            return [(None, None, text)]

        segments = []
        for i in range(len(matches)):
            raw_name = matches[i].group(1)
            speaker_name = raw_name
            fx_name = None

            if ":" in raw_name:
                parts = raw_name.split(":", 1)
                speaker_name = parts[0].strip()
                fx_name = parts[1].strip()

            start = matches[i].end()
            end = matches[i+1].start() if i+1 < len(matches) else len(text)
            segment_text = text[start:end].strip()
            if segment_text:
                segments.append((speaker_name, fx_name, segment_text))

        return segments

    def smart_split(self, text, chunk_size=3000):
        chunks = []
        current_chunk = []
        current_len = 0
        paragraphs = text.split('\n\n')

        for para in paragraphs:
            if len(para) > chunk_size:
                lines = para.split('\n')
                for line in lines:
                    if current_len + len(line) > chunk_size and current_chunk:
                        chunks.append("\n".join(current_chunk))
                        current_chunk = []
                        current_len = 0
                    current_chunk.append(line)
                    current_len += len(line)
            else:
                if current_len + len(para) > chunk_size and current_chunk:
                    chunks.append("\n\n".join(current_chunk))
                    current_chunk = []
                    current_len = 0
                current_chunk.append(para)
                current_len += len(para)

        if current_chunk:
            chunks.append("\n\n".join(current_chunk))
        return [c for c in chunks if c.strip()]
