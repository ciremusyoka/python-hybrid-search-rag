from constants import REMOVE_SECTIONS
from langchain_core.documents import Document
import re

def clean_document(doc: Document) -> Document:
    """
    Clean a raw document at the document level before chunking.
    Removes reference sections, citation markers, URLs, and other noise.
    """
    text = doc.page_content

    # 1. Remove everything after known low-value sections
    #    Matches lines like "== References ==" or "References\n" at various heading levels
    section_pattern = "|".join(re.escape(s) for s in REMOVE_SECTIONS)
    pattern = rf"(?m)^(?:=+\s*)?(?:{section_pattern})(?:\s*=+)?\s*$"
    match = re.search(pattern, text)
    if match:
        text = text[:match.start()].rstrip()

    # 2. Remove inline citation markers like [42], [1][2], [note 3]
    text = re.sub(r"\[\d+\]", "", text)
    text = re.sub(r"\[note\s*\d+\]", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\[citation needed\]", "", text, flags=re.IGNORECASE)

    # 3. Remove standalone URLs (full lines that are just URLs)
    text = re.sub(r"(?m)^\s*https?://\S+\s*$", "", text)

    # 4. Remove inline URLs but keep surrounding text
    #    e.g., "announced (https://example.com/long/path) that..." -> "announced that..."
    text = re.sub(r"\(https?://\S+\)", "", text)

    # 5. Remove common Wikipedia artifacts
    #    "Archived from the original on ...", "Retrieved ...", etc.
    text = re.sub(
        r"Archived\s*\(https?://\S+\)\s*from the original\s*(\(https?://\S+\))?\s*on\s*[A-Za-z]+\s*\d{1,2},?\s*\d{4}\.?",
        "",
        text,
    )
    text = re.sub(r"Retrieved\s+[A-Za-z]+\s+\d{1,2},?\s+\d{4}\.?", "", text)

    # 6. Clean up excessive whitespace left by removals
    text = re.sub(r"\n{3,}", "\n\n", text)  # collapse 3+ newlines to 2
    text = re.sub(r"[ \t]+", " ", text)       # collapse multiple spaces/tabs
    text = text.strip()

    doc.page_content = text
    
    return doc