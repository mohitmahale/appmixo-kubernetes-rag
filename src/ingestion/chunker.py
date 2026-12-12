import json
import re
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]
PROCESSED_DIR = BASE_DIR / "data" / "processed"

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
MAX_HEADING_LENGTH = 200

HEADING_PATTERN = re.compile(r"^#{1,6}\s+(.+)")


def split_into_blocks(content):
    """Split content while keeping fenced code blocks intact."""

    blocks = re.split(r"(```[\s\S]*?```)", content)

    return [block.strip() for block in blocks if block.strip()]


def extract_heading(paragraph):
    """Return the heading text if the paragraph is a heading, else None.

    Only the first line is used, so a heading can never swallow
    the paragraphs that follow it.
    """

    first_line = paragraph.strip().splitlines()[0].strip()
    match = HEADING_PATTERN.match(first_line)

    if not match:
        return None

    return match.group(1).strip()[:MAX_HEADING_LENGTH]


def chunk_document(document):
    """Create chunks while preserving headings and code blocks."""

    blocks = split_into_blocks(document["content"])

    chunks = []
    current_text = ""
    current_heading = document["title"]   # heading currently in effect
    chunk_heading = current_heading       # heading where the current chunk started

    def save_chunk():
        if current_text.strip():
            chunks.append({
                "text": current_text.strip(),
                "metadata": {
                    "source_url": document["source_url"],
                    "title": document["title"],
                    "section": chunk_heading
                }
            })

    for block in blocks:

        # Keep a complete code block together.
        if block.startswith("```"):

            if len(current_text) + len(block) > CHUNK_SIZE:
                save_chunk()
                current_text = ""

            if not current_text.strip():
                chunk_heading = current_heading

            current_text += "\n" + block + "\n"
            continue

        # Split text blocks into paragraphs.
        paragraphs = re.split(r"\n\s*\n", block)

        for paragraph in paragraphs:
            paragraph = paragraph.strip()

            if not paragraph:
                continue

            # Update the section heading (single line only).
            heading = extract_heading(paragraph)

            if heading:
                current_heading = heading

            if len(current_text) + len(paragraph) > CHUNK_SIZE:
                save_chunk()

                overlap = current_text[-CHUNK_OVERLAP:]
                current_text = overlap + "\n\n" + paragraph
                chunk_heading = current_heading

            else:
                if not current_text.strip():
                    chunk_heading = current_heading

                current_text += "\n\n" + paragraph

    save_chunk()

    return chunks


def run_chunker():
    """Process all cleaned documents and save their chunks."""

    all_chunks = []

    for file_path in PROCESSED_DIR.glob("*.json"):

        if file_path.name == "chunks.json":
            continue

        with open(file_path, "r", encoding="utf-8") as file:
            document = json.load(file)

        chunks = chunk_document(document)
        all_chunks.extend(chunks)

        print(f"Processed {file_path.name}: {len(chunks)} chunks")

    output_file = PROCESSED_DIR / "chunks.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(all_chunks, file, indent=4, ensure_ascii=False)

    print(f"\nTotal chunks created: {len(all_chunks)}")
    print(f"Saved to: {output_file}")


if __name__ == "__main__":
    run_chunker()