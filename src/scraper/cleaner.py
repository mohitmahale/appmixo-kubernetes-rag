
import json
import logging
from pathlib import Path

from bs4 import BeautifulSoup, NavigableString, Tag


BASE_DIR = Path(__file__).resolve().parents[2]
SCRAPED_DIR = BASE_DIR / "data" / "scraped"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MANIFEST_FILE = SCRAPED_DIR / "scrape_manifest.json"

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
logger = logging.getLogger(__name__)


def html_to_markdown(element):
    """Convert documentation HTML into Markdown."""

    if isinstance(element, NavigableString):
        return str(element)

    if not isinstance(element, Tag):
        return ""

    tag = element.name
    content = "".join(html_to_markdown(child) for child in element.children)

    if tag in ["script", "style", "nav", "button"]:
        return ""

    if tag in ["h1", "h2", "h3", "h4", "h5", "h6"]:
        level = int(tag[1])
        return f"\n{'#' * level} {content.strip()}\n\n"

    if tag == "p":
        return f"\n{content.strip()}\n\n"

    if tag == "br":
        return "\n"

    if tag in ["strong", "b"]:
        return f"**{content.strip()}**"

    if tag in ["em", "i"]:
        return f"*{content.strip()}*"

    if tag == "code":
        return f"`{content.strip()}`"

    if tag == "pre":
        code = element.get_text()
        return f"\n```\n{code.rstrip()}\n```\n\n"

    if tag == "a":
        href = element.get("href")
        text = content.strip()

        if href:
            return f"[{text}]({href})"

        return text

    if tag == "li":
        parent = element.parent

        if parent and parent.name == "ol":
            items = parent.find_all("li", recursive=False)
            number = items.index(element) + 1
            return f"{number}. {content.strip()}\n"

        return f"- {content.strip()}\n"

    if tag in ["ul", "ol"]:
        return f"\n{content}\n"

    if tag == "blockquote":
        lines = content.strip().splitlines()
        return "\n" + "\n".join(f"> {line}" for line in lines) + "\n\n"

    if tag == "table":
        rows = []

        for tr in element.find_all("tr"):
            cells = [
                cell.get_text(" ", strip=True)
                for cell in tr.find_all(["th", "td"], recursive=False)
            ]

            if cells:
                rows.append(cells)

        if not rows:
            return ""

        column_count = max(len(row) for row in rows)
        rows = [row + [""] * (column_count - len(row)) for row in rows]

        markdown = "| " + " | ".join(rows[0]) + " |\n"
        markdown += "| " + " | ".join(["---"] * column_count) + " |\n"

        for row in rows[1:]:
            markdown += "| " + " | ".join(row) + " |\n"

        return "\n" + markdown + "\n"

    if tag in ["div", "section", "article", "main"]:
        return content

    return content


def clean_page(html_path, url):
    """Extract and clean the main documentation content."""

    html = html_path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "lxml")

    # Find the main documentation section.
    main_content = soup.select_one("main .td-content")

    if main_content is None:
        main_content = soup.find("main")

    if main_content is None:
        logger.warning("Main documentation content not found: %s", url)
        return None

    # Remove navigation and non-documentation elements.
    for element in main_content.select(
        "nav, aside, script, style, button, "
        ".td-toc, .td-page-meta, .feedback"
    ):
        element.decompose()

    title = soup.title.get_text(strip=True) if soup.title else url

    content = html_to_markdown(main_content).strip()

    if not content:
        logger.warning("No content extracted: %s", url)
        return None

    return {
        "source_url": url,
        "title": title,
        "content": content
    }


def run_cleaner():
    """Clean all successfully scraped pages."""

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if not MANIFEST_FILE.exists():
        logger.error("Scraping manifest not found. Run the scraper first.")
        return

    with open(MANIFEST_FILE, "r", encoding="utf-8") as file:
        manifest = json.load(file)

    cleaned_count = 0

    for url, details in manifest.items():

        if details.get("status") != "success":
            continue

        html_file = SCRAPED_DIR / details["file"]

        if not html_file.exists():
            logger.warning("Scraped file not found: %s", html_file)
            continue

        try:
            document = clean_page(html_file, url)

            if document is None:
                continue

            output_file = PROCESSED_DIR / f"{html_file.stem}.json"

            with open(output_file, "w", encoding="utf-8") as file:
                json.dump(document, file, indent=4, ensure_ascii=False)

            cleaned_count += 1
            logger.info("Cleaned: %s", url)

        except Exception as error:
            logger.error("Cleaning failed for %s: %s", url, error)

    logger.info("Cleaning completed. Pages processed: %d", cleaned_count)


if __name__ == "__main__":
    run_cleaner()
