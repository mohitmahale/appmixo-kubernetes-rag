
import hashlib
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urldefrag, urlsplit
from urllib.robotparser import RobotFileParser

import requests


# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]
URLS_FILE = BASE_DIR / "data" / "urls.txt"
OUTPUT_DIR = BASE_DIR / "data" / "scraped"
MANIFEST_FILE = OUTPUT_DIR / "scrape_manifest.json"

# Scraper settings
USER_AGENT = "AppMixoKubernetesRAGBot"
REQUEST_TIMEOUT = 20
REQUEST_DELAY = 1  # Seconds between requests to the same domain


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)

logger = logging.getLogger(__name__)


class DocumentationScraper:

    def __init__(self):
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": USER_AGENT
        })

        self.robots_cache = {}
        self.last_request_time = {}

        self.manifest = self.load_manifest()

    def load_manifest(self):
        """Load previous scraping records."""

        if MANIFEST_FILE.exists():
            try:
                with open(MANIFEST_FILE, "r", encoding="utf-8") as file:
                    return json.load(file)
            except (json.JSONDecodeError, OSError):
                logger.warning("Could not read manifest. Starting a new one.")

        return {}

    def save_manifest(self):
        """Save scraping records."""

        with open(MANIFEST_FILE, "w", encoding="utf-8") as file:
            json.dump(self.manifest, file, indent=4)

    def read_urls(self):
        """Read URLs and remove duplicates and fragments."""

        if not URLS_FILE.exists():
            raise FileNotFoundError(f"URL file not found: {URLS_FILE}")

        unique_urls = []
        seen_urls = set()

        with open(URLS_FILE, "r", encoding="utf-8") as file:
            for line in file:
                url = line.strip()

                if not url or url.startswith("#"):
                    continue

                # Remove fragments such as #defining-a-service
                normalized_url = urldefrag(url)[0].rstrip("/")

                if not normalized_url.startswith(("http://", "https://")):
                    logger.warning("Invalid URL skipped: %s", url)
                    continue

                if normalized_url in seen_urls:
                    logger.info("Duplicate URL skipped: %s", url)
                    continue

                seen_urls.add(normalized_url)
                unique_urls.append(normalized_url)

        return unique_urls

    def wait_for_rate_limit(self, domain):
        """Wait before making another request to the same domain."""

        last_time = self.last_request_time.get(domain)

        if last_time is not None:
            elapsed = time.monotonic() - last_time
            remaining = REQUEST_DELAY - elapsed

            if remaining > 0:
                time.sleep(remaining)

        self.last_request_time[domain] = time.monotonic()

    def check_robots(self, url):
        """Check whether our scraper is allowed to access a URL."""

        parsed_url = urlsplit(url)
        domain = f"{parsed_url.scheme}://{parsed_url.netloc}"

        if domain not in self.robots_cache:
            robots_url = f"{domain}/robots.txt"
            parser = RobotFileParser()
            parser.set_url(robots_url)

            try:
                self.wait_for_rate_limit(domain)

                response = self.session.get(
                    robots_url,
                    timeout=REQUEST_TIMEOUT
                )

                if response.status_code == 404:
                    # No robots.txt file: no crawler rules were provided.
                    parser.parse([])
                elif response.status_code == 200:
                    parser.parse(response.text.splitlines())
                else:
                    logger.warning(
                        "Could not check robots.txt (%s). Skipping domain.",
                        response.status_code
                    )
                    self.robots_cache[domain] = None
                    return False

                self.robots_cache[domain] = parser

            except requests.RequestException as error:
                logger.warning("Robots check failed for %s: %s", domain, error)
                self.robots_cache[domain] = None
                return False

        parser = self.robots_cache[domain]

        if parser is None:
            return False

        return parser.can_fetch(USER_AGENT, url)

    def scrape_page(self, url):
        """Download and cache one documentation page."""

        url_hash = hashlib.sha256(url.encode("utf-8")).hexdigest()
        output_file = OUTPUT_DIR / f"{url_hash}.html"

        # Do not download a page that is already cached.
        if output_file.exists():
            logger.info("Already scraped. Using cache: %s", url)
            return "cached"

        # Respect robots.txt.
        if not self.check_robots(url):
            logger.warning("Blocked by robots.txt or robots check failed: %s", url)
            return "skipped"

        domain = urlsplit(url).netloc

        try:
            self.wait_for_rate_limit(domain)

            response = self.session.get(
                url,
                timeout=REQUEST_TIMEOUT
            )
            response.raise_for_status()

            # Save the original HTML.
            output_file.write_text(
                response.text,
                encoding="utf-8"
            )

            self.manifest[url] = {
                "url": url,
                "file": output_file.name,
                "status": "success",
                "status_code": response.status_code,
                "scraped_at": datetime.now(timezone.utc).isoformat()
            }

            self.save_manifest()

            logger.info("Successfully scraped: %s", url)
            return "success"

        except requests.RequestException as error:
            logger.error("Failed to scrape %s: %s", url, error)

            self.manifest[url] = {
                "url": url,
                "status": "failed",
                "error": str(error),
                "scraped_at": datetime.now(timezone.utc).isoformat()
            }

            self.save_manifest()
            return "failed"

    def run(self):
        """Scrape all URLs from the input file."""

        urls = self.read_urls()

        logger.info("Found %d unique URLs.", len(urls))

        results = {
            "success": 0,
            "cached": 0,
            "skipped": 0,
            "failed": 0
        }

        for url in urls:
            result = self.scrape_page(url)
            results[result] += 1

        self.save_manifest()

        logger.info("Scraping completed.")
        logger.info("Results: %s", results)


if __name__ == "__main__":
    scraper = DocumentationScraper()
    scraper.run()
