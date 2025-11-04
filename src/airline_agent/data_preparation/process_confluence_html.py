import json
import pathlib
import shutil
import subprocess

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from tqdm.auto import tqdm

from airline_agent.types.knowledge_base import KBArticle, Metadata


def main() -> None:
    load_dotenv()

    project_root = pathlib.Path(__file__).resolve().parents[3]
    html_dir = project_root / "data_html"
    output_path = project_root / "data" / "kb.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # bail out early with a good error message if the user doesn't have Pandoc
    if not shutil.which("pandoc"):
        msg = "Pandoc must be installed to run this script"
        raise FileNotFoundError(msg)

    # Find all HTML files in data_html directory
    html_files = list(html_dir.glob("*.html"))
    if not html_files:
        msg = f"No HTML files found in {html_dir}"
        raise FileNotFoundError(msg)

    entries: list[KBArticle] = [
        process_html_file(html_file) for html_file in tqdm(html_files, desc="processing HTML files")
    ]

    with output_path.open("w") as f:
        json.dump([entry.model_dump() for entry in entries], f, indent=2)

    print(f"\nProcessed {len(entries)} HTML files")
    print(f"Output written to: {output_path}")


def process_html_file(html_path: pathlib.Path) -> KBArticle:
    """Process a Confluence HTML export file and convert it to a KBArticle."""
    with html_path.open("r", encoding="utf-8") as f:
        html = f.read()

    soup = BeautifulSoup(html, "html5lib")

    # Extract title - try multiple methods
    title = None
    
    # Method 1: Try to get title from meta tag or page title
    title_elem = soup.select_one("meta[name='ajs-page-title']")
    if title_elem:
        title = title_elem.get("content", "").strip()
    
    # Method 2: Try HTML title tag
    if not title:
        title_elem = soup.select_one("title")
        if title_elem:
            title = title_elem.text.strip()
            # Remove common suffixes from saved HTML
            title = title.replace(" - Comparative Analytics - Confluence", "")
            title = title.replace(" - Confluence", "")
    
    # Method 3: Try first h1 in main content
    if not title:
        main_content = soup.select_one("#main-content")
        if main_content:
            h1_elem = main_content.select_one("h1")
            if h1_elem:
                title = h1_text = h1_elem.text.strip()
    
    # Fallback: use filename
    if not title:
        title = html_path.stem.replace("_", " ").replace("-", " ")

    # Extract main content
    main_content = soup.select_one("#main-content")
    if not main_content:
        msg = f"main-content not found in {html_path}"
        raise ValueError(msg)

    # Get the wiki-content div if it exists, otherwise use main-content
    wiki_content = main_content.select_one(".wiki-content")
    body = wiki_content if wiki_content else main_content

    # Convert HTML to Markdown using Pandoc
    proc = subprocess.run(
        ["pandoc", "-f", "html", "-t", "gfm-raw_html", "--wrap=none"],  # noqa: S607
        input=str(body),
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
    )
    body_content = proc.stdout.strip()

    # Combine title and content
    content = f"# {title}\n\n{body_content}".strip()

    # Generate a path based on filename (sanitized)
    # Use filename as path, replace spaces and special chars with hyphens
    path = f"/{html_path.stem.replace(' ', '-').lower()}"
    
    # Clean up the path
    path = path.replace("--", "-").replace("_", "-")

    return KBArticle(path=path, metadata=Metadata(title=title), content=content)


if __name__ == "__main__":
    main()

