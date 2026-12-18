"""The documentation must quote the committed results and must not contain broken links."""

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", ROOT / "CONTRIBUTING.md", *sorted((ROOT / "docs").glob("*.md"))]
GITHUB = ROOT / ".github"
TEMPLATES = [*sorted((GITHUB / "ISSUE_TEMPLATE").glob("*.yml")), GITHUB / "PULL_REQUEST_TEMPLATE.md"]
CITATION = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
REPOSITORY = re.search(r'^repository-code: "([^"]+)"', CITATION, re.M).group(1)
HEADLINE = [("coatnet", "coatnet_0"), ("multiseed", "no_mix"), ("multiseed", "focusmix_stain")]
MARKDOWN_LINK = re.compile(r"\]\(([^)\s]+)\)")
HTML_SOURCE = re.compile(r'(?:src|srcset)="([^"]+)"')
CODE_BLOCK = re.compile(r"```.*?```", re.S)


def slug(heading: str) -> str:
    """GitHub's anchor for a heading."""
    return re.sub(r"[^\w\- ]", "", heading.strip().lower().replace("`", "")).replace(" ", "-")


def anchors(path: Path) -> set[str]:
    """Anchors of all headings in a Markdown file, ignoring code blocks."""
    text = CODE_BLOCK.sub("", path.read_text(encoding="utf-8"))
    return {slug(m.group(1)) for m in re.finditer(r"^#{1,6} (.+)$", text, re.M)}


@pytest.mark.parametrize("page", [ROOT / "README.md", ROOT / "docs" / "RESULTS.md"], ids=lambda p: p.name)
@pytest.mark.parametrize(("folder", "exp"), HEADLINE)
def test_headline_rows_quote_the_aggregate_files(page: Path, folder: str, exp: str) -> None:
    """Macro-F1 as mean and standard deviation, exactly as the tables print them."""
    agg = json.loads((ROOT / "results" / folder / "aggregate.json").read_text(encoding="utf-8"))[exp]["cnmc_no_norm"]
    quoted = f"{agg['f1_macro_mean']:.4f}&nbsp;±&nbsp;{agg['f1_macro_std']:.3f}"
    assert quoted in page.read_text(encoding="utf-8")


def test_banner_description_quotes_the_means() -> None:
    """The text alternative of the README banner carries the three means that the banner draws."""
    alt = re.search(r'<img [^>]*alt="([^"]+)"', (ROOT / "README.md").read_text(encoding="utf-8")).group(1)
    for folder, exp in HEADLINE:
        agg = json.loads((ROOT / "results" / folder / "aggregate.json").read_text(encoding="utf-8"))[exp]
        assert f"{agg['cnmc_no_norm']['f1_macro_mean']:.4f}" in alt


@pytest.mark.parametrize("template", TEMPLATES, ids=lambda p: p.name)
def test_template_links_are_absolute_and_point_to_existing_files(template: Path) -> None:
    """Relative links in issue forms did not resolve on GitHub, so the templates link by absolute URL."""
    targets = MARKDOWN_LINK.findall(template.read_text(encoding="utf-8"))
    blob = f"{REPOSITORY}/blob/main/"
    relative = [t for t in targets if not t.startswith(("https://", "http://", "#"))]
    files = [t.removeprefix(blob).partition("#")[0] for t in targets if t.startswith(blob)]
    assert not relative
    assert all((ROOT / name).exists() for name in files)


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_links_and_anchors_resolve(page: Path) -> None:
    """Every relative link points to an existing file, and every anchor to an existing heading."""
    text = page.read_text(encoding="utf-8")
    targets = MARKDOWN_LINK.findall(CODE_BLOCK.sub("", text)) + HTML_SOURCE.findall(text)
    broken = []
    for target in targets:
        if target.startswith(("http://", "https://", "mailto:")):
            continue
        name, _, fragment = target.partition("#")
        destination = (page.parent / name).resolve() if name else page
        if not destination.exists() or (fragment and fragment not in anchors(destination)):
            broken.append(target)
    assert not broken