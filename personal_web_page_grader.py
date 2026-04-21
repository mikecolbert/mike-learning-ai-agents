"""
HTML5 & CSS3 Personal Web Page Grader
BAIS 3300 | Digital Product Management

Checks a student's submitted Azure URL and GitHub repository URL against
the assignment requirements, then generates a structured report.

Usage:
    pip install groq requests beautifulsoup4
    export GROQ_API_KEY=your_key_here

    python html_css_grader.py
    # or
    python html_css_grader.py https://your-site.azurestaticapps.net https://github.com/you/repo
"""

import json
import re
import sys

import requests
from bs4 import BeautifulSoup
from groq import Groq


# ─────────────────────────────────────────────────────────────────
# PAGE FETCHER
# ─────────────────────────────────────────────────────────────────

def fetch_html(url: str) -> dict:
    try:
        headers = {"User-Agent": "Mozilla/5.0 (BAIS3300Grader/1.0)"}
        resp = requests.get(url, headers=headers, timeout=10)
        return {"ok": True, "status": resp.status_code, "html": resp.text, "url": resp.url}
    except Exception as e:
        return {"ok": False, "error": str(e), "url": url}


# ─────────────────────────────────────────────────────────────────
# HTML CHECKERS  (all work on parsed HTML, never send HTML to LLM)
# ─────────────────────────────────────────────────────────────────

def check_structure(html: str, base_url: str) -> dict:
    """File structure signals we can infer from the live page."""
    soup = BeautifulSoup(html, "html.parser")
    css_links = [l.get("href", "") for l in soup.find_all("link", rel="stylesheet")]
    # Check if the stylesheet path matches the required style/stylesheet.css pattern
    stylesheet_path_ok = any(
        "style/stylesheet.css" in href or "stylesheet.css" in href
        for href in css_links
    )
    return {
        "css_links_found": css_links,
        "stylesheet_path_ok": stylesheet_path_ok,
    }


def check_navigation(html: str, other_page: str) -> dict:
    """Check for internal nav links between index.html and schedule.html."""
    soup = BeautifulSoup(html, "html.parser")
    all_hrefs = [a.get("href", "") for a in soup.find_all("a", href=True)]
    has_link_to_other = any(other_page in href for href in all_hrefs)
    return {
        "all_internal_links": [h for h in all_hrefs if not h.startswith("http")][:10],
        "has_link_to_other_page": has_link_to_other,
    }


def check_external_links(html: str, site_domain: str) -> dict:
    """Check for at least one external link (not pointing back to own site)."""
    soup = BeautifulSoup(html, "html.parser")
    external = [
        a.get("href", "")
        for a in soup.find_all("a", href=True)
        if a.get("href", "").startswith("http") and site_domain not in a.get("href", "")
    ]
    return {
        "external_links": external,
        "has_external_link": len(external) > 0,
        "external_link_count": len(external),
    }


def check_photos(html: str) -> dict:
    """Check for images and alt text."""
    soup = BeautifulSoup(html, "html.parser")
    imgs = soup.find_all("img")
    with_alt = [i for i in imgs if i.get("alt", "").strip()]
    without_alt = [i.get("src", "unknown")[:80] for i in imgs if not i.get("alt", "").strip()]
    return {
        "total_images": len(imgs),
        "images_with_alt": len(with_alt),
        "images_missing_alt_src": without_alt,
        "alt_text_ok": len(without_alt) == 0 and len(imgs) > 0,
    }


def check_headings(html: str) -> dict:
    """Check for multiple heading levels and single H1."""
    soup = BeautifulSoup(html, "html.parser")
    found = {}
    for level in ["h1","h2","h3","h4","h5","h6"]:
        tags = soup.find_all(level)
        if tags:
            found[level] = [t.get_text(strip=True)[:60] for t in tags]
    levels_used = list(found.keys())
    return {
        "heading_levels_used": levels_used,
        "multiple_heading_sizes": len(levels_used) >= 2,
        "h1_count": len(found.get("h1", [])),
        "h1_ok": len(found.get("h1", [])) == 1,
        "headings_preview": {k: v[:3] for k, v in found.items()},
    }


def check_lists(html: str) -> dict:
    """Check for at least one HTML list."""
    soup = BeautifulSoup(html, "html.parser")
    ul = soup.find_all("ul")
    ol = soup.find_all("ol")
    return {
        "ul_count": len(ul),
        "ol_count": len(ol),
        "has_list": len(ul) + len(ol) > 0,
        "list_types_found": (["ul"] if ul else []) + (["ol"] if ol else []),
    }


def check_table(html: str) -> dict:
    """Check for HTML table presence."""
    soup = BeautifulSoup(html, "html.parser")
    tables = soup.find_all("table")
    return {
        "table_count": len(tables),
        "has_table": len(tables) > 0,
        "table_rows": [len(t.find_all("tr")) for t in tables],
        "table_headers": [len(t.find_all("th")) for t in tables],
    }


def check_semantic_html(html: str) -> dict:
    """Check for semantic HTML5 elements."""
    soup = BeautifulSoup(html, "html.parser")
    semantic_tags = ["header", "footer", "main", "nav", "aside", "section", "article"]
    found = {tag: len(soup.find_all(tag)) for tag in semantic_tags if soup.find(tag)}
    missing = [tag for tag in ["header", "footer", "main"] if not soup.find(tag)]
    return {
        "semantic_tags_found": found,
        "has_header": bool(soup.find("header")),
        "has_footer": bool(soup.find("footer")),
        "has_main": bool(soup.find("main")),
        "has_nav": bool(soup.find("nav")),
        "core_semantic_missing": missing,
        "semantic_ok": len(missing) == 0,
    }


def check_css_inline(html: str) -> dict:
    """
    Check for presence of inline styles (should be avoided in favor of external CSS).
    Also look for style blocks in <head>.
    """
    soup = BeautifulSoup(html, "html.parser")
    inline_style_elements = soup.find_all(style=True)
    internal_style_blocks = soup.find_all("style")
    return {
        "inline_style_element_count": len(inline_style_elements),
        "internal_style_block_count": len(internal_style_blocks),
        "relies_on_external_css_only": len(inline_style_elements) == 0 and len(internal_style_blocks) == 0,
    }


def check_github_repo(repo_url: str) -> dict:
    """
    Fetch GitHub repo page and check for:
    - At least 5 commits (visible in commit count badge)
    - Git tags (releases/tags page)
    - Expected files in file listing
    """
    results = {
        "repo_url": repo_url,
        "repo_accessible": False,
        "commit_count_visible": None,
        "has_tags": None,
        "expected_files_found": [],
        "notes": [],
    }

    try:
        headers = {"User-Agent": "Mozilla/5.0 (BAIS3300Grader/1.0)"}
        resp = requests.get(repo_url, headers=headers, timeout=10)
        if resp.status_code != 200:
            results["notes"].append(f"Repo returned status {resp.status_code}")
            return results

        results["repo_accessible"] = True
        soup = BeautifulSoup(resp.text, "html.parser")
        page_text = resp.text

        # Look for commit count
        commit_match = re.search(r'([\d,]+)\s+[Cc]ommit', page_text)
        if commit_match:
            count_str = commit_match.group(1).replace(",", "")
            try:
                count = int(count_str)
                results["commit_count_visible"] = count
                results["commits_ok"] = count >= 5
            except ValueError:
                results["notes"].append("Could not parse commit count")

        # Check for expected files in file tree
        for filename in ["index.html", "schedule.html", "stylesheet.css", "README"]:
            if filename.lower() in page_text.lower():
                results["expected_files_found"].append(filename)

        # Check tags page
        tags_url = repo_url.rstrip("/") + "/tags"
        tags_resp = requests.get(tags_url, headers=headers, timeout=10)
        if tags_resp.status_code == 200:
            tags_text = tags_resp.text
            # Look for tag entries — GitHub lists them with release/tag names
            has_tag = bool(re.search(r'<a[^>]+/releases/tag/', tags_text))
            results["has_tags"] = has_tag
            results["tags_ok"] = has_tag
            if not has_tag:
                results["notes"].append("No tags found at /tags — v1 tag may be missing")

    except Exception as e:
        results["notes"].append(f"Error fetching repo: {str(e)}")

    return results


# ─────────────────────────────────────────────────────────────────
# ORCHESTRATOR
# ─────────────────────────────────────────────────────────────────

def run_all_checks(site_url: str, repo_url: str, verbose: bool = True) -> dict:
    """
    Fetch both pages, run all checks, return compact audit dict.
    No raw HTML is passed to the LLM.
    """
    site_url = site_url.rstrip("/")
    # Extract domain for external link filtering
    domain_match = re.search(r"https?://([^/]+)", site_url)
    domain = domain_match.group(1) if domain_match else site_url

    index_url = site_url + "/index.html" if not site_url.endswith(".html") else site_url
    schedule_url = site_url.replace("index.html", "").rstrip("/") + "/schedule.html"

    # Also try bare root for index
    root_url = site_url if not site_url.endswith(".html") else site_url.rsplit("/", 1)[0]

    audit = {
        "site_url": site_url,
        "repo_url": repo_url,
        "pages": {},
        "github": {},
        "cross_site": {},
    }

    # ── Fetch both pages ──
    if verbose: print("  📄 Fetching index.html...")
    idx_fetch = fetch_html(root_url + "/")
    if not idx_fetch["ok"]:
        idx_fetch = fetch_html(root_url + "/index.html")

    if verbose: print("  📄 Fetching schedule.html...")
    sch_fetch = fetch_html(root_url + "/schedule.html")

    # ── Check index.html ──
    if idx_fetch["ok"]:
        idx_html = idx_fetch["html"]
        if verbose: print("  ⚙️  Checking index.html...")
        audit["pages"]["index.html"] = {
            "fetch_status": idx_fetch["status"],
            "structure":      check_structure(idx_html, root_url),
            "navigation":     check_navigation(idx_html, "schedule.html"),
            "external_links": check_external_links(idx_html, domain),
            "photos":         check_photos(idx_html),
            "headings":       check_headings(idx_html),
            "lists":          check_lists(idx_html),
            "table":          check_table(idx_html),
            "semantic_html":  check_semantic_html(idx_html),
            "css_inline":     check_css_inline(idx_html),
        }
    else:
        audit["pages"]["index.html"] = {"error": idx_fetch.get("error", "Could not fetch")}

    # ── Check schedule.html ──
    if sch_fetch["ok"]:
        sch_html = sch_fetch["html"]
        if verbose: print("  ⚙️  Checking schedule.html...")
        audit["pages"]["schedule.html"] = {
            "fetch_status": sch_fetch["status"],
            "structure":      check_structure(sch_html, root_url),
            "navigation":     check_navigation(sch_html, "index.html"),
            "external_links": check_external_links(sch_html, domain),
            "photos":         check_photos(sch_html),
            "headings":       check_headings(sch_html),
            "lists":          check_lists(sch_html),
            "table":          check_table(sch_html),
            "semantic_html":  check_semantic_html(sch_html),
            "css_inline":     check_css_inline(sch_html),
        }
    else:
        audit["pages"]["schedule.html"] = {"error": sch_fetch.get("error", "Could not fetch")}

    # ── Cross-site checks ──
    idx_ok = idx_fetch["ok"]
    sch_ok = sch_fetch["ok"]
    total_photos = (
        audit["pages"].get("index.html", {}).get("photos", {}).get("total_images", 0) +
        audit["pages"].get("schedule.html", {}).get("photos", {}).get("total_images", 0)
    )
    audit["cross_site"] = {
        "both_pages_accessible": idx_ok and sch_ok,
        "total_photos_across_site": total_photos,
        "two_photos_requirement_met": total_photos >= 2,
    }

    # ── GitHub repo checks ──
    if repo_url:
        if verbose: print("  🐙 Checking GitHub repo...")
        audit["github"] = check_github_repo(repo_url)

    # ── CSS note (cannot fetch CSS without knowing exact path) ──
    audit["css_note"] = (
        "CSS internal checks (6+ elements styled, background-color, CSS class, box model) "
        "require manual review of stylesheet.css — these cannot be verified from the live page alone."
    )

    return audit


# ─────────────────────────────────────────────────────────────────
# LLM SYNTHESIS
# ─────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """
You are a grader for BAIS 3300 Digital Product Management at the University of Iowa.
You are grading the HTML5 & CSS3 Personal Web Page assignment.

You will receive a JSON audit of a student's submission. Interpret the results and
produce a clear, actionable grading report.

Assignment requirements to evaluate:
1.  File structure: index.html, schedule.html, style/stylesheet.css, images/ folder
2.  Internal hyperlinks between the two pages (both directions)
3.  At least one external link
4.  Two photos across the site, both with alt text
5.  At least two different heading sizes (h1 + h2, or h1 + h3, etc.)
6.  At least one HTML list (ordered or unordered) with content
7.  HTML table on at least one page
8.  External stylesheet linked on both pages (style/stylesheet.css path)
9.  CSS: at least 6 elements styled, including background-color [manual review required]
10. CSS: at least one CSS class used [manual review required]
11. CSS: border + margin + padding (box model) on at least one element [manual review required]
12. Semantic HTML: header, main, footer, nav, and other appropriate tags
13. Organized layout, grammatically correct text [partial judgment from audit]
14. HTML and CSS pass W3C validation [manual check required]
15. At least 5 substantial commits with meaningful messages
16. Git tag (v1) on final commit
17. Deployed to Azure Static Web Apps

Output format:

## HTML5 & CSS3 Assignment — Grading Report
**Student site:** [url]
**GitHub repo:** [url]

### Requirements Checklist
For each requirement, use one of:
  ✅ Met — [brief evidence]
  ⚠️ Partial — [what was found, what's missing]
  ❌ Not Met — [what was expected, what was found]
  🔍 Manual Review Required — [what the grader needs to check by hand]

List all 17 requirements.

### Summary
2-3 sentence overall assessment. Note overall quality and any standout issues.

### Items Needing Manual Review
Bullet list of things that require opening the repo or CSS file directly.

Be fair, specific, and use evidence from the audit data. Avoid vague feedback.
""".strip()


def synthesize_report(audit: dict) -> str:
    client = Groq()
    payload = json.dumps(audit, indent=2)
    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Please grade this submission:\n\n{payload}"},
        ],
        temperature=0.2,
        max_tokens=2500,
    )
    return response.choices[0].message.content


# ─────────────────────────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────────────────────────

def grade_submission(site_url: str, repo_url: str, verbose: bool = True) -> str:
    print(f"\n{'─'*55}")
    print(f"🎓 Grading submission")
    print(f"   Site: {site_url}")
    print(f"   Repo: {repo_url}")
    print(f"{'─'*55}")

    audit = run_all_checks(site_url, repo_url, verbose=verbose)

    if verbose:
        print("  🤖 Synthesizing report with LLM...")

    return synthesize_report(audit)


# ─────────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if len(sys.argv) == 3:
        site = sys.argv[1]
        repo = sys.argv[2]
    else:
        site = input("Azure site URL (e.g. https://your-site.azurestaticapps.net): ").strip()
        repo = input("GitHub repo URL (e.g. https://github.com/hawkid/repo): ").strip()

    if not site.startswith("http"):
        site = "https://" + site

    report = grade_submission(site, repo)
    print("\n" + report)
