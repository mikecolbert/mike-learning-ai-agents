"""
Landing Page Grader — Agentic Starter
BAIS 3300 | Digital Product Management

Architecture: Pre-run tools → single LLM synthesis call
  1. Fetch the page and run all checks locally (no HTML ever sent to the LLM)
  2. Pass only compact JSON results to the LLM
  3. LLM synthesizes a scored report

This keeps token usage small enough for Groq's free tier.

Usage:
    pip install groq requests beautifulsoup4
    export GROQ_API_KEY=your_key_here
    python landing_page_grader.py [optional_url]
"""

import json
import re

import requests
from bs4 import BeautifulSoup
from groq import Groq

# ─────────────────────────────────────────────
# TOOLS  (pure Python — HTML never sent to LLM)
# ─────────────────────────────────────────────

def fetch_page(url: str) -> dict:
    """Fetch raw HTML. Returns html separately so we can keep it out of LLM context."""
    try:
        headers = {"User-Agent": "Mozilla/5.0 (LandingPageGrader/1.0)"}
        resp = requests.get(url, headers=headers, timeout=10)
        return {
            "ok": True,
            "status_code": resp.status_code,
            "final_url": resp.url,
            "html": resp.text,          # NOT sent to LLM — used locally only
            "content_length_chars": len(resp.text),
        }
    except Exception as e:
        return {"ok": False, "error": str(e)}


def check_meta_tags(html: str) -> dict:
    """Extract and evaluate title, meta description, OG tags, and canonical."""
    soup = BeautifulSoup(html, "html.parser")

    title_tag = soup.find("title")
    title = title_tag.get_text(strip=True) if title_tag else None

    desc_tag = soup.find("meta", attrs={"name": "description"})
    description = desc_tag["content"].strip() if desc_tag and desc_tag.get("content") else None

    og_title = soup.find("meta", property="og:title")
    og_desc  = soup.find("meta", property="og:description")
    og_image = soup.find("meta", property="og:image")

    canonical = soup.find("link", rel="canonical")

    return {
        "title": title,
        "title_length": len(title) if title else 0,
        "title_ok": 30 <= len(title) <= 70 if title else False,
        "meta_description": description,
        "meta_description_length": len(description) if description else 0,
        "meta_description_ok": 50 <= len(description) <= 160 if description else False,
        "og_title": og_title["content"] if og_title and og_title.get("content") else None,
        "og_description": og_desc["content"] if og_desc and og_desc.get("content") else None,
        "og_image": og_image["content"] if og_image and og_image.get("content") else None,
        "canonical_url": canonical["href"] if canonical and canonical.get("href") else None,
    }


def check_headings(html: str) -> dict:
    """Analyze heading hierarchy (H1–H3) and flag common issues."""
    soup = BeautifulSoup(html, "html.parser")

    h1s = [h.get_text(strip=True) for h in soup.find_all("h1")]
    h2s = [h.get_text(strip=True) for h in soup.find_all("h2")]
    h3s = [h.get_text(strip=True) for h in soup.find_all("h3")]

    return {
        "h1_count": len(h1s),
        "h1_texts": h1s[:3],
        "h1_ok": len(h1s) == 1,
        "h2_count": len(h2s),
        "h2_texts": h2s[:5],
        "h3_count": len(h3s),
        "heading_hierarchy_ok": len(h1s) == 1 and len(h2s) >= 1,
    }


def check_cta(html: str) -> dict:
    """Look for call-to-action signals: buttons, prominent links, action verbs."""
    soup = BeautifulSoup(html, "html.parser")

    buttons = soup.find_all("button")
    button_texts = [b.get_text(strip=True) for b in buttons if b.get_text(strip=True)]

    # Links that look like CTAs
    cta_patterns = re.compile(
        r"\b(get started|sign up|try free|buy now|learn more|contact|demo|download|subscribe|start)\b",
        re.IGNORECASE,
    )
    cta_links = []
    for a in soup.find_all("a", href=True):
        text = a.get_text(strip=True)
        if cta_patterns.search(text):
            cta_links.append(text)

    all_ctas = button_texts + cta_links

    return {
        "button_count": len(buttons),
        "button_texts": button_texts[:5],
        "cta_link_texts": cta_links[:5],
        "cta_detected": len(all_ctas) > 0,
        "cta_examples": all_ctas[:5],
    }


def check_images(html: str) -> dict:
    """Check images for alt text (accessibility + SEO signal)."""
    soup = BeautifulSoup(html, "html.parser")
    imgs = soup.find_all("img")

    total = len(imgs)
    missing_alt = [
        img.get("src", "")[:80]
        for img in imgs
        if not img.get("alt")
    ]

    return {
        "total_images": total,
        "images_missing_alt": len(missing_alt),
        "missing_alt_srcs": missing_alt[:5],
        "alt_text_score": round((total - len(missing_alt)) / total, 2) if total else 1.0,
    }


def check_mobile_signals(html: str) -> dict:
    """Check for viewport meta tag and basic responsive signals."""
    soup = BeautifulSoup(html, "html.parser")

    viewport = soup.find("meta", attrs={"name": "viewport"})
    viewport_content = viewport["content"] if viewport and viewport.get("content") else None

    # Simple heuristic: look for common responsive CSS frameworks
    text = html.lower()
    frameworks = {
        "bootstrap": "bootstrap" in text,
        "tailwind": "tailwind" in text,
        "foundation": "foundation" in text,
    }

    return {
        "viewport_tag_present": viewport is not None,
        "viewport_content": viewport_content,
        "viewport_ok": "width=device-width" in (viewport_content or ""),
        "responsive_framework_hints": {k: v for k, v in frameworks.items() if v},
    }


def check_page_speed_hints(html: str) -> dict:
    """
    Lightweight speed heuristics (no real network timing — 
    for real scores use Lighthouse or PageSpeed Insights API).
    """
    soup = BeautifulSoup(html, "html.parser")

    # Render-blocking: scripts in <head> without async/defer
    head = soup.find("head") or soup
    blocking_scripts = [
        s.get("src", "inline")[:80]
        for s in head.find_all("script", src=True)
        if not s.get("async") and not s.get("defer")
    ]

    # Unoptimized images (no width/height attributes)
    imgs = soup.find_all("img")
    imgs_without_dimensions = sum(
        1 for img in imgs if not img.get("width") and not img.get("height")
    )

    return {
        "render_blocking_scripts_in_head": len(blocking_scripts),
        "blocking_script_examples": blocking_scripts[:3],
        "images_without_dimensions": imgs_without_dimensions,
        "total_html_size_chars": len(html),
        "note": "For real performance scores, use the PageSpeed Insights API.",
    }


# ─────────────────────────────────────────────
# ORCHESTRATOR
# Runs all checks locally, builds compact audit dict,
# then hands ONLY that to the LLM for synthesis.
# HTML never appears in the LLM context.
# ─────────────────────────────────────────────

def run_all_checks(url: str, verbose: bool = True) -> dict:
    """
    Fetch the page and run every checker locally.
    Returns a compact audit dict (no raw HTML).
    """
    print(f"\n🔍 Fetching: {url}")
    page = fetch_page(url)

    if not page.get("ok"):
        return {"error": page.get("error", "Unknown fetch error"), "url": url}

    html = page.pop("html")          # extract HTML, never pass to LLM
    page.pop("ok")

    checks = {
        "fetch":       page,         # status_code, final_url, content_length_chars
        "meta_tags":   None,
        "headings":    None,
        "cta":         None,
        "images":      None,
        "mobile":      None,
        "speed":       None,
    }

    steps = [
        ("meta_tags",  check_meta_tags),
        ("headings",   check_headings),
        ("cta",        check_cta),
        ("images",     check_images),
        ("mobile",     check_mobile_signals),
        ("speed",      check_page_speed_hints),
    ]

    for key, fn in steps:
        if verbose:
            print(f"  ⚙️  Running {key} check...")
        try:
            checks[key] = fn(html)
        except Exception as e:
            checks[key] = {"error": str(e)}

    return checks


# ─────────────────────────────────────────────
# LLM SYNTHESIS  (single API call, ~1-2k tokens)
# ─────────────────────────────────────────────

SYSTEM_PROMPT = """
You are a Landing Page Grader for a Digital Product Management course.

You will receive a compact JSON audit of a landing page. All checks have already
been run — your job is to interpret the results and produce a clear, actionable
report for a business analytics student.

Output format (use exactly this structure):

## Landing Page Grade: [A / B / C / D / F]

### Summary
One paragraph plain-English overview for a PM student.

### Scores by Category
| Category       | Score | Notes                          |
|----------------|-------|--------------------------------|
| Meta Tags      | x/20  | brief note                     |
| Headings       | x/15  | brief note                     |
| CTAs           | x/20  | brief note                     |
| Image Alt Text | x/15  | brief note                     |
| Mobile         | x/15  | brief note                     |
| Speed Signals  | x/15  | brief note                     |
| **TOTAL**      | x/100 |                                |

### Top 3 Quick Wins
Numbered list of the highest-impact fixes, most important first.

### What's Working
Brief bullet list of genuine strengths.

Scoring guidance:
- Meta Tags (20pts): title present+optimal length=8, description present+optimal=8, OG tags=4
- Headings (15pts): single H1=8, H2s present=4, logical hierarchy=3
- CTAs (20pts): CTA detected=12, multiple clear CTAs=8
- Image Alt Text (15pts): full alt coverage=15, scaled by alt_text_score
- Mobile (15pts): viewport tag present=10, width=device-width=5
- Speed Signals (15pts): 0 blocking scripts=8, images have dimensions=7 (scale by issues found)

Be honest but encouraging. This is a learning tool for students building their first landing pages.
""".strip()


def synthesize_report(audit: dict, url: str) -> str:
    """Send compact audit JSON to the LLM and get back a graded report."""
    client = Groq()

    payload = json.dumps(audit, indent=2)

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",   # high TPM limit on free tier
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"URL: {url}\n\nAudit results:\n{payload}"},
        ],
        temperature=0.3,
        max_tokens=2048,
    )

    return response.choices[0].message.content


# ─────────────────────────────────────────────
# PUBLIC API
# ─────────────────────────────────────────────

def grade_landing_page(url: str, verbose: bool = True) -> str:
    """
    Grade a landing page. Returns the full report as a string.

    Steps:
      1. Fetch page + run all checks locally (no HTML to LLM)
      2. Single LLM call to synthesize compact JSON → report
    """
    print(f"\n{'─'*50}")

    audit = run_all_checks(url, verbose=verbose)

    if "error" in audit:
        return f"❌ Could not fetch page: {audit['error']}"

    if verbose:
        print("  🤖 Synthesizing report...")

    return synthesize_report(audit, url)


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        target_url = sys.argv[1]
    else:
        target_url = input("Enter a URL to grade (e.g. https://example.com): ").strip()
        if not target_url.startswith("http"):
            target_url = "https://" + target_url

    report = grade_landing_page(target_url)
    print("\n" + report)
