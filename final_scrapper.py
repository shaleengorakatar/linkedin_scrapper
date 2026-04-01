"""
linkedin_ai_daily_brief.py

Usage:
  Required:
    - export LINKEDIN_EMAIL
    - export LINKEDIN_PASSWORD

  Optional:
    - export OPENAI_API_KEY
    - export LINKEDIN_STORAGE_STATE_PATH (defaults to 'linkedin_state.json')

  Example:
    python linkedin_ai_daily_brief.py --max-scrolls 40 --max-age-hours 24 --headless
"""

import os
import time
import json
import csv
import sqlite3
import logging
import argparse
from datetime import datetime, timedelta
from typing import List, Dict, Optional, Any
import smtplib
import ssl
from email.message import EmailMessage


from dateutil import parser as dateparser
from dotenv import load_dotenv
from playwright.sync_api import sync_playwright, TimeoutError as PWTimeout

load_dotenv()

# ---------------------- LOGGING ---------------------- #
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger(__name__)

# ---------------------- OPENAI CLIENT ---------------------- #
OPENAI_AVAILABLE = False
OPENAI_CLIENT = None
OPENAI_MODEL_SUMMARY = "gpt-4o-mini"
OPENAI_MODEL_BRIEF = "gpt-4o-mini"

try:
    import openai

    openai_api_key = os.getenv("OPENAI_API_KEY")
    if openai_api_key:
        # Try new-style client first (openai>=1.x)
        if hasattr(openai, "OpenAI"):
            from openai import OpenAI
            OPENAI_CLIENT = OpenAI(api_key=openai_api_key)
            OPENAI_AVAILABLE = True
            log.info("Using OpenAI new-style client")
        else:
            openai.api_key = openai_api_key
            OPENAI_CLIENT = openai  # legacy
            OPENAI_AVAILABLE = True
            log.info("Using OpenAI legacy client")
    else:
        log.info("OPENAI_API_KEY not set; running in extractive summary mode")
except Exception as e:
    log.warning(f"Failed to init OpenAI client: {e}")
    OPENAI_AVAILABLE = False
    OPENAI_CLIENT = None

# ---------------------- SCRAPER CONFIG ---------------------- #
DEFAULT_OUTPUT_JSON = "linkedin_ai_posts.json"
DEFAULT_OUTPUT_CSV = "linkedin_ai_posts.csv"
DEFAULT_DB_PATH = "linkedin_ai_posts.db"

# Filter config: notable people / orgs (customize!)
NOTABLE_AUTHORS = [
    "Sam Altman", "Geoffrey Hinton", "Yann LeCun", "Yoshua Bengio",
    "Andrew Ng", "Lex Fridman", "Andrej Karpathy", "Dario Amodei",
    "Demis Hassabis", "Ilya Sutskever", "Pieter Abbeel",
]
NOTABLE_ORGS = [
    "OpenAI", "DeepMind", "Anthropic", "Google DeepMind", "OpenAI LP",
    "Microsoft", "Meta", "Stability AI", "Cohere", "Mila", "NVIDIA",
]
KEYWORDS = [
    "AI", "artificial intelligence", "LLM", "large language model", "GPT",
    "transformer", "foundation model", "generative", "machine learning",
    "deep learning", "chatbot", "model release", "fine-tune", "RLHF",
]

LOW_SIGNAL_PATTERNS = [
    "work anniversary",
    "job anniversary",
    "congratulations on your work anniversary",
    "congrats on the promotion",
    "happy birthday",
]

# ---------------------- UTILS ---------------------- #

def is_recent_timestamp(ts_text: str) -> Optional[datetime]:
    """
    Parse LinkedIn timestamp text (e.g., '2h', '1d', '3w', or 'Oct 10') to an absolute datetime.
    Returns datetime if parseable, otherwise None.
    NOTE: This function does NOT apply age filtering; caller is responsible.
    """
    now = datetime.utcnow()
    ts = (ts_text or "").strip().lower()
    if not ts:
        return None

    try:
        if ts.endswith("h"):
            hours = int(ts[:-1])
            return now - timedelta(hours=hours)
        if ts.endswith("m"):
            mins = int(ts[:-1])
            return now - timedelta(minutes=mins)
        if ts.endswith("d"):
            days = int(ts[:-1])
            return now - timedelta(days=days)
        if ts.endswith("w"):
            weeks = int(ts[:-1])
            return now - timedelta(weeks=weeks)

        # fallback: try parse absolute date like "Oct 1" or "Oct 1, 2025"
        try:
            dt = dateparser.parse(ts, default=now)
            if dt is None:
                return None
            if dt.tzinfo:
                dt = dt.astimezone(tz=None).replace(tzinfo=None)
            return dt
        except Exception:
            return None

    except Exception:
        return None


def post_matches_filters(author: str, text: str) -> bool:
    combined = (author or "") + " " + (text or "")
    lower = combined.lower()

    for a in NOTABLE_AUTHORS + NOTABLE_ORGS:
        if a.lower() in lower:
            return True

    for kw in KEYWORDS:
        if kw.lower() in lower:
            return True

    return False


def is_low_signal(text: str) -> bool:
    lower = (text or "").lower()
    if len(lower.strip()) < 60:
        return True
    for pat in LOW_SIGNAL_PATTERNS:
        if pat in lower:
            return True
    return False


def safe_json_loads(s: str) -> Any:
    try:
        return json.loads(s)
    except Exception:
        return None

# ---------------------- LLM HELPERS ---------------------- #

def summarize_text_structured(
    text: str,
    permalink: str = "",
    max_chars: int = 5000
) -> Dict[str, Any]:
    """
    Uses LLM to produce a structured summary for a SINGLE LinkedIn post:
      - title: short headline
      - summary: 1–2 detailed paragraphs
      - bullets: 4–6 key points
      - category
      - importance
      - link: original LinkedIn URL
    """

    base = {
        "title": text[:70] + "..." if len(text) > 70 else text,
        "summary": text[:600] + "..." if len(text) > 600 else text,
        "bullets": [text[:300] + "..."],
        "category": "other",
        "importance": 2,
        "link": permalink
    }

    if not OPENAI_AVAILABLE or not OPENAI_CLIENT:
        return base

    clipped = text if len(text) <= max_chars else text[:max_chars]

    system_prompt = """
You are summarizing individual LinkedIn posts about AI.

Return ONLY a VALID JSON object with these keys:
- "title": a clear, specific one-line headline
- "summary": 1–2 detailed paragraphs (5–10 sentences total) explaining the post and its implications
- "bullets": 4–6 concise bullet points capturing key details and takeaways
- "category": one of ["model_release","regulation","product","research","opinion","hiring","other"]
- "importance": integer 1–5 (5 = highly important for someone tracking AI developments)
- "link": the original LinkedIn post URL

Do NOT add any text outside the JSON.
"""

    user_prompt = f"""
Post Content:
\"\"\"
{clipped}
\"\"\"

Post Link:
{permalink}
"""

    try:
        # New-style client
        if hasattr(OPENAI_CLIENT, "chat"):
            resp = OPENAI_CLIENT.chat.completions.create(
                model=OPENAI_MODEL_SUMMARY,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
                max_tokens=700,
            )
            content = resp.choices[0].message.content.strip()
        # Legacy client
        elif hasattr(OPENAI_CLIENT, "ChatCompletion"):
            resp = OPENAI_CLIENT.ChatCompletion.create(
                model=OPENAI_MODEL_SUMMARY,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,
                max_tokens=700,
            )
            content = resp.choices[0].message.content.strip()
        else:
            return base

        parsed = safe_json_loads(content)
        if not isinstance(parsed, dict):
            return base

        title = parsed.get("title", base["title"])
        summary = parsed.get("summary", base["summary"])
        bullets = parsed.get("bullets", base["bullets"])
        category = parsed.get("category", base["category"])
        importance = parsed.get("importance", base["importance"])
        link = parsed.get("link", permalink)

        if not isinstance(bullets, list):
            bullets = [str(bullets)]

        try:
            importance = int(importance)
        except Exception:
            importance = base["importance"]

        return {
            "title": str(title),
            "summary": str(summary),
            "bullets": [str(b) for b in bullets],
            "category": str(category),
            "importance": importance,
            "link": str(link),
        }

    except Exception as e:
        log.warning(f"LLM summary error: {e}")
        return base


def generate_daily_brief(posts: List[Dict[str, Any]], brief_date: datetime) -> str:
    """
    Given a list of posts with structured summaries, build a daily brief.
    Returns Markdown-formatted string.
    """
    if not posts:
        return f"# AI Daily Brief – {brief_date.date()}\n\n_No qualifying posts collected._\n"

    # Basic stats
    total = len(posts)
    by_category: Dict[str, int] = {}
    for p in posts:
        cat = (p.get("category") or "other").lower()
        by_category[cat] = by_category.get(cat, 0) + 1

    # Simple auto-crafted brief if no LLM available
    base_md = [f"# AI Daily Brief – {brief_date.date()}\n"]
    base_md.append(f"Collected **{total}** AI-related LinkedIn posts.\n")

    cats_summary = ", ".join(f"{k}: {v}" for k, v in sorted(by_category.items()))
    base_md.append(f"**By category:** {cats_summary}\n")

    # Sort by importance desc, then timestamp desc
    posts_sorted = sorted(
        posts,
        key=lambda p: (
            -(p.get("importance") or 0),
            p.get("timestamp") or "",
        ),
    )

    # If no LLM: simple list
    if not OPENAI_AVAILABLE or not OPENAI_CLIENT:
        base_md.append("## Highlights\n")
        for p in posts_sorted[:10]:
            base_md.append(f"### {p.get('title')}\n")
            base_md.append(f"**Author:** {p.get('author')}\n")
            if p.get("permalink"):
                base_md.append(f"[View on LinkedIn]({p['permalink']})\n")
            summary = p.get("summary")
            if summary:
                base_md.append(summary + "\n")
            bullets = p.get("bullets") or []
            for b in bullets:
                base_md.append(f"- {b}")
            base_md.append("\n")
        return "\n".join(base_md)

    # With LLM: build an aggregated brief
    # Prepare compact JSON input
    compact_posts = []
    for p in posts_sorted:
        compact_posts.append({
            "author": p.get("author"),
            "title": p.get("title"),
            "summary": p.get("summary"),
            "category": p.get("category"),
            "importance": p.get("importance"),
            "timestamp": p.get("timestamp"),
            "permalink": p.get("permalink"),
            "link": p.get("link") or p.get("permalink"),
            "bullets": p.get("bullets"),
        })

    system_prompt = """
You are generating a LONG-FORM AI INDUSTRY BRIEF based on LinkedIn posts.

Audience:
- Technically informed
- Business + AI strategy focused
- Wants depth, not just headlines

Your response MUST be structured and substantial (aim for 1200–2000 words).

Write in Markdown with these sections:

1. Executive Overview (2–3 paragraphs)
   - Synthesize the main developments of the day.
   - Highlight strategic relevance (not just recap).

2. Thematic Deep-Dives
   - Group related posts into themes (e.g., infrastructure, governance, tools, careers).
   - For each theme:
     - Explain what is happening.
     - Analyze why it matters and who is impacted (founders, engineers, enterprises, regulators).
     - Reference specific posts via their LinkedIn URLs.

3. Per-Post Expanded Commentary
   - For up to 10–12 of the most important posts:
     - 1 detailed paragraph each (6–8 sentences).
     - Include the LinkedIn URL.
     - Explain implications, not just content.

4. Trend Signals
   - Extract 3–5 emerging trends from these posts.
   - Explain why they matter over the next 6–12 months.

5. Risks & Open Questions
   - What could go wrong?
   - What remains uncertain or overhyped?

6. Closing Synthesis
   - Tie the themes together.
   - No generic “AI is moving fast” conclusions; be specific.

Rules:
- Use ONLY the provided posts (titles, summaries, bullets, links).
- Do NOT invent facts.
- You may copy short phrases from the input but rewrite everything in your own words.
"""

    user_prompt = (
        f"Date: {brief_date.date()}\n\n"
        "Here are the posts (JSON list):\n\n" + json.dumps(compact_posts, ensure_ascii=False)
    )

    try:
        if hasattr(OPENAI_CLIENT, "chat"):
            resp = OPENAI_CLIENT.chat.completions.create(
                model=OPENAI_MODEL_BRIEF,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
                max_tokens=1800,
            )
            md = resp.choices[0].message.content.strip()
        elif hasattr(OPENAI_CLIENT, "ChatCompletion"):
            resp = OPENAI_CLIENT.ChatCompletion.create(
                model=OPENAI_MODEL_BRIEF,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
                max_tokens=1800,
            )
            md = resp.choices[0].message.content.strip()
        else:
            return "\n".join(base_md)

        return md

    except Exception as e:
        log.warning(f"LLM daily brief error: {e}")
        return "\n".join(base_md)

# ---------------------- DB HELPERS ---------------------- #

def init_db(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS posts (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            author TEXT,
            timestamp_text TEXT,
            timestamp TEXT,
            content TEXT,
            title TEXT,
            bullets TEXT,
            category TEXT,
            importance INTEGER,
            permalink TEXT,
            created_at TEXT,
            UNIQUE(permalink, content)
        )
    """)
    conn.commit()
    return conn


def save_posts_to_db(conn: sqlite3.Connection, posts: List[Dict[str, Any]]) -> int:
    """
    Insert posts into DB. Returns number of rows inserted (not including duplicates).
    NOTE: Only title/bullets/category/importance/permalink/content are stored; summary/link stay in JSON/CSV.
    """
    cur = conn.cursor()
    inserted = 0
    for p in posts:
        try:
            cur.execute(
                """
                INSERT OR IGNORE INTO posts
                (author, timestamp_text, timestamp, content, title, bullets, category, importance,
                 permalink, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    p.get("author"),
                    p.get("timestamp_text"),
                    p.get("timestamp"),
                    p.get("content"),
                    p.get("title"),
                    json.dumps(p.get("bullets") or [], ensure_ascii=False),
                    p.get("category"),
                    p.get("importance"),
                    p.get("permalink"),
                    datetime.utcnow().isoformat(),
                )
            )
            if cur.rowcount > 0:
                inserted += 1
        except Exception as e:
            log.warning(f"DB insert error: {e}")
    conn.commit()
    return inserted

# ---------------------- PLAYWRIGHT SCRAPER ---------------------- #

def handle_consent(page) -> None:
    """
    Best-effort cookie / consent dialog handler.
    """
    try:
        # Very approximate selectors; adjust as needed
        buttons = page.query_selector_all("button")
        for b in buttons:
            text = (b.inner_text() or "").strip().lower()
            if "accept" in text or "agree" in text or "dismiss" in text:
                log.info(f"Clicking possible consent button: '{text}'")
                b.click()
                page.wait_for_timeout(2000)
                break
    except Exception:
        pass


def extract_posts_from_page(page) -> List[Dict]:
    """
    Use page.query_selector_all to find post nodes and extract fields.
    We don't assume <article> specifically, because LinkedIn may use divs.
    """
    posts: List[Dict] = []

    nodes = page.query_selector_all(
        'article[role="article"], '
        'div.feed-shared-update-v2, '
        'div.update-components-feed-update'
    )

    for n in nodes:
        try:
            author_el = n.query_selector(
                'span.feed-shared-actor__name, '
                'span.update-components-actor__name, '
                'a.update-components-actor__meta-link span[aria-hidden="true"]'
            )
            author = author_el.inner_text().strip() if author_el else ""

            time_el = n.query_selector(
                'span.feed-shared-actor__sub-description > span.visually-hidden, '
                'span.feed-shared-actor__sub-description time, '
                'time.update-components-actor__sub-description-timestamp, '
                'a.feed-shared-actor__meta'
            )
            timestamp_text = time_el.inner_text().strip() if time_el else ""

            content_el = n.query_selector(
                'div.feed-shared-update-v2__description-wrapper, '
                'div.feed-shared-text, '
                'span.break-words, '
                'div.update-components-text, '
                'div.feed-shared-update-v2__commentary'
            )
            content = content_el.inner_text().strip() if content_el else ""

            permalink = ""
            link_el = n.query_selector(
                'a.feed-shared-actor__container-link, '
                'a.update-components-actor__meta-link, '
                'a[href*="/posts/"], '
                'a[href*="/activity/"]'
            )
            if link_el:
                href = link_el.get_attribute("href")
                if href and "linkedin.com" in href:
                    permalink = href

            posts.append({
                "author": author,
                "timestamp_text": timestamp_text,
                "content": content,
                "permalink": permalink,
            })
        except Exception:
            continue

    return posts


def login_and_get_page(p, email: str, password: str, headless: bool, storage_state_path: str) -> Any:
    """
    Login using storage_state if available; otherwise perform full login and save state.
    Returns (browser, context, page).
    """
    browser = p.chromium.launch(headless=headless)
    context = None

    # If we have a storage state file, try to use it
    if os.path.exists(storage_state_path):
        log.info(f"Using existing storage state: {storage_state_path}")
        context = browser.new_context(
            storage_state=storage_state_path,
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
            viewport={"width": 1280, "height": 800},
        )
        page = context.new_page()
        page.goto("https://www.linkedin.com/feed/", wait_until="domcontentloaded", timeout=60000)
        handle_consent(page)
        return browser, context, page

    # Otherwise, login fresh
    log.info("No storage state found, performing full login")
    context = browser.new_context(
        user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                   "(KHTML, like Gecko) Chrome/122.0.0.0 Safari/537.36",
        viewport={"width": 1280, "height": 800},
    )
    page = context.new_page()
    page.goto("https://www.linkedin.com/login", wait_until="domcontentloaded", timeout=60000)
    page.wait_for_selector('input[name="session_key"]', timeout=20000)

    page.fill('input[name="session_key"]', email)
    page.fill('input[name="session_password"]', password)
    page.click('button[type="submit"]')

    page.wait_for_load_state("domcontentloaded", timeout=60000)
    handle_consent(page)

    # Navigate to feed
    if "/feed/" not in page.url:
        page.goto("https://www.linkedin.com/feed/", wait_until="domcontentloaded", timeout=60000)
    handle_consent(page)

    # Save storage state for next runs
    try:
        context.storage_state(path=storage_state_path)
        log.info(f"Saved storage state to {storage_state_path}")
    except Exception as e:
        log.warning(f"Failed to save storage state: {e}")

    return browser, context, page


def run_scraper(
    max_scrolls: int,
    max_age_hours: int,
    headless: bool,
    debug: bool,
    output_json: str,
    output_csv: str,
    db_path: str,
) -> None:
    email = os.getenv("LINKEDIN_EMAIL")
    password = os.getenv("LINKEDIN_PASSWORD")
    if not email or not password:
        raise RuntimeError("Set LINKEDIN_EMAIL and LINKEDIN_PASSWORD environment variables.")

    storage_state_path = os.getenv("LINKEDIN_STORAGE_STATE_PATH", "linkedin_state.json")

    conn = init_db(db_path)

    results: List[Dict[str, Any]] = []
    seen_keys = set()

    with sync_playwright() as p:
        browser, context, page = login_and_get_page(
            p, email, password, headless=headless, storage_state_path=storage_state_path
        )

        try:
            page.wait_for_timeout(5000)

            scrolls = 0
            reached_older = False
            min_dt_seen: Optional[datetime] = None
            recent_seen = False

            while scrolls < max_scrolls and not reached_older:
                page.wait_for_timeout(800)
                posts = extract_posts_from_page(page)

                if debug:
                    log.info(f"Scroll {scrolls}: found {len(posts)} post containers")

                if not posts:
                    scrolls += 1
                    page.evaluate("window.scrollBy(0, window.innerHeight);")
                    time.sleep(1.0)
                    continue

                for pinfo in posts:
                    content = pinfo.get("content") or ""
                    if is_low_signal(content):
                        continue

                    content_snippet = content[:120]
                    key = f"{pinfo.get('permalink') or ''}|{content_snippet}"
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)

                    ts_text = pinfo.get("timestamp_text") or ""
                    dt = is_recent_timestamp(ts_text)
                    if dt:
                        pinfo["timestamp"] = dt.isoformat()
                        if min_dt_seen is None or dt < min_dt_seen:
                            min_dt_seen = dt
                        age_sec = (datetime.utcnow() - dt).total_seconds()
                        if age_sec <= max_age_hours * 3600:
                            recent_seen = True
                    else:
                        pinfo["timestamp"] = None

                    # Apply AI filter
                    if not post_matches_filters(pinfo.get("author", ""), content):
                        continue

                    # LLM structured summary (include permalink)
                    summary_struct = summarize_text_structured(content, pinfo.get("permalink", ""))
                    pinfo.update(summary_struct)

                    results.append({
                        "author": pinfo.get("author"),
                        "timestamp_text": pinfo.get("timestamp_text"),
                        "timestamp": pinfo.get("timestamp"),
                        "content": content,
                        "title": pinfo.get("title"),
                        "summary": pinfo.get("summary"),
                        "bullets": pinfo.get("bullets"),
                        "category": pinfo.get("category"),
                        "importance": pinfo.get("importance"),
                        "permalink": pinfo.get("permalink"),
                        "link": pinfo.get("link"),
                    })

                # Stop condition by min datetime
                if min_dt_seen:
                    oldest_age_sec = (datetime.utcnow() - min_dt_seen).total_seconds()
                    if oldest_age_sec > max_age_hours * 3600 and recent_seen:
                        reached_older = True

                page.evaluate("window.scrollBy(0, window.innerHeight);")
                time.sleep(1.0 + (0.2 * scrolls % 3))
                scrolls += 1

            # Save JSON & CSV
            with open(output_json, "w", encoding="utf-8") as f:
                json.dump(results, f, ensure_ascii=False, indent=2)

            with open(output_csv, "w", newline="", encoding="utf-8") as csvf:
                writer = csv.DictWriter(
                    csvf,
                    fieldnames=[
                        "author",
                        "timestamp_text",
                        "timestamp",
                        "title",
                        "summary",
                        "category",
                        "importance",
                        "summary_bullets",
                        "content",
                        "permalink",
                        "link",
                    ],
                )
                writer.writeheader()
                for r in results:
                    writer.writerow({
                        "author": r.get("author"),
                        "timestamp_text": r.get("timestamp_text"),
                        "timestamp": r.get("timestamp"),
                        "title": r.get("title"),
                        "summary": r.get("summary"),
                        "category": r.get("category"),
                        "importance": r.get("importance"),
                        "summary_bullets": " | ".join(r.get("bullets") or []),
                        "content": r.get("content"),
                        "permalink": r.get("permalink"),
                        "link": r.get("link"),
                    })

            log.info(f"Collected {len(results)} matching posts. JSON: {output_json}, CSV: {output_csv}")

            inserted = save_posts_to_db(conn, results)
            log.info(f"Inserted {inserted} new posts into DB: {db_path}")

            # Generate daily brief (for this run's posts)
            today = datetime.utcnow()
            brief_md = generate_daily_brief(results, today)
            brief_filename = f"linkedin_ai_daily_brief_{today.date()}.md"
            with open(brief_filename, "w", encoding="utf-8") as f:
                f.write(brief_md)
            log.info(f"Daily brief written to {brief_filename}")

        except PWTimeout as e:
            log.error(f"Playwright timeout during scraping: {e}")
        finally:
            try:
                context.close()
                browser.close()
            except Exception:
                pass
            conn.close()

# ---------------------- CLI ---------------------- #

def parse_args():
    parser = argparse.ArgumentParser(description="LinkedIn AI Daily Brief Scraper")
    parser.add_argument("--max-scrolls", type=int, default=40, help="Max scroll iterations")
    parser.add_argument("--max-age-hours", type=int, default=24, help="Max age of posts in hours")
    parser.add_argument("--headless", action="store_true", help="Run browser in headless mode")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging")
    parser.add_argument("--output-json", type=str, default=DEFAULT_OUTPUT_JSON, help="JSON output file")
    parser.add_argument("--output-csv", type=str, default=DEFAULT_OUTPUT_CSV, help="CSV output file")
    parser.add_argument("--db-path", type=str, default=DEFAULT_DB_PATH, help="SQLite DB path")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    if args.debug:
        log.setLevel(logging.DEBUG)

    run_scraper(
        max_scrolls=args.max_scrolls,
        max_age_hours=args.max_age_hours,
        headless=args.headless,
        debug=args.debug,
        output_json=args.output_json,
        output_csv=args.output_csv,
        db_path=args.db_path,
    )
