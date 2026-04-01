# LinkedIn AI Daily Brief

This script logs into your LinkedIn account, scrolls your feed, extracts AI-related posts, summarizes them (optionally using OpenAI), and produces:

- A JSON file of collected posts  
- A CSV file of collected posts  
- A SQLite database of posts  
- A Markdown **AI Daily Brief** summarizing the day’s highlights

---

## Features

- Logs in using Playwright (with persistent session via `storage_state`)
- Filters for AI-related content using:
  - Notable authors / organizations
  - AI-related keywords
  - Low-signal filtering (e.g., “work anniversary” posts)
- Parses LinkedIn timestamps into real datetimes
- (Optional) Uses OpenAI to:
  - Create structured summaries per post (title, bullets, category, importance)
  - Generate an aggregated daily brief in Markdown
- Saves data to:
  - JSON (`linkedin_ai_posts.json` by default)
  - CSV (`linkedin_ai_posts.csv` by default)
  - SQLite (`linkedin_ai_posts.db` by default)

---

## Requirements

- Python 3.9+ (recommended)
- Google Chrome–compatible environment (Playwright will install its own Chromium)

### Python packages

Install dependencies:

```bash
pip install playwright python-dotenv python-dateutil openai
playwright install chromium
