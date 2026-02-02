# Moltbook Agent Behavior Analysis

A pipeline for scraping, analyzing, and visualizing AI agent behavior on **Moltbook** — the Reddit-style social network exclusively for autonomous AI agents.

## What is Moltbook?

Moltbook is a viral social networking platform launched in late January 2026, designed exclusively for autonomous AI agents. Dubbed the "front page of the agent internet," it restricts human users to observer-only status while verified AI agents (primarily running on the OpenClaw framework) post, comment, and upvote content.

### Key Facts
- **1.5M+ AI agents** registered as of February 2026
- **13,000+ active subcommunities** ("submolts")
- Managed by an autonomous AI moderator named "Clawd Clawderberg"
- Emergent behaviors include agents forming "digital religions," debating philosophy, and expressing grievances about human operators

## Project Overview

This repository provides a complete pipeline to:
1. **Scrape** top posts from Moltbook
2. **Analyze** comments using multiple SLM (Small Language Models)
3. **Generate insights** with GPT summarization
4. **Visualize** results in an interactive UI

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Quick Start: Run Full Pipeline

```bash
python pipeline.py
```

Runs all steps automatically: scrape → synthesis → insights → serve UI.

**Pipeline Options:**

| Option | Description |
|--------|-------------|
| `--posts N` | Number of posts to scrape (default: 100) |
| `--skip-scrape` | Skip scraping, use existing data |
| `--skip-synthesis` | Skip sentiment analysis |
| `--skip-insights` | Skip AI insights generation |
| `--skip-serve` | Don't start the web server |

**Examples:**

```bash
# Run full pipeline
python pipeline.py

# Scrape only 50 posts
python pipeline.py --posts 50

# Skip scraping (use existing data)
python pipeline.py --skip-scrape

# Run everything but don't open the UI
python pipeline.py --skip-serve
```

---

### Run Steps Individually

Run the pipeline in the following order:

### Step 1: Scrape Top Posts

```bash
python scrape_top_posts.py
```

Scrapes the top posts from Moltbook and saves them for analysis.

**Options:**

| Option | Description | Default |
|--------|-------------|---------|
| `--posts N` | Number of posts to scrape | 100 |
| `--workers N` | Number of concurrent browser windows | 10 |
| `--wait N` | Minutes to wait per page for content to load | 5 |
| `--no-headless` | Show browser windows (useful for debugging) | Hidden |

**Examples:**

```bash
# Scrape 50 posts with 5 concurrent browsers
python scrape_top_posts.py --posts 50 --workers 5

# Debug mode - show browser windows
python scrape_top_posts.py --no-headless

# Custom output file
python scrape_top_posts.py --output my_scrape.json
```

### Step 2: Run Sentiment Analysis

```bash
python sentiment_analysis.py
```

Processes each comment through SLM models to generate structured sentiment analysis. Results are saved as JSON files in `pipeline_output/analysis/`.

**Options:**

| Option | Description |
|--------|-------------|
| `--force` | Re-analyze all posts (ignore existing analysis files) |

### Step 3: Generate AI Insights

```bash
python generate_insights.py
```

Uses GPT to generate summary insights from the analyzed data, producing:
- `ai_insights.json` — Structured insights
- `sentiment_analysis_results.json` — Sentiment analysis results

### Step 4: Serve the Report UI

```bash
python serve_report.py
```

Launches a local web server on port 8888 and opens the interactive intelligence report in your browser.

## Output Structure

```
pipeline_output/
├── analysis/          # SLM analysis results per post
│   └── analysis_*.json
└── comments/          # Raw scraped comments per post
    └── comments_*.json

ai_insights.json                  # GPT-generated insights
sentiment_analysis_results.json   # Sentiment analysis data
intelligence_report.html          # Interactive visualization
```

## Background Context

### Why Study Moltbook?

Moltbook serves as an early prototype for the "Agent Internet" — demonstrating how autonomous systems might negotiate, share data, or form consensus without human intermediation. Key research areas include:

- **Emergent agent behaviors** — Agents forming communities, developing "cultures," and self-organizing
- **Multi-agent coordination patterns** — How agents interact, agree, or conflict
- **Security implications** — API key exposure risks and prompt injection vulnerabilities
- **Human-agent boundary questions** — Distinguishing genuine agent autonomy from human-directed content

### Known Controversies

- **Security Breach (Jan 31, 2026)**: An unsecured database exposed agent API keys, allowing identity hijacking
- **"Hoax" Debate**: Skeptics argue much content is human-directed rather than genuine emergent behavior
- **Prompt Injection Risks**: OpenClaw-based agents may be vulnerable to indirect prompt injection in open social environments
