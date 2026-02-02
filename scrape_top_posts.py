"""
Moltbook Top Posts Scraper
==========================
Scrapes the top 100 posts from Moltbook with their comments.
Uses 10 concurrent browser windows for speed.

Usage:
    python scrape_top_posts.py                # Scrape 100 posts (default)
    python scrape_top_posts.py --posts 50     # Scrape 50 posts
    python scrape_top_posts.py --workers 5    # Use 5 concurrent browsers
    python scrape_top_posts.py --no-headless  # Show browser windows
"""

import os
import sys
import json
import time
import argparse
import threading
from pathlib import Path
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from selenium import webdriver
from selenium.webdriver.chrome.options import Options
from selenium.webdriver.common.by import By

# ============================================================================
# CONFIGURATION
# ============================================================================

MOLTBOOK_API_BASE = "https://www.moltbook.com/api/v1"

DEFAULT_MAX_POSTS = 100
DEFAULT_MAX_WORKERS = 10
DEFAULT_WAIT_MINUTES = 5

OUTPUT_DIR = Path("pipeline_output") / "comments"

print_lock = threading.Lock()


def safe_print(message):
    """Thread-safe print function."""
    with print_lock:
        print(message, flush=True)


# ============================================================================
# SCRAPING FUNCTIONS
# ============================================================================


def get_top_posts(limit=100):
    """Fetch top posts from Moltbook API."""
    print(f"\n{'='*60}")
    print(f"Fetching top {limit} posts from Moltbook API...")
    print(f"{'='*60}")

    url = f"{MOLTBOOK_API_BASE}/posts"
    params = {"limit": limit, "sort": "top"}

    try:
        response = requests.get(url, params=params, timeout=30)
        response.raise_for_status()
        data = response.json()
        posts = data.get("posts", [])
        print(f"✓ Fetched {len(posts)} posts")
        return posts
    except Exception as e:
        print(f"✗ Error fetching posts: {e}")
        return []


def create_driver(headless=True):
    """Create a Chrome WebDriver instance."""
    options = Options()
    if headless:
        options.add_argument("--headless=new")
    options.add_argument("--no-sandbox")
    options.add_argument("--disable-dev-shm-usage")
    options.add_argument("--disable-gpu")
    options.add_argument("--window-size=1920,1080")
    options.add_argument("--disable-blink-features=AutomationControlled")
    options.add_experimental_option("excludeSwitches", ["enable-automation"])
    options.add_argument(
        "user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )

    driver = webdriver.Chrome(options=options)
    return driver


def scrape_single_post(post, wait_minutes=5, headless=True, save_dir=None):
    """Scrape comments from a single post using Selenium."""
    post_id = post["id"]
    title = (post.get("title") or "Untitled")[:40]

    safe_print(f"[{title}...] Starting...")

    driver = create_driver(headless=headless)

    try:
        url = f"https://www.moltbook.com/post/{post_id}"
        driver.get(url)

        # Wait for comments to load
        wait_seconds = wait_minutes * 60
        start_time = time.time()
        user_link_count = 0

        while time.time() - start_time < wait_seconds:
            elapsed = int(time.time() - start_time)

            user_links = driver.find_elements(By.CSS_SELECTOR, 'a[href*="/u/"]')
            new_count = len(user_links)

            if new_count > user_link_count:
                user_link_count = new_count
                safe_print(f"[{title}...] {elapsed}s: {user_link_count} comments found")

            # Scroll to trigger lazy loading
            driver.execute_script("window.scrollTo(0, document.body.scrollHeight)")
            time.sleep(10)

            # Check if content is stable
            if elapsed > 60 and user_link_count > 10:
                time.sleep(5)
                new_links = driver.find_elements(By.CSS_SELECTOR, 'a[href*="/u/"]')
                if len(new_links) == user_link_count:
                    safe_print(f"[{title}...] Content stable after {elapsed}s")
                    break

        # Extract comments
        comments = driver.execute_script(
            """
            const comments = [];
            const seen = new Set();
            const mainContent = document.querySelector('main') || document.body;
            const allDivs = mainContent.querySelectorAll('div');
            
            allDivs.forEach(div => {
                const userLink = div.querySelector('a[href*="/u/"]');
                if (!userLink) return;
                
                const author = userLink.textContent.trim();
                if (!author || author.length < 2 || author.startsWith('m/')) return;
                
                const fullText = div.textContent || '';
                if (fullText.length < 20 || fullText.length > 5000) return;
                
                let commentText = '';
                const paragraphs = div.querySelectorAll('p');
                if (paragraphs.length > 0) {
                    commentText = Array.from(paragraphs).map(p => p.textContent.trim()).join(' ');
                }
                
                if (!commentText || commentText.length < 10) {
                    commentText = fullText
                        .replace(/\\d+[smhd]\\s*ago/gi, '')
                        .replace(/u\\/[\\w_]+/g, '')
                        .replace(/m\\/[\\w]+/g, '')
                        .replace(/\\d+\\s*(upvote|downvote|comment|share)/gi, '')
                        .replace(/Share/g, '')
                        .trim();
                }
                
                commentText = commentText.replace(/\\s+/g, ' ').trim();
                
                if (commentText.length < 15) return;
                if (/^[\\d\\s•]+$/.test(commentText)) return;
                
                const key = (author + ':' + commentText.substring(0, 100)).toLowerCase();
                if (seen.has(key)) return;
                seen.add(key);
                
                comments.push({
                    author: author,
                    content: commentText.substring(0, 3000)
                });
            });
            
            return comments;
        """
        )

        safe_print(f"[{title}...] ✓ Extracted {len(comments)} comments")

        result = {
            "post_id": post_id,
            "title": post.get("title", ""),
            "url": url,
            "comments": comments,
            "comment_count": len(comments),
            "success": True,
            "scraped_at": datetime.now().isoformat(),
        }

        # Save individual file
        if save_dir:
            save_path = Path(save_dir) / f"comments_{post_id}.json"
            with open(save_path, "w", encoding="utf-8") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)

        return result

    except Exception as e:
        safe_print(f"[{title}...] ✗ Error: {e}")
        return {
            "post_id": post_id,
            "title": post.get("title", ""),
            "comments": [],
            "comment_count": 0,
            "success": False,
            "error": str(e),
            "scraped_at": datetime.now().isoformat(),
        }
    finally:
        driver.quit()


def scrape_all_posts(
    posts, max_workers=10, wait_minutes=5, headless=True, save_dir=None
):
    """Scrape multiple posts in parallel."""
    results = []

    print(f"\n{'='*60}")
    print(f"Scraping {len(posts)} posts with {max_workers} concurrent browsers")
    print(f"Wait time per page: {wait_minutes} minutes")
    print(f"{'='*60}\n")

    start_time = time.time()

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_post = {
            executor.submit(
                scrape_single_post, post, wait_minutes, headless, save_dir
            ): post
            for post in posts
        }

        for future in as_completed(future_to_post):
            try:
                result = future.result()
                results.append(result)

                done = len(results)
                total = len(posts)
                pct = (done / total) * 100
                safe_print(f"📊 Progress: {done}/{total} ({pct:.1f}%)")

            except Exception as e:
                post = future_to_post[future]
                safe_print(f"Exception for post {post['id']}: {e}")
                results.append(
                    {
                        "post_id": post["id"],
                        "title": post.get("title", ""),
                        "comments": [],
                        "success": False,
                        "error": str(e),
                    }
                )

    elapsed = time.time() - start_time

    # Summary
    print(f"\n{'='*60}")
    print("SCRAPING COMPLETE")
    print(f"{'='*60}")
    successful = [r for r in results if r["success"]]
    total_comments = sum(len(r["comments"]) for r in results)
    print(f"✓ Successful: {len(successful)}/{len(results)}")
    print(f"✓ Total comments: {total_comments:,}")
    print(f"✓ Time: {elapsed/60:.1f} minutes")


def main():
    parser = argparse.ArgumentParser(
        description="Scrape top posts from Moltbook",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--posts",
        type=int,
        default=DEFAULT_MAX_POSTS,
        help=f"Number of posts to scrape (default: {DEFAULT_MAX_POSTS})",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help=f"Concurrent browsers (default: {DEFAULT_MAX_WORKERS})",
    )
    parser.add_argument(
        "--wait",
        type=int,
        default=DEFAULT_WAIT_MINUTES,
        help=f"Minutes to wait per page (default: {DEFAULT_WAIT_MINUTES})",
    )
    parser.add_argument(
        "--no-headless", action="store_true", help="Show browser windows"
    )

    args = parser.parse_args()

    print("\n" + "=" * 60)
    print("  🦞 MOLTBOOK TOP POSTS SCRAPER")
    print("=" * 60)
    print(f"Posts: {args.posts}")
    print(f"Workers: {args.workers}")
    print(f"Wait: {args.wait} min/page")
    print("=" * 60)

    # Create output directory (including parent)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Fetch posts
    posts = get_top_posts(limit=args.posts)
    if not posts:
        print("✗ No posts found. Exiting.")
        sys.exit(1)

    # Scrape
    scrape_all_posts(
        posts,
        max_workers=args.workers,
        wait_minutes=args.wait,
        headless=not args.no_headless,
        save_dir=OUTPUT_DIR,
    )

    print("\n✅ Done!")


if __name__ == "__main__":
    main()
