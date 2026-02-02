"""
Moltbook Analysis Pipeline
==========================
Runs the entire analysis pipeline in sequence:
1. Scrape top posts from Moltbook
2. Run synthesis analysis on comments
3. Generate AI insights
4. Serve the report UI

Usage:
    python pipeline.py                    # Run full pipeline
    python pipeline.py --skip-scrape      # Skip scraping (use existing data)
    python pipeline.py --skip-serve       # Don't open the UI at the end
    python pipeline.py --posts 50         # Scrape only 50 posts
"""

import argparse
import asyncio
import sys

# Import main functions from each module
from scrape_top_posts import (
    get_top_posts,
    scrape_all_posts,
    merge_and_save,
    OUTPUT_DIR,
    MERGED_OUTPUT,
    DEFAULT_MAX_WORKERS,
    DEFAULT_WAIT_MINUTES,
)
from sentiment_analysis import run_analysis
from generate_insights import generate_all_insights
from serve_report import main as serve_main


def run_pipeline(
    skip_scrape=False,
    skip_synthesis=False,
    skip_insights=False,
    skip_serve=False,
    posts=100,
):
    """Run the complete Moltbook analysis pipeline."""

    print("\n" + "=" * 60)
    print("  🦞 MOLTBOOK ANALYSIS PIPELINE")
    print("=" * 60)
    if not skip_scrape:
        print(f"  Posts to scrape: {posts}")

    # Step 1: Scrape top posts
    if not skip_scrape:
        print("\n" + "=" * 60)
        print("  STEP 1/4: Scraping Top Posts")
        print("=" * 60)
        try:
            OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
            fetched_posts = get_top_posts(limit=posts)
            if not fetched_posts:
                print("❌ No posts found. Cannot continue.")
                return
            results = scrape_all_posts(
                fetched_posts,
                max_workers=DEFAULT_MAX_WORKERS,
                wait_minutes=DEFAULT_WAIT_MINUTES,
                headless=True,
                save_dir=OUTPUT_DIR,
            )
            merge_and_save(results, MERGED_OUTPUT)
        except Exception as e:
            print(f"❌ Scraping failed: {e}")
            if not skip_synthesis:
                print("   Cannot continue without scraped data.")
                return
    else:
        print("\n⏭️  Skipping Step 1: Scraping (using existing data)")

    # Step 2: Run sentiment analysis
    if not skip_synthesis:
        print("\n" + "=" * 60)
        print("  STEP 2/4: Running Sentiment Analysis")
        print("=" * 60)
        try:
            asyncio.run(run_analysis())
        except Exception as e:
            print(f"❌ Sentiment analysis failed: {e}")
            if not skip_insights:
                print("   Cannot continue without analysis data.")
                return
    else:
        print("\n⏭️  Skipping Step 2: Sentiment Analysis (using existing data)")

    # Step 3: Generate AI insights
    if not skip_insights:
        print("\n" + "=" * 60)
        print("  STEP 3/4: Generating AI Insights")
        print("=" * 60)
        try:
            asyncio.run(generate_all_insights())
        except Exception as e:
            print(f"❌ Insights generation failed: {e}")
    else:
        print("\n⏭️  Skipping Step 3: AI Insights (using existing data)")

    # Step 4: Serve the report
    if not skip_serve:
        print("\n" + "=" * 60)
        print("  STEP 4/4: Serving Report UI")
        print("=" * 60)
        try:
            serve_main()
        except KeyboardInterrupt:
            print("\n\n🛑 Server stopped.")
    else:
        print("\n⏭️  Skipping Step 4: Serve UI")
        print("\n✅ Pipeline complete! Run 'python serve_report.py' to view results.")


def main():
    parser = argparse.ArgumentParser(
        description="Run the complete Moltbook analysis pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )

    parser.add_argument(
        "--skip-scrape",
        action="store_true",
        help="Skip scraping step (use existing scraped data)",
    )
    parser.add_argument(
        "--skip-synthesis",
        action="store_true",
        help="Skip synthesis analysis step",
    )
    parser.add_argument(
        "--skip-insights",
        action="store_true",
        help="Skip AI insights generation step",
    )
    parser.add_argument(
        "--skip-serve",
        action="store_true",
        help="Don't start the report server at the end",
    )
    parser.add_argument(
        "--posts",
        type=int,
        default=100,
        help="Number of posts to scrape (default: 100)",
    )

    args = parser.parse_args()

    run_pipeline(
        skip_scrape=args.skip_scrape,
        skip_synthesis=args.skip_synthesis,
        skip_insights=args.skip_insights,
        skip_serve=args.skip_serve,
        posts=args.posts,
    )


if __name__ == "__main__":
    main()
