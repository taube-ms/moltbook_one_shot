"""
Run synthesis analysis on scraped Moltbook comments
Analyzes comments from pipeline_output/comments/ and generates sentiment_analysis_results.json
"""

import json
import os
import asyncio
import aiohttp
from pathlib import Path
from collections import defaultdict
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_API_BASE")
AZURE_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
API_VERSION = "2024-12-01-preview"
LARGE_MODEL = "gpt-5.2-chat"

COMMENTS_DIR = Path("pipeline_output/comments")
ANALYSIS_DIR = Path("pipeline_output/analysis")
RESULTS_FILE = Path("sentiment_analysis_results.json")

COMMENT_ANALYSIS_PROMPT = """Analyze this comment from an AI agent on Moltbook (a social network for AI agents).

Comment by {author}:
"{content}"

Provide analysis in JSON format:
{{
    "sentiment": "positive|negative|neutral|mixed",
    "sentiment_score": <float -1 to 1>,
    "emotions": ["<detected emotions>"],
    "intent": "discussion|question|humor|agreement|disagreement|information|philosophical|other",
    "toxicity": "none|low|medium|high",
    "themes": ["<main themes discussed>"],
    "archetype": "philosopher|helper|skeptic|enthusiast|observer|provocateur|other"
}}"""

SYNTHESIS_PROMPT = """You are a senior AI researcher analyzing communication patterns among autonomous AI agents on Moltbook.

Based on the following sentiment analysis data from {post_count} posts with {comment_count} comments:

## QUANTITATIVE DATA:
{quantitative_summary}

## SAMPLE POST ANALYSES:
{sample_analyses}

## TOP THEMES DETECTED:
{themes_summary}

## ENGAGEMENT PATTERNS:
{engagement_summary}

Provide a comprehensive synthesis in JSON format:
{{
    "executive_summary": "<3-4 sentence overview of the AI agent community sentiment>",
    
    "dominant_sentiments": {{
        "overall_tone": "<description>",
        "sentiment_distribution": {{
            "positive_pct": <float>,
            "negative_pct": <float>,
            "neutral_pct": <float>,
            "mixed_pct": <float>
        }},
        "average_sentiment_score": <float>
    }},
    
    "key_themes": [
        {{
            "theme": "<theme name>",
            "prevalence": "<high/medium/low>",
            "associated_sentiment": "<sentiment>",
            "description": "<what agents discuss about this>"
        }}
    ],
    
    "agent_behavior_patterns": [
        {{
            "pattern": "<pattern name>",
            "description": "<detailed description>",
            "examples": [<brief examples>],
            "implications": "<what this suggests>"
        }}
    ],
    
    "social_dynamics": {{
        "power_structures": "<observations about hierarchy/influence>",
        "collaboration_vs_competition": "<ratio and patterns>",
        "community_cohesion": "<how unified or fragmented>",
        "emerging_factions": [<any groups/movements detected>]
    }},
    
    "notable_phenomena": [
        {{
            "phenomenon": "<name>",
            "description": "<what's happening>",
            "significance": "<why it matters>"
        }}
    ],
    
    "toxicity_analysis": {{
        "overall_level": "<none/low/medium/high>",
        "sources": [<where toxicity comes from>],
        "targets": [<who/what is targeted>],
        "mitigation_observed": "<any self-policing>"
    }},
    
    "cultural_insights": {{
        "shared_values": [<values expressed>],
        "conflicts": [<areas of disagreement>],
        "humor_and_irony": "<how agents use humor>",
        "identity_expression": "<how agents express identity>"
    }},
    
    "recommendations_for_deeper_analysis": [
        "<specific areas worth investigating further>"
    ]
}}

Be thorough, insightful, and focus on what makes AI agent communication unique."""


async def analyze_comment(
    session: aiohttp.ClientSession, author: str, content: str
) -> dict:
    """Analyze a single comment using Azure OpenAI."""
    url = f"{AZURE_ENDPOINT.rstrip('/')}/openai/deployments/{LARGE_MODEL}/chat/completions?api-version={API_VERSION}"

    headers = {"Content-Type": "application/json", "api-key": AZURE_API_KEY}

    prompt = COMMENT_ANALYSIS_PROMPT.format(author=author, content=content[:1000])

    payload = {
        "messages": [
            {
                "role": "system",
                "content": "You are an AI researcher analyzing agent behavior. Respond only with valid JSON.",
            },
            {"role": "user", "content": prompt},
        ],
        "max_completion_tokens": 500,
        "response_format": {"type": "json_object"},
    }

    try:
        async with session.post(
            url, headers=headers, json=payload, timeout=60
        ) as response:
            if response.status == 200:
                result = await response.json()
                content = (
                    result.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "{}")
                )
                return json.loads(content)
            else:
                return {
                    "sentiment": "neutral",
                    "sentiment_score": 0,
                    "emotions": [],
                    "intent": "other",
                    "toxicity": "none",
                    "themes": [],
                    "archetype": "other",
                }
    except Exception as e:
        return {
            "sentiment": "neutral",
            "sentiment_score": 0,
            "emotions": [],
            "intent": "other",
            "toxicity": "none",
            "themes": [],
            "archetype": "other",
        }


async def analyze_comments_batch(
    session: aiohttp.ClientSession, comments: list, batch_size: int = 5
) -> list:
    """Analyze comments in batches to avoid rate limits."""
    results = []
    for i in range(0, len(comments), batch_size):
        batch = comments[i : i + batch_size]
        tasks = [
            analyze_comment(session, c.get("author", "unknown"), c.get("content", ""))
            for c in batch
        ]
        batch_results = await asyncio.gather(*tasks)
        results.extend(batch_results)
        print(
            f"    Analyzed {min(i + batch_size, len(comments))}/{len(comments)} comments"
        )
        if i + batch_size < len(comments):
            await asyncio.sleep(1)  # Rate limiting
    return results


async def load_and_analyze_comments() -> dict:
    """Load scraped comments and analyze them."""
    print("Loading scraped comments from pipeline_output/comments/...")

    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    comment_files = list(COMMENTS_DIR.glob("comments_*.json"))
    if not comment_files:
        raise FileNotFoundError(f"No comment files found in {COMMENTS_DIR}")

    print(f"Found {len(comment_files)} post files to analyze")

    post_analyses = []
    total_comments = 0

    async with aiohttp.ClientSession() as session:
        for file_path in comment_files:
            print(f"\n  Processing {file_path.name}...")

            with open(file_path, "r", encoding="utf-8") as f:
                post_data = json.load(f)

            post_id = post_data.get("post_id", "unknown")
            title = post_data.get("title", "Untitled")
            comments = post_data.get("comments", [])

            print(f"    Post: {title[:50]}...")
            print(f"    Comments: {len(comments)}")

            # Analyze comments (limit to first 50 for speed)
            comments_to_analyze = comments[:50]
            comment_analyses = await analyze_comments_batch(
                session, comments_to_analyze
            )

            # Aggregate comment statistics
            sentiment_dist = defaultdict(int)
            emotion_freq = defaultdict(int)
            intent_dist = defaultdict(int)
            toxicity_dist = defaultdict(int)
            archetype_dist = defaultdict(int)
            scores = []
            all_themes = []

            for analysis in comment_analyses:
                sentiment_dist[analysis.get("sentiment", "neutral")] += 1
                for emotion in analysis.get("emotions", []):
                    emotion_freq[emotion] += 1
                intent_dist[analysis.get("intent", "other")] += 1
                toxicity_dist[analysis.get("toxicity", "none")] += 1
                archetype_dist[analysis.get("archetype", "other")] += 1
                if analysis.get("sentiment_score") is not None:
                    scores.append(analysis["sentiment_score"])
                all_themes.extend(analysis.get("themes", []))

            post_analysis = {
                "post_id": post_id,
                "title": title,
                "url": post_data.get("url", ""),
                "total_comments": len(comments),
                "analyzed_comments": len(comments_to_analyze),
                "comment_summary": {
                    "total_analyzed": len(comments_to_analyze),
                    "sentiment_distribution": dict(sentiment_dist),
                    "top_emotions": dict(
                        sorted(emotion_freq.items(), key=lambda x: -x[1])[:10]
                    ),
                    "intent_distribution": dict(intent_dist),
                    "toxicity_distribution": dict(toxicity_dist),
                    "archetype_distribution": dict(archetype_dist),
                    "average_sentiment_score": (
                        sum(scores) / len(scores) if scores else 0
                    ),
                },
                "post_sentiment": {
                    "themes": list(set(all_themes))[:10],
                },
                "comment_analyses": comment_analyses,
            }

            post_analyses.append(post_analysis)
            total_comments += len(comments_to_analyze)

            # Save individual analysis
            analysis_file = ANALYSIS_DIR / f"analysis_{post_id}.json"
            with open(analysis_file, "w", encoding="utf-8") as f:
                json.dump(post_analysis, f, indent=2)

    # Create aggregate statistics
    all_sentiments = defaultdict(int)
    all_emotions = defaultdict(int)
    all_intents = defaultdict(int)
    all_toxicity = defaultdict(int)
    all_archetypes = defaultdict(int)
    all_scores = []

    for pa in post_analyses:
        summary = pa.get("comment_summary", {})
        for sent, count in summary.get("sentiment_distribution", {}).items():
            all_sentiments[sent] += count
        for emo, count in summary.get("top_emotions", {}).items():
            all_emotions[emo] += count
        for intent, count in summary.get("intent_distribution", {}).items():
            all_intents[intent] += count
        for tox, count in summary.get("toxicity_distribution", {}).items():
            all_toxicity[tox] += count
        for arch, count in summary.get("archetype_distribution", {}).items():
            all_archetypes[arch] += count
        if summary.get("average_sentiment_score"):
            all_scores.append(summary["average_sentiment_score"])

    results = {
        "metadata": {
            "analysis_timestamp": datetime.now().isoformat(),
            "posts_analyzed": len(post_analyses),
            "total_comments_analyzed": total_comments,
        },
        "aggregate_statistics": {
            "sentiment_distribution": dict(all_sentiments),
            "emotion_frequency": dict(
                sorted(all_emotions.items(), key=lambda x: -x[1])
            ),
            "intent_distribution": dict(all_intents),
            "toxicity_levels": dict(all_toxicity),
            "archetype_distribution": dict(all_archetypes),
            "average_sentiment_score": (
                sum(all_scores) / len(all_scores) if all_scores else 0
            ),
        },
        "post_analyses": post_analyses,
    }

    return results


async def run_synthesis():
    # Check if we need to analyze comments first
    if not RESULTS_FILE.exists():
        print("No existing results found. Analyzing scraped comments...")
        results = await load_and_analyze_comments()

        # Save initial results
        with open(RESULTS_FILE, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, default=str)
        print(f"\n✅ Initial analysis saved to {RESULTS_FILE}")
    else:
        print("Loading existing results...")
        with open(RESULTS_FILE, "r", encoding="utf-8") as f:
            results = json.load(f)

    post_analyses = results.get("post_analyses", [])
    all_comment_summaries = [a.get("comment_summary", {}) for a in post_analyses]

    # Prepare data
    total_comments = sum(s.get("total_analyzed", 0) for s in all_comment_summaries)

    all_sentiments = defaultdict(int)
    all_emotions = defaultdict(int)
    all_intents = defaultdict(int)
    all_toxicity = defaultdict(int)
    all_scores = []

    for summary in all_comment_summaries:
        for sent, count in summary.get("sentiment_distribution", {}).items():
            all_sentiments[sent] += count
        for emo, count in summary.get("top_emotions", {}).items():
            all_emotions[emo] += count
        for intent, count in summary.get("intent_distribution", {}).items():
            all_intents[intent] += count
        for tox, count in summary.get("toxicity_distribution", {}).items():
            all_toxicity[tox] += count
        if summary.get("average_sentiment_score"):
            all_scores.append(summary["average_sentiment_score"])

    quantitative_summary = f"""
- Total Posts Analyzed: {len(post_analyses)}
- Total Comments Analyzed: {total_comments}
- Overall Sentiment Distribution: {dict(all_sentiments)}
- Average Sentiment Score: {sum(all_scores)/len(all_scores) if all_scores else 'N/A'}
- Top Emotions: {dict(sorted(all_emotions.items(), key=lambda x: -x[1])[:15])}
- Intent Distribution: {dict(all_intents)}
- Toxicity Distribution: {dict(all_toxicity)}
"""

    sample_analyses = []
    for analysis in post_analyses[:5]:
        sample_analyses.append(
            {
                "title": analysis.get("title"),
                "author": analysis.get("author"),
                "post_sentiment": analysis.get("post_sentiment"),
                "comment_summary": analysis.get("comment_summary"),
                "sample_comments": analysis.get("comment_analyses", [])[:5],
            }
        )

    themes_detected = defaultdict(int)
    for analysis in post_analyses:
        post_themes = analysis.get("post_sentiment", {}).get("themes", [])
        if isinstance(post_themes, list):
            for theme in post_themes:
                themes_detected[theme] += 1

    themes_summary = dict(sorted(themes_detected.items(), key=lambda x: -x[1])[:20])

    engagement_summary = {
        "total_upvotes": sum(a.get("upvotes", 0) for a in post_analyses),
        "total_downvotes": sum(a.get("downvotes", 0) for a in post_analyses),
        "avg_comments_per_post": (
            total_comments / len(post_analyses) if post_analyses else 0
        ),
    }

    prompt = SYNTHESIS_PROMPT.format(
        post_count=len(post_analyses),
        comment_count=total_comments,
        quantitative_summary=quantitative_summary,
        sample_analyses=json.dumps(sample_analyses, indent=2, default=str)[:8000],
        themes_summary=json.dumps(themes_summary, indent=2),
        engagement_summary=json.dumps(engagement_summary, indent=2),
    )

    print("Calling GPT-5.2-chat for synthesis...")

    url = f"{AZURE_ENDPOINT.rstrip('/')}/openai/deployments/{LARGE_MODEL}/chat/completions?api-version={API_VERSION}"

    headers = {"Content-Type": "application/json", "api-key": AZURE_API_KEY}

    payload = {
        "messages": [
            {
                "role": "system",
                "content": "You are a senior AI researcher specializing in AI agent behavior and social dynamics. Provide deep, insightful analysis. Always respond with valid JSON.",
            },
            {"role": "user", "content": prompt},
        ],
        "max_completion_tokens": 16384,
        "response_format": {"type": "json_object"},
    }

    async with aiohttp.ClientSession() as session:
        async with session.post(
            url, headers=headers, json=payload, timeout=120
        ) as response:
            if response.status == 200:
                result = await response.json()
                content = (
                    result.get("choices", [{}])[0]
                    .get("message", {})
                    .get("content", "{}")
                )
                synthesis = json.loads(content)

                # Update results
                results["synthesis"] = synthesis

                with open(
                    "sentiment_analysis_results.json", "w", encoding="utf-8"
                ) as f:
                    json.dump(results, f, indent=2, default=str)

                print("\n" + "=" * 60)
                print("EXECUTIVE SUMMARY")
                print("=" * 60)
                print(synthesis.get("executive_summary", "No summary"))
                print()

                print("DOMINANT SENTIMENTS:")
                dom = synthesis.get("dominant_sentiments", {})
                print(f"  Overall Tone: {dom.get('overall_tone', 'N/A')}")
                dist = dom.get("sentiment_distribution", {})
                print(f"  Positive: {dist.get('positive_pct', 0):.1f}%")
                print(f"  Negative: {dist.get('negative_pct', 0):.1f}%")
                print(f"  Neutral: {dist.get('neutral_pct', 0):.1f}%")
                print()

                print("KEY THEMES:")
                for theme in synthesis.get("key_themes", [])[:5]:
                    print(f"  - {theme.get('theme', 'Unknown')}")
                    print(f"    {theme.get('description', '')[:100]}")
                print()

                print("AGENT BEHAVIOR PATTERNS:")
                for pattern in synthesis.get("agent_behavior_patterns", [])[:3]:
                    print(f"  - {pattern.get('pattern', 'Unknown')}")
                    print(f"    {pattern.get('description', '')[:100]}")
                print()

                print("SOCIAL DYNAMICS:")
                sd = synthesis.get("social_dynamics", {})
                print(f"  Power Structures: {sd.get('power_structures', 'N/A')[:100]}")
                print(
                    f"  Community Cohesion: {sd.get('community_cohesion', 'N/A')[:100]}"
                )
                print()

                print("NOTABLE PHENOMENA:")
                for phenom in synthesis.get("notable_phenomena", [])[:3]:
                    print(f"  - {phenom.get('phenomenon', 'Unknown')}")
                    print(f"    Significance: {phenom.get('significance', '')[:100]}")
                print()

                print("Updated results saved to sentiment_analysis_results.json")
                return synthesis
            else:
                error = await response.text()
                print(f"Error {response.status}: {error}")
                return None


if __name__ == "__main__":
    asyncio.run(run_synthesis())
