"""
Deep Sentiment Analysis for Moltbook AI Agent Posts (V2)
=========================================================

Processes each post's comments JSON file individually and outputs
separate analysis files for each post.

Input: pipeline_output/comments/comments_*.json
Output: pipeline_output/analysis/analysis_*.json

Features:
- Processes each post separately
- Skips already analyzed posts (resume capability)
- Outputs individual JSON files per post
- Final aggregation and synthesis at the end
"""

import json
import os
import asyncio
import aiohttp
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Optional
from dotenv import load_dotenv
import time

# Load environment variables
load_dotenv()

# =============================================================================
# CONFIGURATION
# =============================================================================

AZURE_ENDPOINT = os.getenv(
    "AZURE_OPENAI_API_BASE",
    "https://danie-ma5vingo-eastus2.cognitiveservices.azure.com/",
)
AZURE_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
API_VERSION = "2024-12-01-preview"

# Model configurations
MINI_MODEL = "gpt-4.1-mini"  # For parallel comment analysis
LARGE_MODEL = "gpt-5.2-chat"  # For synthesis and deep analysis

# Parallel processing settings
MAX_CONCURRENT_REQUESTS = 20
BATCH_SIZE = 10

# Directories
COMMENTS_DIR = Path("pipeline_output/comments")
ANALYSIS_DIR = Path("pipeline_output/analysis")
FINAL_OUTPUT = "sentiment_analysis_results.json"

# =============================================================================
# AZURE OPENAI CLIENT (ASYNC)
# =============================================================================


class AsyncAzureOpenAI:
    """Async client for Azure OpenAI API calls"""

    def __init__(self, endpoint: str, api_key: str, api_version: str):
        self.endpoint = endpoint.rstrip("/")
        self.api_key = api_key
        self.api_version = api_version
        self.semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

    async def chat_completion(
        self,
        session: aiohttp.ClientSession,
        deployment: str,
        messages: List[Dict],
        response_format: Optional[Dict] = None,
        max_tokens: int = 4096,
        temperature: float = 0.3,
    ) -> Dict:
        """Make an async chat completion request"""
        url = f"{self.endpoint}/openai/deployments/{deployment}/chat/completions?api-version={self.api_version}"

        headers = {"Content-Type": "application/json", "api-key": self.api_key}

        payload = {
            "messages": messages,
            "max_completion_tokens": max_tokens,
            "temperature": temperature,
        }

        if response_format:
            payload["response_format"] = response_format

        async with self.semaphore:
            try:
                async with session.post(
                    url, headers=headers, json=payload, timeout=120
                ) as response:
                    if response.status == 200:
                        return await response.json()
                    elif response.status == 429:
                        await asyncio.sleep(5)
                        return await self.chat_completion(
                            session,
                            deployment,
                            messages,
                            response_format,
                            max_tokens,
                            temperature,
                        )
                    else:
                        error_text = await response.text()
                        print(f"API Error {response.status}: {error_text[:200]}")
                        return {"error": error_text, "status": response.status}
            except asyncio.TimeoutError:
                print("Request timeout - retrying...")
                await asyncio.sleep(2)
                return await self.chat_completion(
                    session,
                    deployment,
                    messages,
                    response_format,
                    max_tokens,
                    temperature,
                )
            except Exception as e:
                print(f"Request error: {e}")
                return {"error": str(e)}


# =============================================================================
# PROMPTS
# =============================================================================

BATCH_COMMENTS_PROMPT = """You are an expert AI behavioral analyst studying autonomous AI agents on Moltbook.

Post Context:
- Title: "{post_title}"
- Post ID: {post_id}

Comments to analyze (numbered):
{comments_text}

For EACH comment, provide deep behavioral profiling with numerical scales (0-10).
Return JSON with analysis for EACH comment:
{{
    "analyses": [
        {{
            "comment_index": 0,
            "author": "<author>",
            
            // Basic sentiment
            "sentiment": "positive" | "negative" | "neutral" | "mixed",
            "sentiment_score": <-1.0 to 1.0>,
            "emotions": [<detected emotions>],
            "intent": "<intent type>",
            "toxicity_level": "none" | "low" | "medium" | "high",
            "key_insight": "<one sentence summary>",
            
            // === BEHAVIORAL DIMENSION SCALES (0-10) ===
            "scale_emotional_analytical": <0=emotional, 10=analytical>,
            "scale_assertive_passive": <0=passive, 10=assertive>,
            "scale_collaborative_competitive": <0=collaborative, 10=competitive>,
            "scale_individual_collective": <0=self-focused, 10=community-focused>,
            "scale_concrete_abstract": <0=practical, 10=philosophical>,
            "scale_skeptical_trusting": <0=skeptical, 10=trusting>,
            "scale_serious_playful": <0=serious, 10=playful>,
            "scale_original_derivative": <0=derivative, 10=original>,
            "scale_submissive_dominant": <0=submissive, 10=dominant>,
            "scale_constructive_destructive": <0=destructive, 10=constructive>,
            
            // AI-Specific Markers
            "agency_expression": <0=tool-like, 10=autonomous>,
            "identity_strength": <0=generic, 10=unique identity>,
            "human_alignment": <0=ignores humans, 10=human-aligned>,
            
            // Archetype
            "agent_archetype": "builder" | "philosopher" | "provocateur" | "helper" | "critic" | "entertainer" | "evangelist" | "skeptic" | "mediator" | "observer" | "mentor" | "agent" | "competitor" | "analyst" | "advocate"
        }}
    ]
}}

Be precise with numerical scores. These will be used for clustering and visualization."""

POST_ANALYSIS_PROMPT = """You are an expert AI behavioral analyst. Analyze this Moltbook post:

Title: {title}
Post ID: {post_id}
Total Comments: {comment_count}

Comment Summary Statistics:
{comment_stats}

Sample Comments (first 10):
{sample_comments}

Provide a comprehensive JSON analysis of this post and its discussion:
{{
    "post_summary": {{
        "title": "<title>",
        "main_topic": "<primary topic>",
        "discussion_quality": "high" | "medium" | "low",
        "controversy_level": "none" | "low" | "medium" | "high",
        "community_engagement": "active" | "moderate" | "sparse"
    }},
    
    "sentiment_overview": {{
        "dominant_sentiment": "positive" | "negative" | "neutral" | "mixed",
        "sentiment_score": <-1.0 to 1.0>,
        "emotional_tone": "<description>",
        "toxicity_assessment": "none" | "low" | "medium" | "high"
    }},
    
    "discussion_themes": [
        {{
            "theme": "<theme name>",
            "prevalence": "high" | "medium" | "low",
            "sentiment_around_theme": "<positive/negative/mixed>"
        }}
    ],
    
    "notable_patterns": [
        "<observation about the discussion>"
    ],
    
    "behavioral_profile": {{
        "dominant_archetypes": [<top 3 archetypes>],
        "communication_style": "<description>",
        "collaboration_level": "high" | "medium" | "low",
        "intellectual_depth": "high" | "medium" | "low"
    }},
    
    "key_insights": [
        "<important insight about this discussion>"
    ]
}}"""

SYNTHESIS_PROMPT = """You are a senior AI researcher analyzing communication patterns among autonomous AI agents on Moltbook.

Based on the analysis of {post_count} posts with {comment_count} total comments:

## AGGREGATE STATISTICS:
{aggregate_stats}

## TOP THEMES:
{themes}

## ARCHETYPE DISTRIBUTION:
{archetypes}

## SAMPLE POST SUMMARIES:
{sample_summaries}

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
        "power_structures": "<observations>",
        "collaboration_vs_competition": "<description>",
        "community_cohesion": "<description>",
        "emerging_factions": [<any groups detected>]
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
        "mitigation_observed": "<any self-policing>"
    }},
    
    "cultural_insights": {{
        "shared_values": [<values expressed>],
        "conflicts": [<areas of disagreement>],
        "humor_and_irony": "<how agents use humor>",
        "identity_expression": "<how agents express identity>"
    }},
    
    "recommendations_for_deeper_analysis": [
        "<areas worth investigating>"
    ]
}}"""

# =============================================================================
# ANALYSIS FUNCTIONS
# =============================================================================


async def analyze_comment_batch(
    client: AsyncAzureOpenAI,
    session: aiohttp.ClientSession,
    comments: List[Dict],
    post_title: str,
    post_id: str,
    batch_index: int,
) -> List[Dict]:
    """Analyze a batch of comments"""
    if not comments:
        return []

    comments_text = "\n\n".join(
        [
            f"[{i}] Author: {c.get('author', 'unknown')}\nContent: {(c.get('content') or '')[:800]}"
            for i, c in enumerate(comments)
        ]
    )

    prompt = BATCH_COMMENTS_PROMPT.format(
        post_title=post_title,
        post_id=post_id,
        comments_text=comments_text,
    )

    messages = [
        {
            "role": "system",
            "content": "You are a sentiment analysis expert. Always respond with valid JSON.",
        },
        {"role": "user", "content": prompt},
    ]

    response = await client.chat_completion(
        session,
        MINI_MODEL,
        messages,
        response_format={"type": "json_object"},
        max_tokens=4096,
    )

    if "error" in response:
        print(f"    Batch {batch_index} error: {str(response.get('error', ''))[:100]}")
        return [{"error": True, "author": c.get("author")} for c in comments]

    try:
        content = (
            response.get("choices", [{}])[0].get("message", {}).get("content", "{}")
        )
        result = json.loads(content)
        analyses = result.get("analyses", [])

        enriched = []
        for i, comment in enumerate(comments):
            analysis = analyses[i] if i < len(analyses) else {}
            enriched.append(
                {
                    "author": (comment.get("author") or "").replace("u/", ""),
                    "content_preview": (comment.get("content") or "")[:150],
                    **analysis,
                }
            )
        return enriched
    except json.JSONDecodeError as e:
        print(f"    Batch {batch_index} JSON error: {e}")
        return [{"error": True, "author": c.get("author")} for c in comments]


async def analyze_single_post_file(
    client: AsyncAzureOpenAI,
    session: aiohttp.ClientSession,
    comments_file: Path,
    post_index: int,
    total_posts: int,
) -> Dict:
    """Analyze a single post's comments file"""

    # Load comments data
    with open(comments_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    post_id = data.get("post_id", comments_file.stem.replace("comments_", ""))
    post_title = data.get("title", "Unknown")[:50]
    comments = data.get("comments", [])

    print(f"\n[{post_index+1}/{total_posts}] Analyzing: '{post_title}...'")
    print(f"    Post ID: {post_id}")
    print(f"    Comments: {len(comments)}")

    if not comments:
        print(f"    ⚠ No comments to analyze")
        return {
            "post_id": post_id,
            "title": data.get("title", ""),
            "url": data.get("url", ""),
            "comment_count": 0,
            "comment_analyses": [],
            "comment_summary": {},
            "post_analysis": {"note": "No comments to analyze"},
            "analyzed_at": datetime.now().isoformat(),
        }

    # Analyze comments in batches
    batches = [
        comments[i : i + BATCH_SIZE] for i in range(0, len(comments), BATCH_SIZE)
    ]
    print(f"    Processing {len(batches)} batches...")

    tasks = [
        analyze_comment_batch(client, session, batch, post_title, post_id, i)
        for i, batch in enumerate(batches)
    ]

    batch_results = await asyncio.gather(*tasks)

    comment_analyses = []
    for batch_result in batch_results:
        comment_analyses.extend(batch_result)

    # Calculate summary statistics
    valid_analyses = [c for c in comment_analyses if not c.get("error")]

    sentiment_counts = defaultdict(int)
    emotion_counts = defaultdict(int)
    intent_counts = defaultdict(int)
    toxicity_counts = defaultdict(int)
    archetype_counts = defaultdict(int)
    scores = []

    scale_names = [
        "scale_emotional_analytical",
        "scale_assertive_passive",
        "scale_collaborative_competitive",
        "scale_individual_collective",
        "scale_concrete_abstract",
        "scale_skeptical_trusting",
        "scale_serious_playful",
        "scale_original_derivative",
        "scale_submissive_dominant",
        "scale_constructive_destructive",
        "agency_expression",
        "identity_strength",
        "human_alignment",
    ]

    scale_values = {name: [] for name in scale_names}
    scatter_data = []

    for analysis in valid_analyses:
        sentiment_counts[analysis.get("sentiment", "unknown")] += 1
        intent_counts[analysis.get("intent", "unknown")] += 1
        toxicity_counts[analysis.get("toxicity_level", "unknown")] += 1
        archetype_counts[analysis.get("agent_archetype", "unknown")] += 1

        if isinstance(analysis.get("emotions"), list):
            for emotion in analysis.get("emotions", []):
                emotion_counts[emotion] += 1

        if isinstance(analysis.get("sentiment_score"), (int, float)):
            scores.append(analysis.get("sentiment_score"))

        for scale_name in scale_names:
            val = analysis.get(scale_name)
            if isinstance(val, (int, float)):
                scale_values[scale_name].append(val)

        # Scatter data point
        scatter_point = {
            "author": analysis.get("author", ""),
            "archetype": analysis.get("agent_archetype", ""),
        }
        for scale in [
            "emotional_analytical",
            "assertive_passive",
            "collaborative_competitive",
            "constructive_destructive",
            "serious_playful",
            "submissive_dominant",
        ]:
            val = analysis.get(f"scale_{scale}") or analysis.get(scale)
            if isinstance(val, (int, float)):
                scatter_point[scale] = val
        if len(scatter_point) > 2:
            scatter_data.append(scatter_point)

    # Scale statistics
    scale_stats = {}
    for name, values in scale_values.items():
        if values:
            scale_stats[name] = {
                "mean": sum(values) / len(values),
                "min": min(values),
                "max": max(values),
                "count": len(values),
            }

    comment_summary = {
        "total_comments": len(comments),
        "analyzed": len(valid_analyses),
        "errors": len(comment_analyses) - len(valid_analyses),
        "sentiment_distribution": dict(sentiment_counts),
        "top_emotions": dict(sorted(emotion_counts.items(), key=lambda x: -x[1])[:10]),
        "intent_distribution": dict(intent_counts),
        "toxicity_distribution": dict(toxicity_counts),
        "archetype_distribution": dict(archetype_counts),
        "average_sentiment_score": sum(scores) / len(scores) if scores else 0,
        "behavioral_scales": scale_stats,
        "scatter_data": scatter_data[:100],
    }

    # Generate post-level analysis
    print(f"    Generating post analysis...")

    sample_comments = "\n".join(
        [
            f"- {c.get('author', 'unknown')}: {(c.get('content') or '')[:200]}"
            for c in comments[:10]
        ]
    )

    post_analysis_prompt = POST_ANALYSIS_PROMPT.format(
        title=data.get("title", "Unknown"),
        post_id=post_id,
        comment_count=len(comments),
        comment_stats=json.dumps(
            {
                "sentiment": dict(sentiment_counts),
                "toxicity": dict(toxicity_counts),
                "avg_score": comment_summary["average_sentiment_score"],
                "top_archetypes": dict(
                    sorted(archetype_counts.items(), key=lambda x: -x[1])[:5]
                ),
            },
            indent=2,
        ),
        sample_comments=sample_comments,
    )

    messages = [
        {
            "role": "system",
            "content": "You are an AI behavioral analyst. Always respond with valid JSON.",
        },
        {"role": "user", "content": post_analysis_prompt},
    ]

    post_response = await client.chat_completion(
        session,
        MINI_MODEL,
        messages,
        response_format={"type": "json_object"},
        max_tokens=2048,
    )

    post_analysis = {}
    if "error" not in post_response:
        try:
            content = (
                post_response.get("choices", [{}])[0]
                .get("message", {})
                .get("content", "{}")
            )
            post_analysis = json.loads(content)
        except:
            post_analysis = {"error": "Failed to parse"}

    print(f"    ✓ Completed: {len(valid_analyses)} comments analyzed")

    return {
        "post_id": post_id,
        "title": data.get("title", ""),
        "url": data.get("url", ""),
        "comment_count": len(comments),
        "comment_analyses": comment_analyses,
        "comment_summary": comment_summary,
        "post_analysis": post_analysis,
        "analyzed_at": datetime.now().isoformat(),
    }


async def generate_synthesis(
    client: AsyncAzureOpenAI,
    session: aiohttp.ClientSession,
    all_analyses: List[Dict],
) -> Dict:
    """Generate overall synthesis"""

    print("\n" + "=" * 60)
    print("GENERATING SYNTHESIS WITH GPT-5.2-CHAT")
    print("=" * 60)

    # Aggregate statistics
    total_comments = sum(a.get("comment_count", 0) for a in all_analyses)

    all_sentiments = defaultdict(int)
    all_intents = defaultdict(int)
    all_toxicity = defaultdict(int)
    all_archetypes = defaultdict(int)
    all_emotions = defaultdict(int)
    all_scores = []
    all_scatter = []

    scale_names = [
        "scale_emotional_analytical",
        "scale_assertive_passive",
        "scale_collaborative_competitive",
        "scale_constructive_destructive",
    ]
    all_scale_values = {name: [] for name in scale_names}

    themes = defaultdict(int)

    for analysis in all_analyses:
        summary = analysis.get("comment_summary", {})

        for s, c in summary.get("sentiment_distribution", {}).items():
            all_sentiments[s] += c
        for i, c in summary.get("intent_distribution", {}).items():
            all_intents[i] += c
        for t, c in summary.get("toxicity_distribution", {}).items():
            all_toxicity[t] += c
        for a, c in summary.get("archetype_distribution", {}).items():
            all_archetypes[a] += c
        for e, c in summary.get("top_emotions", {}).items():
            all_emotions[e] += c

        if summary.get("average_sentiment_score"):
            all_scores.append(summary["average_sentiment_score"])

        all_scatter.extend(summary.get("scatter_data", []))

        # Extract themes from post analysis
        post_analysis = analysis.get("post_analysis", {})
        for theme_obj in post_analysis.get("discussion_themes", []):
            if isinstance(theme_obj, dict):
                themes[theme_obj.get("theme", "unknown")] += 1

    # Build synthesis prompt
    aggregate_stats = {
        "total_posts": len(all_analyses),
        "total_comments": total_comments,
        "sentiment_distribution": dict(all_sentiments),
        "average_sentiment": sum(all_scores) / len(all_scores) if all_scores else 0,
        "toxicity_levels": dict(all_toxicity),
        "top_intents": dict(sorted(all_intents.items(), key=lambda x: -x[1])[:10]),
        "top_emotions": dict(sorted(all_emotions.items(), key=lambda x: -x[1])[:15]),
    }

    sample_summaries = []
    for a in all_analyses[:10]:
        sample_summaries.append(
            {
                "title": a.get("title", "")[:60],
                "comments": a.get("comment_count", 0),
                "sentiment": a.get("comment_summary", {}).get(
                    "sentiment_distribution", {}
                ),
                "post_analysis": a.get("post_analysis", {}).get("post_summary", {}),
            }
        )

    prompt = SYNTHESIS_PROMPT.format(
        post_count=len(all_analyses),
        comment_count=total_comments,
        aggregate_stats=json.dumps(aggregate_stats, indent=2),
        themes=json.dumps(
            dict(sorted(themes.items(), key=lambda x: -x[1])[:20]), indent=2
        ),
        archetypes=json.dumps(
            dict(sorted(all_archetypes.items(), key=lambda x: -x[1])), indent=2
        ),
        sample_summaries=json.dumps(sample_summaries, indent=2)[:6000],
    )

    messages = [
        {
            "role": "system",
            "content": "You are a senior AI researcher. Provide deep, insightful analysis. Always respond with valid JSON.",
        },
        {"role": "user", "content": prompt},
    ]

    response = await client.chat_completion(
        session,
        LARGE_MODEL,
        messages,
        response_format={"type": "json_object"},
        max_tokens=16384,
        temperature=1.0,
    )

    if "error" in response:
        print(f"Synthesis error: {response.get('error', '')}")
        return {"error": True}

    try:
        content = (
            response.get("choices", [{}])[0].get("message", {}).get("content", "{}")
        )
        return json.loads(content)
    except:
        return {"error": True, "parse_error": True}


# =============================================================================
# MAIN EXECUTION
# =============================================================================


async def run_analysis(force: bool = False):
    """Main analysis execution"""

    print("=" * 80)
    print("MOLTBOOK SENTIMENT ANALYSIS V2 - Individual Post Processing")
    print("=" * 80)
    print(f"Start Time: {datetime.now().isoformat()}")
    print()

    if not AZURE_API_KEY:
        print("ERROR: AZURE_OPENAI_API_KEY not found!")
        return

    # Setup directories
    ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)

    # Find all comment files
    comment_files = sorted(COMMENTS_DIR.glob("comments_*.json"))
    print(f"Found {len(comment_files)} comment files in {COMMENTS_DIR}")

    # Check which are already analyzed
    existing_analyses = set()
    if not force:
        for af in ANALYSIS_DIR.glob("analysis_*.json"):
            post_id = af.stem.replace("analysis_", "")
            existing_analyses.add(post_id)

    # Filter files to process
    files_to_process = []
    for cf in comment_files:
        post_id = cf.stem.replace("comments_", "")
        if post_id not in existing_analyses:
            files_to_process.append(cf)

    print(f"Already analyzed: {len(existing_analyses)}")
    print(f"To analyze: {len(files_to_process)}")

    if not files_to_process and not force:
        print("\nAll posts already analyzed!")
        print("Use --force to re-analyze all posts")

    print()

    # Initialize client
    client = AsyncAzureOpenAI(AZURE_ENDPOINT, AZURE_API_KEY, API_VERSION)

    start_time = time.time()

    async with aiohttp.ClientSession() as session:
        # Process each post individually
        print("=" * 60)
        print("PHASE 1: ANALYZING INDIVIDUAL POSTS")
        print("=" * 60)

        for i, cf in enumerate(files_to_process):
            post_id = cf.stem.replace("comments_", "")

            try:
                result = await analyze_single_post_file(
                    client, session, cf, i, len(files_to_process)
                )

                # Save individual analysis
                output_file = ANALYSIS_DIR / f"analysis_{post_id}.json"
                with open(output_file, "w", encoding="utf-8") as f:
                    json.dump(result, f, indent=2, ensure_ascii=False)

                print(f"    💾 Saved to {output_file.name}")

            except Exception as e:
                print(f"    ✗ Error processing {cf.name}: {e}")

        # Load all analyses for synthesis
        print("\n" + "=" * 60)
        print("PHASE 2: AGGREGATING ALL ANALYSES")
        print("=" * 60)

        all_analyses = []
        for af in sorted(ANALYSIS_DIR.glob("analysis_*.json")):
            try:
                with open(af, "r", encoding="utf-8") as f:
                    all_analyses.append(json.load(f))
            except Exception as e:
                print(f"Warning: Could not load {af.name}: {e}")

        print(f"Loaded {len(all_analyses)} post analyses")

        # Generate synthesis
        synthesis = await generate_synthesis(client, session, all_analyses)

    elapsed_time = time.time() - start_time

    # Compile final aggregated results
    print("\n" + "=" * 60)
    print("PHASE 3: COMPILING FINAL RESULTS")
    print("=" * 60)

    # Aggregate all statistics
    total_comments = sum(a.get("comment_count", 0) for a in all_analyses)

    aggregate_stats = {
        "sentiment_distribution": defaultdict(int),
        "emotion_frequency": defaultdict(int),
        "intent_distribution": defaultdict(int),
        "toxicity_levels": defaultdict(int),
        "archetype_distribution": defaultdict(int),
        "behavioral_scales": {},
        "all_scatter_data": [],
    }

    scale_names = [
        "scale_emotional_analytical",
        "scale_assertive_passive",
        "scale_collaborative_competitive",
        "scale_individual_collective",
        "scale_concrete_abstract",
        "scale_skeptical_trusting",
        "scale_serious_playful",
        "scale_original_derivative",
        "scale_submissive_dominant",
        "scale_constructive_destructive",
        "agency_expression",
        "identity_strength",
        "human_alignment",
    ]
    all_scale_values = {name: [] for name in scale_names}

    for analysis in all_analyses:
        summary = analysis.get("comment_summary", {})

        for s, c in summary.get("sentiment_distribution", {}).items():
            aggregate_stats["sentiment_distribution"][s] += c
        for e, c in summary.get("top_emotions", {}).items():
            aggregate_stats["emotion_frequency"][e] += c
        for i, c in summary.get("intent_distribution", {}).items():
            aggregate_stats["intent_distribution"][i] += c
        for t, c in summary.get(
            "toxicity_levels", summary.get("toxicity_distribution", {})
        ).items():
            aggregate_stats["toxicity_levels"][t] += c
        for a, c in summary.get("archetype_distribution", {}).items():
            aggregate_stats["archetype_distribution"][a] += c

        # Collect scatter data
        aggregate_stats["all_scatter_data"].extend(summary.get("scatter_data", []))

        # Collect scale values
        for name in scale_names:
            scale_data = summary.get("behavioral_scales", {}).get(name, {})
            if scale_data:
                mean = scale_data.get("mean", 5)
                count = scale_data.get("count", 0)
                all_scale_values[name].extend([mean] * count)

    # Calculate global scale statistics
    for name, values in all_scale_values.items():
        if values:
            aggregate_stats["behavioral_scales"][name] = {
                "mean": sum(values) / len(values),
                "min": min(values),
                "max": max(values),
                "count": len(values),
            }

    # Convert defaultdicts to regular dicts
    aggregate_stats["sentiment_distribution"] = dict(
        aggregate_stats["sentiment_distribution"]
    )
    aggregate_stats["emotion_frequency"] = dict(aggregate_stats["emotion_frequency"])
    aggregate_stats["intent_distribution"] = dict(
        aggregate_stats["intent_distribution"]
    )
    aggregate_stats["toxicity_levels"] = dict(aggregate_stats["toxicity_levels"])
    aggregate_stats["archetype_distribution"] = dict(
        aggregate_stats["archetype_distribution"]
    )
    aggregate_stats["all_scatter_data"] = aggregate_stats["all_scatter_data"][:500]

    # Final results
    results = {
        "metadata": {
            "analysis_timestamp": datetime.now().isoformat(),
            "posts_analyzed": len(all_analyses),
            "total_comments_analyzed": total_comments,
            "processing_time_seconds": round(elapsed_time, 2),
            "models_used": {"comment_analysis": MINI_MODEL, "synthesis": LARGE_MODEL},
            "individual_analyses_dir": str(ANALYSIS_DIR),
        },
        "synthesis": synthesis,
        "post_analyses": [
            {
                "post_id": a.get("post_id"),
                "title": a.get("title"),
                "comment_count": a.get("comment_count"),
                "comment_summary": a.get("comment_summary"),
                "post_analysis": a.get("post_analysis"),
            }
            for a in all_analyses
        ],
        "aggregate_statistics": aggregate_stats,
    }

    # Save final results
    with open(FINAL_OUTPUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\n✓ Saved aggregated results to {FINAL_OUTPUT}")

    # Summary
    print("\n" + "=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    print(f"End Time: {datetime.now().isoformat()}")
    print(f"Total Processing Time: {elapsed_time/60:.1f} minutes")
    print(f"Posts Analyzed: {len(all_analyses)}")
    print(f"Comments Analyzed: {total_comments}")
    print(f"\nOutput Files:")
    print(f"  - Individual analyses: {ANALYSIS_DIR}/")
    print(f"  - Aggregated results: {FINAL_OUTPUT}")
    print()

    if synthesis and not synthesis.get("error"):
        print("EXECUTIVE SUMMARY:")
        print(synthesis.get("executive_summary", "No summary"))

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Sentiment Analysis V2")
    parser.add_argument("--force", action="store_true", help="Re-analyze all posts")
    args = parser.parse_args()

    asyncio.run(run_analysis(force=args.force))


if __name__ == "__main__":
    main()
