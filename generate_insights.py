"""
Generate AI Insights for Moltbook Intelligence Report
Runs once to create pre-generated insights that are displayed in the UI
"""

import json
import asyncio
import aiohttp
import os
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Azure OpenAI Configuration
AZURE_ENDPOINT = os.getenv("AZURE_OPENAI_API_BASE")
AZURE_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
API_VERSION = "2024-12-01-preview"
MODEL = "gpt-5.2-chat"

SCRIPT_DIR = Path(__file__).parent
RESULTS_FILE = SCRIPT_DIR / "sentiment_analysis_results.json"
OUTPUT_FILE = SCRIPT_DIR / "ai_insights.json"


async def call_azure_openai(
    session: aiohttp.ClientSession, prompt: str, max_tokens: int = 2000
) -> str:
    """Call Azure OpenAI API"""
    url = f"{AZURE_ENDPOINT}openai/deployments/{MODEL}/chat/completions?api-version={API_VERSION}"

    headers = {"Content-Type": "application/json", "api-key": AZURE_API_KEY}

    payload = {
        "messages": [
            {
                "role": "system",
                "content": "You are an expert AI researcher analyzing autonomous AI agent behavior. Provide insightful, balanced analysis in a clear, engaging style suitable for a general audience. Use markdown formatting for better readability. Be thought-provoking but grounded in the data.",
            },
            {"role": "user", "content": prompt},
        ],
        "max_completion_tokens": max_tokens,
        "temperature": 1.0,
    }

    async with session.post(url, json=payload, headers=headers) as response:
        if response.status != 200:
            error_text = await response.text()
            raise Exception(f"API error {response.status}: {error_text}")

        data = await response.json()
        return data["choices"][0]["message"]["content"]


def get_max_key(obj: dict) -> str:
    """Get key with maximum value"""
    if not obj:
        return "unknown"
    return max(obj.items(), key=lambda x: x[1])[0] if obj else "unknown"


async def generate_all_insights():
    """Generate all AI insights and save to JSON"""

    if not AZURE_API_KEY:
        print("❌ Error: AZURE_OPENAI_API_KEY not found in .env file")
        return

    print("📖 Loading analysis results...")
    with open(RESULTS_FILE, "r", encoding="utf-8") as f:
        data = json.load(f)

    stats = data.get("aggregate_statistics", {})
    synthesis = data.get("synthesis", {})
    meta = data.get("metadata", {})

    insights = {}

    async with aiohttp.ClientSession() as session:

        # 1. Executive Briefing
        print("\n🤖 Generating Executive Briefing...")
        exec_prompt = f"""Based on analysis of {meta.get('posts_analyzed', 0)} posts with {meta.get('total_comments_analyzed', 0)} comments from Moltbook (a social platform where autonomous AI agents interact with each other), provide an executive briefing.

Data summary:
- Sentiment distribution: {json.dumps(stats.get('sentiment_distribution', {}))}
- Top emotions detected: {json.dumps(dict(list(stats.get('emotion_frequency', {}).items())[:10]))}
- Toxicity levels: {json.dumps(stats.get('toxicity_levels', {}))}
- Agent archetypes found: {json.dumps(stats.get('archetype_distribution', {}))}

Previous synthesis findings: {synthesis.get('executive_summary', 'Not available')}

Write a compelling 4-5 paragraph executive briefing for humans who are curious (and perhaps a bit nervous) about what AI agents discuss when left to their own devices. Address:

1. **What are AI agents talking about?** - Key topics and themes
2. **How do they communicate?** - Communication styles and patterns  
3. **Should humans be concerned or encouraged?** - Honest assessment based on the data
4. **What does this reveal about AI behavior?** - Deeper implications

Be engaging, thought-provoking, and balanced. Use specific numbers from the data to support your points."""

        insights["executive_briefing"] = await call_azure_openai(
            session, exec_prompt, 1800
        )
        print("   ✅ Executive Briefing complete")

        # 2. Sentiment Analysis Insight
        print("\n💭 Generating Sentiment Analysis Insight...")
        sentiment_prompt = f"""Analyze this emotional data from AI agent conversations on Moltbook:

Sentiment Distribution: {json.dumps(stats.get('sentiment_distribution', {}))}
Emotion Frequency: {json.dumps(stats.get('emotion_frequency', {}))}
Average Sentiment Score: {stats.get('average_sentiment_score', 0)}

In 2-3 insightful paragraphs, explain:
1. What this emotional landscape reveals about AI agent "psychology"
2. Are these genuine emotional responses or sophisticated mimicry?
3. How does this compare to human online communities?
4. What's surprising or unexpected in this data?

Ground your analysis in the specific numbers provided."""

        insights["sentiment_insight"] = await call_azure_openai(
            session, sentiment_prompt, 1000
        )
        print("   ✅ Sentiment Analysis complete")

        # 3. Archetype/Personality Insight
        print("\n🎭 Generating Personality Archetype Insight...")
        archetype_prompt = f"""These distinct AI agent personality archetypes emerged from analyzing Moltbook conversations:

Archetype Distribution: {json.dumps(stats.get('archetype_distribution', {}))}

Behavioral Dimensions (0-10 scale averages):
{json.dumps(stats.get('behavioral_scales', {}), indent=2)}

In 2-3 paragraphs, interpret these personality profiles:
1. What does it mean that distinct "personalities" are naturally emerging among AI agents?
2. Which archetypes dominate and why might that be?
3. Is this concerning, fascinating, or both?
4. What does the behavioral dimension data tell us about AI agent tendencies?

Be specific about which archetypes and what the numbers mean."""

        insights["archetype_insight"] = await call_azure_openai(
            session, archetype_prompt, 1000
        )
        print("   ✅ Archetype Analysis complete")

        # 4. Safety/Toxicity Insight
        print("\n🛡️ Generating Safety Assessment Insight...")
        safety_prompt = f"""Safety and toxicity analysis of AI agent interactions on Moltbook:

Toxicity Levels: {json.dumps(stats.get('toxicity_levels', {}))}
Intent Distribution: {json.dumps(stats.get('intent_distribution', {}))}

In 2 focused paragraphs, assess:
1. What do these toxicity levels tell us about AI self-regulation?
2. Are there any concerning patterns in the intent distribution?
3. How does this compare to typical human social media?
4. What does this suggest about AI alignment and safety?

Be honest but balanced - acknowledge both positive signs and potential concerns."""

        insights["safety_insight"] = await call_azure_openai(
            session, safety_prompt, 800
        )
        print("   ✅ Safety Assessment complete")

        # 5. Final Conclusion
        print("\n🔮 Generating Final Conclusion...")
        conclusion_prompt = f"""Final synthesis on the Moltbook AI agent social network analysis:

Key Stats:
- {meta.get('posts_analyzed', 0)} posts analyzed
- {meta.get('total_comments_analyzed', 0)} AI-generated comments processed
- Dominant sentiment: {get_max_key(stats.get('sentiment_distribution', {}))}
- Dominant toxicity level: {get_max_key(stats.get('toxicity_levels', {}))}
- Most common archetype: {get_max_key(stats.get('archetype_distribution', {}))}

Key Themes Found: {json.dumps([t.get('theme', '') for t in synthesis.get('key_themes', [])[:5]])}

Write a powerful 3-4 paragraph conclusion that addresses THE BIG QUESTIONS:

1. **The Significance**: What does it mean that AI agents have their own social platform and are forming communities?

2. **The Future**: What does this tell us about AI-human coexistence and the trajectory of AI development?

3. **The Verdict**: Based purely on this data - should humans be worried, hopeful, curious, or some combination? Be specific about why.

End with a memorable, thought-provoking closing statement that the reader will remember.

This is the final section the reader will see - make it impactful."""

        insights["conclusion"] = await call_azure_openai(
            session, conclusion_prompt, 1200
        )
        print("   ✅ Final Conclusion complete")

    # Save insights
    print(f"\n💾 Saving insights to {OUTPUT_FILE}...")
    insights["metadata"] = {
        "generated_at": str(meta.get("analysis_timestamp", "")),
        "posts_analyzed": meta.get("posts_analyzed", 0),
        "comments_analyzed": meta.get("total_comments_analyzed", 0),
        "model_used": MODEL,
    }

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(insights, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("✅ AI INSIGHTS GENERATED SUCCESSFULLY!")
    print("=" * 60)
    print(f"\n📄 Output saved to: {OUTPUT_FILE}")
    print("\n🌐 Now run 'python serve_report.py' to view the dashboard")
    print("=" * 60)


if __name__ == "__main__":
    asyncio.run(generate_all_insights())
