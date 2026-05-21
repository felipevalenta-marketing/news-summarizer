"""News summarizer with multi-provider support."""

import asyncio

from news_api import NewsAPI
from llm_providers import LLMProviders


class NewsSummarizer:
    """Summarize news articles using multiple LLM providers."""

    def __init__(self):
        self.news_api = NewsAPI()
        self.llm_providers = LLMProviders()

    def summarize_article(self, article):
        """Summarize a single article and analyze sentiment."""

        title = article.get("title") or "No title available"
        description = article.get("description") or "No description available"
        content = article.get("content") or "No content available"

        print(f"\nProcessing: {title[:60]}...")

        article_text = f"""
Title: {title}
Description: {description}
Content: {content[:500]}
"""

        try:
            print("  → Summarizing with OpenAI...")

            summary_prompt = f"""
Summarize this news article in 2-3 sentences:

{article_text}
"""

            summary = self.llm_providers.ask_openai(summary_prompt)
            print("  ✓ Summary generated")

        except Exception as error:
            print(f"  ✗ OpenAI summarization failed: {error}")
            print("  → Falling back to Anthropic for summary...")

            try:
                summary = self.llm_providers.ask_anthropic(summary_prompt)

            except Exception as fallback_error:
                summary = (
                    "Unable to generate summary. "
                    f"Fallback also failed: {fallback_error}"
                )

        try:
            print("  → Analyzing sentiment with Anthropic...")

            sentiment_prompt = f"""
Analyze the sentiment of this text:

"{summary}"

Provide:
- Overall sentiment: positive, negative, or neutral
- Confidence: 0-100%
- Key emotional tone

Be concise.
"""

            sentiment = self.llm_providers.ask_anthropic(sentiment_prompt)
            print("  ✓ Sentiment analyzed with Anthropic")

        except Exception as error:
            print(f"  ✗ Anthropic sentiment analysis failed: {error}")
            print("  → Falling back to OpenAI for sentiment...")

            try:
                sentiment = self.llm_providers.ask_openai(sentiment_prompt)
                print("  ✓ Sentiment analyzed with OpenAI fallback")

            except Exception as fallback_error:
                sentiment = (
                    "Unable to analyze sentiment. "
                    f"Fallback also failed: {fallback_error}"
                )

        return {
            "title": title,
            "source": article.get("source") or "Unknown",
            "url": article.get("url") or "No URL available",
            "summary": summary,
            "sentiment": sentiment,
            "published_at": article.get("published_at") or "Unknown date",
        }

    def process_articles(self, articles):
        """Process multiple articles sequentially."""

        results = []

        for article in articles:
            try:
                result = self.summarize_article(article)
                results.append(result)

            except Exception as error:
                print(f"✗ Failed to process article: {error}")

        return results

    def generate_report(self, results):
        """Generate a readable report with summaries, sentiment, and cost."""

        print("\n" + "=" * 80)
        print("NEWS SUMMARY REPORT")
        print("=" * 80)

        for index, result in enumerate(results, start=1):
            print(f"\n{index}. {result['title']}")
            print(
                f"   Source: {result['source']} | "
                f"Published: {result['published_at']}"
            )
            print(f"   URL: {result['url']}")

            print("\n   SUMMARY:")
            print(f"   {result['summary']}")

            print("\n   SENTIMENT:")
            print(f"   {result['sentiment']}")

            print(f"\n   {'-' * 76}")

        cost_summary = self.llm_providers.cost_tracker.get_summary()

        print("\n" + "=" * 80)
        print("COST SUMMARY")
        print("=" * 80)
        print(f"Total requests: {cost_summary['total_requests']}")
        print(f"Total cost: ${cost_summary['total_cost']:.6f}")
        print(
            "Total tokens: "
            f"{cost_summary['total_input_tokens'] + cost_summary['total_output_tokens']:,}"
        )
        print(f"  Input: {cost_summary['total_input_tokens']:,}")
        print(f"  Output: {cost_summary['total_output_tokens']:,}")
        print(f"Average cost per request: ${cost_summary['average_cost']:.6f}")
        print("=" * 80)


class AsyncNewsSummarizer(NewsSummarizer):
    """Async version for processing multiple articles concurrently."""

    async def summarize_article_async(self, article):
        """Async version of summarize_article."""

        return await asyncio.to_thread(
            self.summarize_article,
            article,
        )

    async def process_articles_async(
        self,
        articles,
        max_concurrent=3,
    ):
        """Process articles concurrently."""

        semaphore = asyncio.Semaphore(max_concurrent)

        async def process_with_limit(article):
            async with semaphore:
                return await self.summarize_article_async(article)

        tasks = [
            process_with_limit(article)
            for article in articles
        ]

        results = await asyncio.gather(
            *tasks,
            return_exceptions=True,
        )

        successful_results = []

        for result in results:
            if isinstance(result, Exception):
                print(f"✗ Async processing error: {result}")

            elif result is None:
                print("✗ Async processing returned None result")

            else:
                successful_results.append(result)

        print(
            f"✓ Async completed with "
            f"{len(successful_results)} valid result(s)"
        )

        return successful_results


if __name__ == "__main__":

    async def run_async_demo():
        summarizer = AsyncNewsSummarizer()

        print("Fetching news articles...")

        articles = summarizer.news_api.fetch_top_headlines(
            category="technology",
            max_articles=3,
        )

        if not articles:
            print("No articles fetched.")
            return

        print(f"\nAsync processing {len(articles)} articles...")

        results = await summarizer.process_articles_async(
            articles,
            max_concurrent=2,
        )

        summarizer.generate_report(results)

    asyncio.run(run_async_demo())