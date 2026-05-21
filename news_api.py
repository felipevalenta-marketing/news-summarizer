"""
News API integration module.

This module fetches news articles from NewsAPI and returns
clean structured article dictionaries.
"""

import time
import requests

from config import Config


NEWS_API_BASE_URL = "https://newsapi.org/v2"
NEWS_API_RPM = 100
REQUEST_TIMEOUT = 30


def print_error(function_name, error_type, location, message, suggestion):
    error_msg = (
        f"\nERROR in {function_name}(): {error_type}\n"
        f"  Location: {location}\n"
        f"  Message: {message}\n"
        f"  Suggestion: {suggestion}\n"
    )
    print(error_msg)


class NewsAPI:
    """
    Client for fetching news articles from NewsAPI.
    """

    def __init__(self):
        self.api_key = Config.NEWS_API_KEY
        self.base_url = NEWS_API_BASE_URL
        self.last_call_time = 0
        self.min_interval = 60.0 / NEWS_API_RPM

    def _wait_if_needed(self):
        """
        Apply basic rate limiting to avoid exceeding API request limits.
        """
        elapsed = time.time() - self.last_call_time

        if elapsed < self.min_interval:
            wait_time = self.min_interval - elapsed
            print(f"Rate limiting NewsAPI: waiting {wait_time:.2f}s...")
            time.sleep(wait_time)

        self.last_call_time = time.time()

    def fetch_top_headlines(self, category="technology", country="us", max_articles=5):
        """
        Fetch top headlines from NewsAPI.

        Args:
            category: News category such as technology, business, health, general.
            country: Country code such as us, gb, ca.
            max_articles: Number of articles to fetch.

        Returns:
            List of structured article dictionaries.
        """
        self._wait_if_needed()

        url = f"{self.base_url}/top-headlines"

        params = {
            "apiKey": self.api_key,
            "category": category,
            "country": country,
            "pageSize": max_articles
        }

        try:
            response = requests.get(
                url,
                params=params,
                timeout=REQUEST_TIMEOUT
            )

            response.raise_for_status()
            data = response.json()

            if data.get("status") != "ok":
                raise ValueError(data.get("message", "Unknown NewsAPI error"))

            articles = data.get("articles", [])

            processed_articles = []

            for article in articles:
                processed_articles.append(
                    {
                        "title": article.get("title", ""),
                        "description": article.get("description", ""),
                        "content": article.get("content", ""),
                        "url": article.get("url", ""),
                        "source": article.get("source", {}).get("name", "Unknown"),
                        "published_at": article.get("publishedAt", "")
                    }
                )

            print(f"Fetched {len(processed_articles)} article(s) from NewsAPI.")
            return processed_articles

        except requests.exceptions.Timeout as error:
            print_error(
                function_name="fetch_top_headlines",
                error_type="Timeout",
                location=url,
                message=str(error),
                suggestion="Check your internet connection or increase REQUEST_TIMEOUT."
            )
            return []

        except requests.exceptions.HTTPError as error:
            print_error(
                function_name="fetch_top_headlines",
                error_type="HTTPError",
                location=url,
                message=str(error),
                suggestion="Check your NewsAPI key, request parameters, or API limits."
            )
            return []

        except requests.exceptions.RequestException as error:
            print_error(
                function_name="fetch_top_headlines",
                error_type="RequestException",
                location=url,
                message=str(error),
                suggestion="Check network connection and NewsAPI availability."
            )
            return []

        except Exception as error:
            print_error(
                function_name="fetch_top_headlines",
                error_type=type(error).__name__,
                location=url,
                message=str(error),
                suggestion="Review API response and request parameters."
            )
            return []


if __name__ == "__main__":
    news_api = NewsAPI()

    articles = news_api.fetch_top_headlines(
        category="technology",
        country="us",
        max_articles=3
    )

    for index, article in enumerate(articles, start=1):
        print(f"\n{index}. {article['title']}")
        print(f"Source: {article['source']}")
        print(f"URL: {article['url']}")