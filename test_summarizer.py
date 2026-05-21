"""Unit tests for news summarizer."""

import pytest
from unittest.mock import Mock, patch

from news_api import NewsAPI
from llm_providers import LLMProviders, CostTracker, count_tokens
from summarizer import NewsSummarizer


class TestCostTracker:
    """Test cost tracking functionality."""

    def test_track_request(self):
        """Test tracking a single request."""

        tracker = CostTracker()
        cost = tracker.track_request(
            "openai",
            "gpt-4o-mini",
            100,
            500,
        )

        assert cost > 0
        assert tracker.total_cost == cost
        assert len(tracker.requests) == 1

    def test_get_summary(self):
        """Test summary generation."""

        tracker = CostTracker()

        tracker.track_request(
            "openai",
            "gpt-4o-mini",
            100,
            200,
        )

        tracker.track_request(
            "anthropic",
            "claude-3-haiku-20240307",
            150,
            300,
        )

        summary = tracker.get_summary()

        assert summary["total_requests"] == 2
        assert summary["total_cost"] > 0
        assert summary["total_input_tokens"] == 250
        assert summary["total_output_tokens"] == 500

    def test_budget_check(self):
        """Test budget checking."""

        tracker = CostTracker()

        tracker.track_request(
            "openai",
            "gpt-4o-mini",
            100,
            100,
        )

        tracker.check_budget(10.00)

        tracker.total_cost = 15.00

        with pytest.raises(Exception):
            tracker.check_budget(10.00)


class TestTokenCounting:
    """Test token counting."""

    def test_count_tokens(self):
        """Test token counting function."""

        text = "Hello, how are you?"
        count = count_tokens(text)

        assert count > 0
        assert count < len(text)


class TestNewsAPI:
    """Test News API integration."""

    @patch("news_api.requests.get")
    def test_fetch_top_headlines(self, mock_get):
        """Test fetching headlines."""

        mock_response = Mock()
        mock_response.status_code = 200
        mock_response.raise_for_status.return_value = None

        mock_response.json.return_value = {
            "status": "ok",
            "articles": [
                {
                    "title": "Test Article",
                    "description": "Test description",
                    "content": "Test content",
                    "url": "https://example.com",
                    "source": {"name": "Test Source"},
                    "publishedAt": "2026-01-19",
                }
            ],
        }

        mock_get.return_value = mock_response

        api = NewsAPI()
        articles = api.fetch_top_headlines(max_articles=1)

        assert len(articles) == 1
        assert articles[0]["title"] == "Test Article"
        assert articles[0]["source"] == "Test Source"


class TestLLMProviders:
    """Test LLM provider integration."""

    @patch("llm_providers.OpenAI")
    def test_ask_openai(self, mock_openai_class):
        """Test OpenAI integration."""

        mock_client = Mock()

        mock_response = Mock()
        mock_response.choices = [
            Mock(
                message=Mock(
                    content="Test response"
                )
            )
        ]

        mock_client.chat.completions.create.return_value = mock_response
        mock_openai_class.return_value = mock_client

        providers = LLMProviders()
        providers.openai_client = mock_client

        response = providers.ask_openai("Test prompt")

        assert response == "Test response"
        assert mock_client.chat.completions.create.called


class TestNewsSummarizer:
    """Test news summarizer."""

    def test_initialization(self):
        """Test summarizer initialization."""

        summarizer = NewsSummarizer()

        assert summarizer.news_api is not None
        assert summarizer.llm_providers is not None

    @patch.object(LLMProviders, "ask_openai")
    @patch.object(LLMProviders, "ask_anthropic")
    def test_summarize_article(
        self,
        mock_anthropic,
        mock_openai,
    ):
        """Test article summarization."""

        mock_openai.side_effect = [
            "Test summary",
            "Positive sentiment",
        ]

        mock_anthropic.side_effect = Exception(
            "Anthropic unavailable"
        )

        summarizer = NewsSummarizer()

        article = {
            "title": "Test Article",
            "description": "Test description",
            "content": "Test content",
            "url": "https://example.com",
            "source": "Test Source",
            "published_at": "2026-01-19",
        }

        result = summarizer.summarize_article(article)

        assert result["title"] == "Test Article"
        assert result["summary"] == "Test summary"
        assert result["sentiment"] == "Positive sentiment"
        assert mock_openai.called
        assert mock_anthropic.called


if __name__ == "__main__":
    pytest.main([__file__, "-v"])