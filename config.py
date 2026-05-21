"""Configuration management for news summarizer."""

import os
from dotenv import load_dotenv

load_dotenv(override=True)


class Config:
    """Application configuration."""

    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
    NEWS_API_KEY = os.getenv("NEWS_API_KEY")

    ENVIRONMENT = os.getenv("ENVIRONMENT", "development")

    MAX_RETRIES = int(os.getenv("MAX_RETRIES", "3"))
    REQUEST_TIMEOUT = int(os.getenv("REQUEST_TIMEOUT", "30"))
    DAILY_BUDGET = float(os.getenv("DAILY_BUDGET", "5.00"))

    OPENAI_MODEL = "gpt-4o-mini"
    ANTHROPIC_MODEL = "claude-3-haiku-20240307"

    OPENAI_RPM = 500
    ANTHROPIC_RPM = 50
    NEWS_API_RPM = 100

    @classmethod
    def validate(cls):
        required = [
            ("OPENAI_API_KEY", cls.OPENAI_API_KEY),
            ("ANTHROPIC_API_KEY", cls.ANTHROPIC_API_KEY),
            ("NEWS_API_KEY", cls.NEWS_API_KEY),
        ]

        missing = [name for name, value in required if not value]

        if missing:
            raise ValueError(
                f"Missing required configuration: {', '.join(missing)}"
            )

        print(f"Configuration validated for {cls.ENVIRONMENT} environment")


Config.validate()