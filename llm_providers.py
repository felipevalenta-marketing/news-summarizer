"""LLM provider integration with fallback support."""

import time
import tiktoken

from openai import OpenAI
from anthropic import Anthropic

from config import Config


PRICING = {
    "gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "gpt-4o": {"input": 2.50, "output": 10.00},
    "claude-3-haiku-20240307": {"input": 0.25, "output": 1.25},
}


class CostTracker:
    """Track API costs across providers."""

    def __init__(self):
        self.total_cost = 0.0
        self.requests = []

    def track_request(self, provider, model, input_tokens, output_tokens):
        """Track a single API request."""

        pricing = PRICING.get(model, {"input": 3.00, "output": 15.00})

        input_cost = (input_tokens / 1_000_000) * pricing["input"]
        output_cost = (output_tokens / 1_000_000) * pricing["output"]

        cost = input_cost + output_cost
        self.total_cost += cost

        self.requests.append(
            {
                "provider": provider,
                "model": model,
                "input_tokens": input_tokens,
                "output_tokens": output_tokens,
                "cost": cost,
            }
        )

        return cost

    def get_summary(self):
        """Return a cost summary."""

        total_input = sum(item["input_tokens"] for item in self.requests)
        total_output = sum(item["output_tokens"] for item in self.requests)

        return {
            "total_requests": len(self.requests),
            "total_cost": self.total_cost,
            "total_input_tokens": total_input,
            "total_output_tokens": total_output,
            "average_cost": self.total_cost / max(len(self.requests), 1),
        }

    def check_budget(self, daily_budget):
        """Check if the current cost is within budget."""

        if self.total_cost >= daily_budget:
            raise Exception(
                f"Daily budget of ${daily_budget:.2f} exceeded. "
                f"Current cost: ${self.total_cost:.4f}"
            )

        percent_used = (self.total_cost / daily_budget) * 100

        if percent_used >= 90:
            print(f"Warning: {percent_used:.1f}% of daily budget used.")


def count_tokens(text, model="gpt-4o-mini"):
    """Count tokens in text."""

    try:
        encoding = tiktoken.encoding_for_model(model)
        return len(encoding.encode(text))

    except Exception:
        return len(text) // 4


class LLMProviders:
    """Manage OpenAI and Anthropic with fallback support."""

    def __init__(self):
        self.openai_client = OpenAI(api_key=Config.OPENAI_API_KEY)
        self.anthropic_client = Anthropic(api_key=Config.ANTHROPIC_API_KEY)

        self.cost_tracker = CostTracker()

        self.openai_last_call = 0
        self.anthropic_last_call = 0

        self.openai_interval = 60.0 / Config.OPENAI_RPM
        self.anthropic_interval = 60.0 / Config.ANTHROPIC_RPM

    def _wait_openai(self):
        """Rate limit OpenAI calls."""

        elapsed = time.time() - self.openai_last_call

        if elapsed < self.openai_interval:
            time.sleep(self.openai_interval - elapsed)

        self.openai_last_call = time.time()

    def _wait_anthropic(self):
        """Rate limit Anthropic calls."""

        elapsed = time.time() - self.anthropic_last_call

        if elapsed < self.anthropic_interval:
            time.sleep(self.anthropic_interval - elapsed)

        self.anthropic_last_call = time.time()

    def ask_openai(self, prompt, model=None):
        """Send a prompt to OpenAI."""

        if model is None:
            model = Config.OPENAI_MODEL

        self._wait_openai()

        input_tokens = count_tokens(prompt, model)

        response = self.openai_client.chat.completions.create(
            model=model,
            messages=[
                {"role": "user", "content": prompt}
            ],
        )

        output_text = response.choices[0].message.content
        output_tokens = count_tokens(output_text, model)

        self.cost_tracker.track_request(
            provider="openai",
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

        self.cost_tracker.check_budget(Config.DAILY_BUDGET)

        return output_text

    def ask_anthropic(self, prompt, model=None):
        """Send a prompt to Anthropic."""

        if model is None:
            model = Config.ANTHROPIC_MODEL

        self._wait_anthropic()

        input_tokens = count_tokens(prompt, model)

        response = self.anthropic_client.messages.create(
            model=model,
            max_tokens=1024,
            messages=[
                {"role": "user", "content": prompt}
            ],
        )

        output_text = response.content[0].text
        output_tokens = count_tokens(output_text, model)

        self.cost_tracker.track_request(
            provider="anthropic",
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

        self.cost_tracker.check_budget(Config.DAILY_BUDGET)

        return output_text

    def ask_with_fallback(self, prompt, primary="openai"):
        """Ask one provider and fallback to the other if it fails."""

        try:
            if primary == "openai":
                print("Trying OpenAI as primary provider...")
                response = self.ask_openai(prompt)
                return {"provider": "openai", "response": response}

            print("Trying Anthropic as primary provider...")
            response = self.ask_anthropic(prompt)
            return {"provider": "anthropic", "response": response}

        except Exception as first_error:
            print(f"Primary provider failed: {first_error}")
            print("Falling back to secondary provider...")

            try:
                if primary == "openai":
                    response = self.ask_anthropic(prompt)
                    return {"provider": "anthropic", "response": response}

                response = self.ask_openai(prompt)
                return {"provider": "openai", "response": response}

            except Exception as second_error:
                print(f"Secondary provider also failed: {second_error}")
                raise Exception("All LLM providers failed.")


if __name__ == "__main__":
    providers = LLMProviders()

    print("\nTesting OpenAI:")
    openai_response = providers.ask_openai(
        "What is Python? Answer in one sentence."
    )
    print(openai_response)

    print("\nTesting fallback with OpenAI as primary:")
    fallback_result = providers.ask_with_fallback(
        "What is machine learning? Answer in one sentence.",
        primary="openai",
    )

    print(f"Provider used: {fallback_result['provider']}")
    print(fallback_result["response"])

    print("\nCost Summary:")
    summary = providers.cost_tracker.get_summary()
    print(f"Total requests: {summary['total_requests']}")
    print(f"Total cost: ${summary['total_cost']:.6f}")