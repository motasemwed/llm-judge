from typing import Dict, Any
import os

from openai import OpenAI


class LLMJudge:
    """
    LLM Judge Interface.
    Responsible for sending prompts to the LLM and returning raw responses.
    """

    def __init__(
        self,
        model_name: str = "gpt-4o-mini",
        temperature: float = 0.0,
        max_tokens: int = 500
    ):
        self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens

    def judge(self, messages: Dict[str, str]) -> Dict[str, Any]:
        """
        messages: {"system": str, "user": str}
        """

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=[
                {"role": "system", "content": messages["system"]},
                {"role": "user", "content": messages["user"]},
            ],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )

        content = response.choices[0].message.content

        return {
            "raw_text": content,
            "model": self.model_name
        }
