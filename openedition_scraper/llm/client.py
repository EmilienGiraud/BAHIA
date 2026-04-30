from __future__ import annotations

import json
from typing import Any

import requests


DEFAULT_OLLAMA_URL = "http://localhost:11434"
DEFAULT_LITELLM_URL = "https://litellm.k8s.iut-larochelle.fr/v1"
DEFAULT_LLM_MODEL = "mistral:latest"


class OllamaClient:
    def __init__(
        self,
        *,
        base_url: str = DEFAULT_OLLAMA_URL,
        model: str = DEFAULT_LLM_MODEL,
        timeout: int = 120,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        num_predict: int = 256,
        json_mode: bool = True,
    ) -> str:
        payload = {
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": num_predict,
            },
        }
        if json_mode:
            payload["format"] = "json"

        try:
            response = requests.post(
                f"{self.base_url}/api/generate",
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(
                "Unable to contact Ollama. Start it with `ollama serve` and make sure the model is pulled."
            ) from exc

        data = response.json()
        return data.get("response", "")

    def generate_json(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        num_predict: int = 256,
        json_mode: bool = True,
    ) -> dict[str, Any]:
        raw_text = self.generate(
            prompt,
            temperature=temperature,
            num_predict=num_predict,
            json_mode=json_mode,
        )
        return parse_json_response(raw_text)


class LiteLLMClient:
    def __init__(
        self,
        *,
        base_url: str = DEFAULT_LITELLM_URL,
        model: str,
        api_key: str,
        timeout: int = 120,
    ):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout = timeout

    def generate(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        num_predict: int = 256,
        json_mode: bool = True,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": temperature,
            "max_tokens": num_predict,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Content-Type": "application/json",
            "x-litellm-api-key": self.api_key,
        }

        try:
            response = requests.post(
                f"{self.base_url}/chat/completions",
                headers=headers,
                json=payload,
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(
                "Unable to contact the LiteLLM API. Check --api-base-url and the LITELLM_API_KEY environment variable."
            ) from exc

        data = response.json()
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError(f"Unexpected LiteLLM response format: {str(data)[:500]}") from exc
        return content or ""

    def generate_json(
        self,
        prompt: str,
        *,
        temperature: float = 0.0,
        num_predict: int = 256,
        json_mode: bool = True,
    ) -> dict[str, Any]:
        raw_text = self.generate(
            prompt,
            temperature=temperature,
            num_predict=num_predict,
            json_mode=json_mode,
        )
        return parse_json_response(raw_text)


def parse_json_response(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"LLM did not return valid JSON: {raw_text[:500]}") from exc

    if not isinstance(parsed, dict):
        raise ValueError("LLM JSON response must be an object.")
    return parsed
