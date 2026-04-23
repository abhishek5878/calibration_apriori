"""LLM client with Anthropic (primary) and OpenRouter (fallback) backends."""

import asyncio
import base64
import json
import logging
import re
from typing import List, Optional, Dict, Any
from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger(__name__)

from src.utils.config import (
    ANTHROPIC_API_KEY,
    CLAUDE_PRO_MODEL,
    CLAUDE_FLASH_MODEL,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    GEMINI_PRO_MODEL,
    GEMINI_FLASH_MODEL,
    GENERATION_CONFIG,
    MAX_CONCURRENT_REQUESTS,
)

_USE_ANTHROPIC = bool(ANTHROPIC_API_KEY)


class GeminiClient:
    """Unified LLM client. Uses Anthropic when ANTHROPIC_API_KEY is set, else OpenRouter."""

    def __init__(self):
        if _USE_ANTHROPIC:
            import anthropic
            self._anthropic = anthropic.AsyncAnthropic(api_key=ANTHROPIC_API_KEY)
            self._openai = None
            self.pro_model = CLAUDE_PRO_MODEL
            self.flash_model = CLAUDE_FLASH_MODEL
            logger.info("LLM backend: Anthropic (pro=%s flash=%s)", self.pro_model, self.flash_model)
        else:
            if not OPENROUTER_API_KEY:
                raise ValueError("Neither ANTHROPIC_API_KEY nor OPENROUTER_API_KEY found in environment")
            from openai import AsyncOpenAI
            self._anthropic = None
            self._openai = AsyncOpenAI(api_key=OPENROUTER_API_KEY, base_url=OPENROUTER_BASE_URL)
            self.pro_model = GEMINI_PRO_MODEL
            self.flash_model = GEMINI_FLASH_MODEL
            self._openrouter_headers = {
                "HTTP-Referer": "https://apriori.ai",
                "X-Title": "Apriori Ad Simulator",
            }
            logger.info("LLM backend: OpenRouter (pro=%s flash=%s)", self.pro_model, self.flash_model)

        self.semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)

    # ------------------------------------------------------------------
    # Anthropic helpers
    # ------------------------------------------------------------------

    async def _anthropic_generate(
        self,
        model: str,
        prompt: str,
        system_prompt: Optional[str],
        image_data: Optional[bytes],
        max_tokens: int,
    ) -> str:
        content: list = []

        if image_data:
            image_b64 = base64.b64encode(image_data).decode("utf-8")
            # Detect actual image format from magic bytes (don't trust file extension)
            if image_data[:8] == b'\x89PNG\r\n\x1a\n':
                media_type = "image/png"
            elif image_data[:3] == b'\xff\xd8\xff':
                media_type = "image/jpeg"
            elif image_data[:4] == b'RIFF' and image_data[8:12] == b'WEBP':
                media_type = "image/webp"
            elif image_data[:4] == b'GIF8':
                media_type = "image/gif"
            else:
                media_type = "image/png"  # safe default
            content.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": media_type,
                    "data": image_b64,
                },
            })

        content.append({"type": "text", "text": prompt})

        kwargs: Dict[str, Any] = {
            "model": model,
            "max_tokens": max_tokens,
            "temperature": GENERATION_CONFIG.get("temperature", 0.7),
            "messages": [{"role": "user", "content": content}],
        }
        if system_prompt:
            kwargs["system"] = system_prompt

        response = await self._anthropic.messages.create(**kwargs)
        return response.content[0].text

    # ------------------------------------------------------------------
    # OpenRouter helpers
    # ------------------------------------------------------------------

    async def _openrouter_generate(
        self,
        model: str,
        prompt: str,
        system_prompt: Optional[str],
        image_data: Optional[bytes],
        max_tokens: int,
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})

        if image_data:
            image_b64 = base64.b64encode(image_data).decode("utf-8")
            messages.append({
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"}},
                ],
            })
        else:
            messages.append({"role": "user", "content": prompt})

        response = await self._openai.chat.completions.create(
            model=model,
            messages=messages,
            temperature=GENERATION_CONFIG.get("temperature", 0.7),
            max_tokens=max_tokens,
            extra_headers=self._openrouter_headers,
        )
        return response.choices[0].message.content

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def generate_pro(
        self,
        prompt: str,
        image_data: Optional[bytes] = None,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate using the Pro-tier model (vision + reasoning)."""
        token_limit = max_tokens if max_tokens is not None else GENERATION_CONFIG.get("max_output_tokens", 8192)
        async with self.semaphore:
            try:
                logger.debug("LLM request: Pro model=%s prompt_len=%d has_image=%s max_tokens=%d",
                             self.pro_model, len(prompt), bool(image_data), token_limit)
                if _USE_ANTHROPIC:
                    content = await self._anthropic_generate(
                        self.pro_model, prompt, system_prompt, image_data, token_limit
                    )
                else:
                    content = await self._openrouter_generate(
                        self.pro_model, prompt, system_prompt, image_data, token_limit
                    )
                logger.debug("LLM response: Pro response_len=%d", len(content or ""))
                return content
            except Exception as e:
                logger.error("LLM error (Pro): %s", str(e), exc_info=True)
                raise RuntimeError(f"LLM API error (Pro): {e}")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    async def generate_flash(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        max_tokens: Optional[int] = None,
    ) -> str:
        """Generate using the Flash-tier model (text-only, high throughput)."""
        token_limit = max_tokens if max_tokens is not None else GENERATION_CONFIG.get("max_output_tokens", 8192)
        async with self.semaphore:
            try:
                logger.debug("LLM request: Flash model=%s prompt_len=%d max_tokens=%d",
                             self.flash_model, len(prompt), token_limit)
                if _USE_ANTHROPIC:
                    content = await self._anthropic_generate(
                        self.flash_model, prompt, system_prompt, None, token_limit
                    )
                else:
                    content = await self._openrouter_generate(
                        self.flash_model, prompt, system_prompt, None, token_limit
                    )
                logger.debug("LLM response: Flash response_len=%d", len(content or ""))
                return content
            except Exception as e:
                logger.error("LLM error (Flash): %s", str(e), exc_info=True)
                raise RuntimeError(f"LLM API error (Flash): {e}")

    async def batch_generate_flash(self, prompts: List[str]) -> List[str]:
        """Batch generate using Flash for high throughput."""
        tasks = [self.generate_flash(prompt) for prompt in prompts]
        return await asyncio.gather(*tasks, return_exceptions=True)

    def parse_json_response(self, response: str) -> Dict[str, Any]:
        """Extract JSON from LLM response with fallback parsing."""
        if not response:
            raise ValueError("Empty response from API")

        if "```json" in response:
            json_str = response.split("```json")[1].split("```")[0].strip()
        elif "```" in response:
            json_str = response.split("```")[1].split("```")[0].strip()
        else:
            json_str = response.strip()

        try:
            return json.loads(json_str)
        except json.JSONDecodeError as e:
            try:
                cleaned = re.sub(r'\s+', ' ', json_str.replace('\n', ' ').replace('\r', ' ').replace('\t', ' '))
                return json.loads(cleaned)
            except Exception:
                pass

            try:
                start = response.find('{')
                end = response.rfind('}')
                if start != -1 and end != -1 and end > start:
                    chunk = re.sub(r'\s+', ' ', response[start:end + 1].replace('\n', ' '))
                    return json.loads(chunk)
            except Exception:
                pass

            raise ValueError(f"Failed to parse JSON. Error: {e}. Preview: {response[:300]}")


# Global singleton
gemini_client = GeminiClient()
