
"""Gemini-powered question answering over stored drone video analysis."""

import json
import logging
import traceback
from typing import Any

from google import genai
from google.genai import types
from pydantic import BaseModel, Field

from app.config import Settings

logger = logging.getLogger("drone_security_analyst.video_qa")


class VideoQARequest(BaseModel):
    question: str = Field(min_length=3, max_length=1000)


class VideoQAError(RuntimeError):
    """Raised when video question answering fails."""


class VideoQAConfigurationError(VideoQAError):
    """Raised when Gemini is not configured."""


class VideoQAService:
    def __init__(self, settings: Settings, client: Any | None = None):
        self.settings = settings
        self.client = client

    def _get_client(self) -> Any:
        if self.client is not None:
            return self.client

        if (
            not self.settings.is_gemini_configured
            or self.settings.gemini_api_key is None
        ):
            raise VideoQAConfigurationError(
                "Gemini is not configured. Check the backend environment settings."
            )

        timeout_ms = int(self.settings.gemini_timeout_seconds * 1000)

        self.client = genai.Client(
            api_key=self.settings.gemini_api_key.get_secret_value(),
            http_options=types.HttpOptions(timeout=timeout_ms),
        )

        return self.client

    def answer_question(
        self,
        question: str,
        context: dict[str, Any],
    ) -> dict[str, str]:
        """Answer questions using only supplied stored video evidence."""

        try:
            client = self._get_client()

            context_text = json.dumps(
                context,
                ensure_ascii=False,
                default=str,
            )

            # Keep the prompt bounded.
            context_text = context_text[:30000]

            alert_review_summary = context.get(
                "alert_review_summary"
            )

            alert_review_text = json.dumps(
                alert_review_summary,
                ensure_ascii=False,
                default=str,
            ) if alert_review_summary is not None else (
                "Alert review counts are unavailable."
            )

            prompt = f"""
You are a cautious Drone Security Video QA assistant.

Answer the user's question using ONLY the supplied stored video data.

GENERAL RULES:
1. Do not invent events, objects, people, timestamps, or alert details.
2. If the available evidence does not answer the question, say so clearly.
3. Distinguish AI-generated observations from human review decisions.
4. Never describe ordinary activity as a security threat without evidence.
5. Do not identify people or infer sensitive personal attributes.
6. Include relevant frame IDs, timestamps, alert IDs, or event IDs when available.
7. Keep the answer clear and concise.
8. If the data contains conflicting evidence, explain the conflict.

CRITICAL ALERT REVIEW RULES:
1. Use the ALERT REVIEW SUMMARY below as the authoritative source
   for alert review counts.
2. pending_review means the alert is awaiting human review.
3. confirmed means a human reviewer marked the alert as confirmed.
4. escalated means a human reviewer escalated the alert.
5. dismissed means a human reviewer dismissed the alert.
6. If the confirmed count is greater than zero, NEVER say that
   there are no human-confirmed alerts.
7. A confirmed review status means the reviewer confirmed the
   alert record. It does NOT independently prove that a real-world
   security incident occurred.
8. Do not confuse AI-generated security observations with human
   review decisions.
9. When asked for alert counts, report the exact counts from the
   ALERT REVIEW SUMMARY.
10. If review counts are unavailable, explicitly say they are unavailable.
11. Do not infer missing counts or change the supplied counts.

ALERT REVIEW SUMMARY:
{alert_review_text}

USER QUESTION:
{question}

STORED VIDEO CONTEXT:
{context_text}
"""

            logger.info(
                "Starting Video QA request. Video context size: %s characters.",
                len(context_text),
            )

            response = client.models.generate_content(
                model=self.settings.gemini_model,
                contents=prompt,
            )

            answer = (response.text or "").strip()

            if not answer:
                raise VideoQAError("Gemini returned an empty answer.")

            logger.info("Video QA request completed successfully.")

            return {
                "answer": answer,
                "model": self.settings.gemini_model,
            }

        except VideoQAError:
            logger.exception("Video QA application error.")
            raise

        except Exception as exc:
            logger.error(
                "========== VIDEO QA ERROR ==========\n%s\n"
                "Exception type: %s\n"
                "Exception message: %s\n"
                "========== END VIDEO QA ERROR ==========",
                traceback.format_exc(),
                type(exc).__name__,
                str(exc),
            )

            raise VideoQAError(
                f"Video QA failed: {type(exc).__name__}: {str(exc)[:500]}"
            ) from exc
