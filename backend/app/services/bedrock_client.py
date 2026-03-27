import json
from typing import Any

import boto3

from app.core.config import settings


class BedrockClient:
    def __init__(self) -> None:
        client_args: dict[str, str] = {"region_name": settings.aws_region}
        if settings.aws_access_key_id:
            client_args["aws_access_key_id"] = settings.aws_access_key_id
        if settings.aws_secret_access_key:
            client_args["aws_secret_access_key"] = settings.aws_secret_access_key

        # AWS_BEARER_TOKEN_BEDROCK is accepted in configuration for compatibility,
        # but boto3 bedrock-runtime authentication is based on AWS credentials.
        self._runtime = boto3.client("bedrock-runtime", **client_args)

    def embed_text(self, text: str, model_id: str | None = None) -> list[float]:
        body = {"inputText": text}
        selected_model_id = (model_id or settings.bedrock_embeddings_model_id).strip()
        if not selected_model_id:
            selected_model_id = settings.bedrock_embeddings_model_id

        response = self._runtime.invoke_model(
            modelId=selected_model_id,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json",
        )
        payload = self._read_body(response)
        embedding = payload.get("embedding")
        if not embedding:
            raise RuntimeError("Falha ao gerar embedding com Bedrock")
        return embedding

    def generate_answer(self, prompt: str, temperature: float = 0.2, max_tokens: int = 900) -> str:
        safe_temperature = max(0.0, min(1.0, float(temperature)))
        safe_max_tokens = max(100, min(4096, int(max_tokens)))
        body = {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": safe_max_tokens,
            "temperature": safe_temperature,
            "messages": [
                {
                    "role": "user",
                    "content": [{"type": "text", "text": prompt}],
                }
            ],
        }

        response = self._runtime.invoke_model(
            modelId=settings.bedrock_chat_model_id,
            body=json.dumps(body),
            contentType="application/json",
            accept="application/json",
        )
        payload = self._read_body(response)
        blocks = payload.get("content", [])
        text_blocks = [item.get("text", "") for item in blocks if item.get("type") == "text"]
        result = "\n".join(block for block in text_blocks if block).strip()
        if not result:
            raise RuntimeError("Falha ao gerar resposta com o modelo de chat")
        return result

    def extract_text_from_image_with_maverick(self, image_bytes: bytes, media_type: str) -> str:
        prompt = (
            "Extraia todo o texto visivel desta pagina de documento. "
            "Retorne apenas o texto extraido em pt-BR, preservando quebras de linha quando fizer sentido. "
            "Nao explique e nao resuma."
        )
        response = self._runtime.converse(
            modelId=settings.model_id_maverick,
            messages=[
                {
                    "role": "user",
                    "content": [
                        {"text": prompt},
                        {
                            "image": {
                                "format": media_type.split("/")[-1],
                                "source": {"bytes": image_bytes},
                            }
                        },
                    ],
                }
            ],
            inferenceConfig={"maxTokens": 2200, "temperature": 0.0},
        )

        content_blocks = response.get("output", {}).get("message", {}).get("content", [])
        text = "\n".join(item.get("text", "") for item in content_blocks if "text" in item).strip()
        if not text:
            raise RuntimeError("Falha ao extrair texto com Maverick")
        return text

    @staticmethod
    def _read_body(response: dict[str, Any]) -> dict[str, Any]:
        body = response.get("body")
        if body is None:
            return {}
        raw = body.read() if hasattr(body, "read") else body
        if isinstance(raw, bytes):
            raw = raw.decode("utf-8")
        return json.loads(raw)
