import os
from typing import Any

import requests


class ApiClient:
    def __init__(self) -> None:
        self.base_url = os.getenv("BACKEND_API_URL", "http://localhost:8000/api")

    def upload_pdf(
        self,
        file_name: str,
        file_bytes: bytes,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
        embedding_model: str | None = None,
    ) -> dict[str, Any]:
        files = {"file": (file_name, file_bytes, "application/pdf")}
        data: dict[str, Any] = {}
        if chunk_size is not None:
            data["chunk_size"] = int(chunk_size)
        if chunk_overlap is not None:
            data["chunk_overlap"] = int(chunk_overlap)
        if embedding_model:
            data["embedding_model"] = embedding_model.strip()

        response = requests.post(f"{self.base_url}/upload", files=files, data=data, timeout=180)
        self._raise_for_error(response)
        return response.json()

    def chat(
        self,
        question: str,
        top_k: int = 5,
        use_rag: bool = True,
        temperature: float = 0.2,
        max_tokens: int = 900,
    ) -> dict[str, Any]:
        payload = {
            "question": question,
            "top_k": top_k,
            "use_rag": use_rag,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        response = requests.post(f"{self.base_url}/chat", json=payload, timeout=180)
        self._raise_for_error(response)
        return response.json()

    def list_indexed_pdfs(self) -> list[dict[str, Any]]:
        response = requests.get(f"{self.base_url}/pdfs", timeout=60)
        self._raise_for_error(response)
        data = response.json()
        return data if isinstance(data, list) else []

    def clear_cache(self) -> dict[str, Any]:
        response = requests.delete(f"{self.base_url}/cache", timeout=120)
        self._raise_for_error(response)
        return response.json()

    @staticmethod
    def _raise_for_error(response: requests.Response) -> None:
        if response.ok:
            return
        try:
            detail = response.json().get("detail", response.text)
        except ValueError:
            detail = response.text
        raise RuntimeError(f"Erro na API ({response.status_code}): {detail}")
