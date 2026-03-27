import os
from typing import Any

import requests


class ApiClient:
    def __init__(self) -> None:
        self.base_url = os.getenv("BACKEND_API_URL", "http://localhost:8000/api")

    def upload_pdf(self, file_name: str, file_bytes: bytes) -> dict[str, Any]:
        files = {"file": (file_name, file_bytes, "application/pdf")}
        response = requests.post(f"{self.base_url}/upload", files=files, timeout=180)
        self._raise_for_error(response)
        return response.json()

    def chat(
        self,
        question: str,
        top_k: int = 5,
        use_rag: bool = True,
        temperature: float = 0.2,
    ) -> dict[str, Any]:
        payload = {
            "question": question,
            "top_k": top_k,
            "use_rag": use_rag,
            "temperature": temperature,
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
