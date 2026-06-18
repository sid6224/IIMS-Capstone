import re
from typing import Dict

import requests
from bs4 import BeautifulSoup


class WebRetriever:
    def fetch(self, url: str, timeout: int = 10, max_chars: int = 4000) -> Dict[str, str]:
        if not url:
            return {"url": "", "text": "", "status": "not_requested"}

        if not re.match(r"^https?://", url.strip(), flags=re.IGNORECASE):
            return {"url": url, "text": "", "status": "invalid_url"}

        try:
            response = requests.get(url, timeout=timeout)
            response.raise_for_status()
            soup = BeautifulSoup(response.text, "html.parser")

            for tag in soup(["script", "style", "noscript"]):
                tag.extract()

            text = " ".join(soup.get_text(separator=" ").split())
            return {
                "url": url,
                "text": text[:max_chars],
                "status": "ok",
            }
        except Exception as exc:  # noqa: BLE001
            return {
                "url": url,
                "text": "",
                "status": f"error: {exc}",
            }
