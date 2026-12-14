from __future__ import annotations

import json
import mimetypes
from pathlib import Path
from typing import Any

from google import genai
from google.genai import types

from agent.rate_limiter import RateLimitedCaller


INSPECTION_VERSION = "v2_timestamped_frames"


class CreativeCache:
    """Caches multimodal creative inspections keyed by media_path."""

    def __init__(
        self,
        cache_path: str | Path = "code/.cache/creative_cache.json",
        dataset_dir: str | Path = "dataset",
        model_name: str = "gemini-3.5-flash-lite",
    ) -> None:
        self.cache_path = Path(cache_path)
        self.dataset_dir = Path(dataset_dir)
        self.model_name = model_name
        self._data: dict[str, str] = {}
        if self.cache_path.exists():
            self._data = json.loads(self.cache_path.read_text(encoding="utf-8"))

    def _save(self) -> None:
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)
        self.cache_path.write_text(json.dumps(self._data, indent=2), encoding="utf-8")

    def get_or_inspect(
        self,
        media_path: str,
        client: genai.Client,
        caller: RateLimitedCaller,
    ) -> str:
        if not media_path:
            return ""
        cache_key = f"{INSPECTION_VERSION}:{media_path}"
        if cache_key in self._data:
            return self._data[cache_key]

        parts_list: list[Any] = []
        file_paths = [p.strip() for p in media_path.splitlines() if p.strip()]
        for rel in file_paths:
            full = self.dataset_dir / rel
            if not full.exists():
                continue
            mime, _ = mimetypes.guess_type(str(full))
            mime = mime or "application/octet-stream"
            data = full.read_bytes()
            parts_list.append(types.Part.from_bytes(data=data, mime_type=mime))

        if not parts_list:
            return "Media file not found on disk."

        prompt = (
            "Inspect this ad creative objectively. List: "
            "(1) exact on-screen text or headlines verbatim, "
            "(2) key visual subjects, framing, and setting, "
            "(3) for video, an exhaustive MM:SS-MM:SS timestamped breakdown of every distinct scene/shot (describing what is visibly shown in the frames at that timestamp, and when the CTA or product demo appears). "
            "Be concise and factual; do not invent details."
        )
        parts_list.append(prompt)

        resp = caller.call_with_retry(
            self.model_name,
            lambda: client.models.generate_content(model=self.model_name, contents=parts_list),
        )
        text = resp.text or ""
        self._data[cache_key] = text
        self._save()
        return text
