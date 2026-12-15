"""Incremental text segmentation for clause-level streaming synthesis.

The segmenter accepts text fragments and releases completed sentences immediately.
Long unpunctuated input is divided at word boundaries so that model inference
has a bounded input length. It never depends on ASR output.
"""
from __future__ import annotations

import re

_BOUNDARIES = frozenset('.?!;\n。！？；')


class TextSegmenter:
    def __init__(self, max_chars: int = 160):
        if not 20 <= max_chars <= 1000:
            raise ValueError('max_chars must be between 20 and 1000')
        self.max_chars = max_chars
        self.buffer = ''

    def feed(self, fragment: str) -> list[str]:
        if not isinstance(fragment, str):
            raise ValueError('Text fragment must be a string')
        self.buffer += fragment
        return self._pop_ready()

    def _pop_ready(self) -> list[str]:
        ready: list[str] = []
        while self.buffer:
            # Prefer the first punctuation boundary that fits within max_chars.
            cut = next((i + 1 for i, char in enumerate(self.buffer[:self.max_chars])
                        if char in _BOUNDARIES), None)
            if cut is None:
                if len(self.buffer) <= self.max_chars:
                    break
                # Last space before the limit; avoid cutting words when possible.
                cut = self.buffer.rfind(' ', 0, self.max_chars + 1)
                if cut <= 0:
                    cut = self.max_chars
            text = re.sub(r'\s+', ' ', self.buffer[:cut]).strip()
            self.buffer = self.buffer[cut:]
            if text:
                ready.append(text)
        return ready

    def flush(self) -> list[str]:
        ready = self._pop_ready()
        remaining = re.sub(r'\s+', ' ', self.buffer).strip()
        self.buffer = ''
        if remaining:
            ready.append(remaining)
        return ready

    def reset(self) -> None:
        self.buffer = ''


def segment_text(text: str, max_chars: int = 160) -> list[str]:
    cutter = TextSegmenter(max_chars)
    return cutter.feed(text) + cutter.flush()
