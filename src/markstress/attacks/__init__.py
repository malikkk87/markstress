"""Attacks (edits applied to watermarked content) and ready-made attack suites."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

__all__ = ["Attack", "get_suite", "list_suites", "IMAGE_SUITES", "VIDEO_SUITES"]

IMAGE_SUITES = ("none", "quick", "standard")
VIDEO_SUITES = ("video-quick", "video")


@dataclass(frozen=True)
class Attack:
    """One edit applied to watermarked content.

    Image attacks are called as ``attack(image)``; video attacks as
    ``attack(frames, fps)``. Attacks with the same ``family`` are plotted
    together, from the mildest ``level`` to the strongest.
    """

    family: str
    level: str
    fn: Callable = field(repr=False, compare=False)
    axis_label: str = ""
    kind: str = "image"

    @property
    def label(self) -> str:
        return f"{self.family} {self.level}" if self.level else self.family

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)


def get_suite(name: str) -> list[Attack]:
    """Return the attacks of a named suite (see :func:`list_suites`)."""
    if name in IMAGE_SUITES:
        from .image import image_suite

        return image_suite(name)
    if name in VIDEO_SUITES:
        from .video import video_suite

        return video_suite(name)
    raise KeyError(f"unknown suite {name!r}; choose from {', '.join(IMAGE_SUITES + VIDEO_SUITES)}")


def list_suites() -> dict[str, list[str]]:
    """Map each suite name to the labels of its attacks."""
    return {name: [a.label for a in get_suite(name)] for name in IMAGE_SUITES + VIDEO_SUITES}
