"""Shared protocol for the example subnet (fixture, not a live subnet)."""


class ImageSynapse:
    """Request/response contract between validators and miners."""

    prompt: str = ""
    image_url: str = ""
