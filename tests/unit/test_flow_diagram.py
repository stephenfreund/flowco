"""UI version 2 output images: served from the same origin as the page."""

import pytest

pytest.importorskip("streamlit_flow")

from flowco.ui.flow_diagram import _absolute_url


@pytest.mark.parametrize(
    "page, expected",
    [
        ("http://localhost:8501/", "http://localhost:8501/media/abc.png"),
        ("http://localhost:8501/check", "http://localhost:8501/media/abc.png"),
        ("https://go-flow.co/", "https://go-flow.co/media/abc.png"),
    ],
)
def test_image_url_keeps_page_scheme(page, expected):
    assert _absolute_url(page, "/media/abc.png") == expected
