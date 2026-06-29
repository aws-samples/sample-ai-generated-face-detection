"""Property-based tests for image validation.

Feature: ai-image-generation-detection
Property 20: format / size / dimensions are validated before any AWS call (Req 23)
"""

from hypothesis import given, settings
from hypothesis import strategies as st

from src.config import Config
from src.utils import (
    validate_image_dimensions,
    validate_image_format,
    validate_image_size,
)


class TestImageFormatProperty:
    @given(fmt=st.sampled_from(Config.SUPPORTED_IMAGE_FORMATS))
    @settings(max_examples=10, deadline=None)
    def test_supported_accepted(self, fmt):
        assert validate_image_format(fmt, Config.SUPPORTED_IMAGE_FORMATS)
        assert validate_image_format(fmt.lower(), Config.SUPPORTED_IMAGE_FORMATS)

    @given(fmt=st.text(min_size=1, max_size=10).filter(
        lambda s: s.upper() not in {f.upper() for f in Config.SUPPORTED_IMAGE_FORMATS}))
    @settings(max_examples=15, deadline=None)
    def test_unsupported_rejected(self, fmt):
        assert not validate_image_format(fmt, Config.SUPPORTED_IMAGE_FORMATS)


class TestImageSizeProperty:
    @given(size_mb=st.integers(min_value=0, max_value=Config.MAX_IMAGE_SIZE_MB))
    @settings(max_examples=15, deadline=None)
    def test_within_limit_accepted(self, size_mb):
        assert validate_image_size(size_mb * 1024 * 1024, Config.MAX_IMAGE_SIZE_MB)

    @given(size_mb=st.integers(
        min_value=Config.MAX_IMAGE_SIZE_MB + 1, max_value=Config.MAX_IMAGE_SIZE_MB + 100))
    @settings(max_examples=15, deadline=None)
    def test_over_limit_rejected(self, size_mb):
        assert not validate_image_size(size_mb * 1024 * 1024, Config.MAX_IMAGE_SIZE_MB)


class TestImageDimensionsProperty:
    @given(
        w=st.integers(min_value=1, max_value=Config.MAX_IMAGE_DIMENSIONS),
        h=st.integers(min_value=1, max_value=Config.MAX_IMAGE_DIMENSIONS),
    )
    @settings(max_examples=15, deadline=None)
    def test_within_dims_accepted(self, w, h):
        assert validate_image_dimensions(w, h, Config.MAX_IMAGE_DIMENSIONS)

    @given(
        w=st.integers(min_value=Config.MAX_IMAGE_DIMENSIONS + 1,
                      max_value=Config.MAX_IMAGE_DIMENSIONS * 2),
        h=st.integers(min_value=1, max_value=Config.MAX_IMAGE_DIMENSIONS),
    )
    @settings(max_examples=15, deadline=None)
    def test_over_width_rejected(self, w, h):
        assert not validate_image_dimensions(w, h, Config.MAX_IMAGE_DIMENSIONS)
