"""
Tests for filter_text_parser — pure logic, no GPU or camera required.
"""
import pytest
from wardrobe_vision_engine.core.filter_text_parser import (
    parse_filter_text,
    matches_filter,
    get_filter_info,
    GARMENT_CLASS_MAPPINGS,
    COCO_CLASS_MAPPINGS,
)


# ---------------------------------------------------------------------------
# parse_filter_text
# ---------------------------------------------------------------------------

class TestParseFilterText:

    def test_color_and_class(self):
        color, cls = parse_filter_text("red t-shirt")
        assert color == "red"
        assert cls == "top"

    def test_blue_dress(self):
        color, cls = parse_filter_text("blue dress")
        assert color == "blue"
        assert cls == "dress"

    def test_color_only(self):
        color, cls = parse_filter_text("red")
        assert color == "red"
        assert cls is None

    def test_class_only(self):
        color, cls = parse_filter_text("t-shirt")
        assert color is None
        assert cls == "top"

    def test_empty_string(self):
        color, cls = parse_filter_text("")
        assert color is None
        assert cls is None

    def test_whitespace_only(self):
        color, cls = parse_filter_text("   ")
        assert color is None
        assert cls is None

    def test_case_insensitive(self):
        color, cls = parse_filter_text("RED T-SHIRT")
        assert color == "red"
        assert cls == "top"

    def test_grey_alias(self):
        color, cls = parse_filter_text("grey coat")
        assert color == "grey"
        assert cls == "outerwear"

    def test_trousers_alias(self):
        color, cls = parse_filter_text("black pants")
        assert color == "black"
        assert cls == "trousers"

    def test_coco_class_mappings(self):
        color, cls = parse_filter_text("blue car", class_mappings=COCO_CLASS_MAPPINGS)
        assert color == "blue"
        assert cls == "car"

    def test_unknown_text_returns_none_none(self):
        color, cls = parse_filter_text("xyzzy foobar")
        assert color is None
        assert cls is None

    def test_orange_class_vs_orange_color(self):
        color, cls = parse_filter_text("orange orange", class_mappings=COCO_CLASS_MAPPINGS)
        assert color == "orange"

    def test_jacket_maps_to_outerwear(self):
        _, cls = parse_filter_text("green jacket")
        assert cls == "outerwear"

    def test_leading_trailing_whitespace(self):
        color, cls = parse_filter_text("  yellow skirt  ")
        assert color == "yellow"
        assert cls == "skirt"


# ---------------------------------------------------------------------------
# matches_filter
# ---------------------------------------------------------------------------

class TestMatchesFilter:

    def test_no_filter_always_matches(self):
        assert matches_filter("red", "top", None, None) is True

    def test_color_match(self):
        assert matches_filter("red", "top", "red", None) is True

    def test_color_no_match(self):
        assert matches_filter("blue", "top", "red", None) is False

    def test_class_match(self):
        assert matches_filter("red", "top", None, "top") is True

    def test_class_no_match(self):
        assert matches_filter("red", "dress", None, "top") is False

    def test_color_and_class_both_match(self):
        assert matches_filter("red", "top", "red", "top") is True

    def test_color_and_class_color_mismatch(self):
        assert matches_filter("blue", "top", "red", "top") is False

    def test_color_and_class_class_mismatch(self):
        assert matches_filter("red", "dress", "red", "top") is False

    def test_grey_gray_normalization(self):
        assert matches_filter("grey", "top", "gray", None) is True
        assert matches_filter("gray", "top", "grey", None) is True

    def test_case_insensitive_class(self):
        assert matches_filter("red", "TOP", None, "top") is True

    def test_case_insensitive_color(self):
        assert matches_filter("RED", "top", "red", None) is True


# ---------------------------------------------------------------------------
# get_filter_info
# ---------------------------------------------------------------------------

class TestGetFilterInfo:

    def test_full_info(self):
        info = get_filter_info("red t-shirt")
        assert info["color"] == "red"
        assert info["class"] == "top"
        assert info["original_text"] == "red t-shirt"
        assert "color" in info["description"]
        assert "class" in info["description"]

    def test_color_only_info(self):
        info = get_filter_info("blue")
        assert info["color"] == "blue"
        assert info["class"] is None
        assert "color" in info["description"]

    def test_empty_returns_no_filter(self):
        info = get_filter_info("")
        assert info["description"] == "no filter"
        assert info["color"] is None
        assert info["class"] is None
