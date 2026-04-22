"""Tests for video utility modules (import check only)."""


class TestConvertVideosToTeams:

    def test_module_imports(self):
        from wardrobe_vision_engine.utils import convert_videos  # noqa: F401


class TestCleanupCorruptedVideos:

    def test_module_imports(self):
        from wardrobe_vision_engine.utils import cleanup_corrupted_videos  # noqa: F401
