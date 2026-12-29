import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from examples import camera_preview


class CameraPreparationTests(unittest.TestCase):
    def test_far_uses_full_resolution_before_mirroring(self):
        source = np.zeros((1080, 1920, 3), dtype=np.uint8)
        source[270, 1229] = (7, 8, 9)
        crop = camera_preview._far_crop(source, 2, .5, .5)
        self.assertEqual(crop.shape, (540, 540, 3))
        self.assertTrue(np.shares_memory(source, crop))
        self.assertEqual(camera_preview._prepare_image(crop)[0, 0].tolist(), [7, 8, 9])

    def test_far_center_uses_mirrored_coordinates_and_clamps_to_edges(self):
        source = np.arange(120).reshape(10, 12)
        for x, y, expected in [(0, 0, source[:5, -5:]), (1, 1, source[-5:, :5]),
                               (.75, .25, source[:5, :5])]:
            self.assertTrue(np.array_equal(camera_preview._far_crop(source, 2, x, y), expected))

    def test_far_is_opt_in_and_accepts_a_lower_center(self):
        for args, expected in [([], None), (["--far"], (2, .5, .5)),
                               (["--far", "3", "--center", ".5", ".7"], (3, .5, .7))]:
            with patch("sys.argv", ["preview", *args]), patch.object(camera_preview, "run") as run:
                camera_preview.main()
                self.assertEqual(run.call_args.kwargs["far"], expected)

    def test_dark_frame_gain_is_capped_and_saturates_without_wrapping(self):
        for value, expected in [(0, 0), (10, 40), (35, 90), (89, 90), (90, 90), (151, 151)]:
            with self.subTest(value=value):
                image = np.full((64, 64, 3), value, np.uint8)
                image[1, 1] = 200
                camera_preview._brighten_if_dark(image)
                self.assertEqual(image[0, 0, 0], expected)
                self.assertEqual(image[1, 1, 0], min(255, round(200 * expected / value)) if value else 200)

    def test_normal_light_keeps_pixels_unchanged(self):
        source = np.random.default_rng(8).integers(256, size=(540, 960, 3), dtype=np.uint8)
        image = source.copy()
        camera_preview._brighten_if_dark(image)
        self.assertTrue(np.array_equal(image, source))

    def test_request_30_only_for_slow_or_unknown_camera_rate(self):
        for fps in (-1, 0, 20, 29.97, 30, 60):
            camera = Mock()
            camera.get.side_effect = {cv2.CAP_PROP_FRAME_WIDTH: 1280,
                                      cv2.CAP_PROP_FRAME_HEIGHT: 720,
                                      cv2.CAP_PROP_FPS: fps}.__getitem__
            camera_preview._configure_capture(camera)
            if fps < 29.9:
                camera.set.assert_called_once_with(cv2.CAP_PROP_FPS, 30)
            else:
                camera.set.assert_not_called()

    def test_restore_resolution_when_fps_request_changes_mode(self):
        camera = Mock()
        camera.get.side_effect = [1280, 720, 20, 1280, 720, 640, 480]
        camera_preview._configure_capture(camera)
        self.assertEqual([call.args for call in camera.set.call_args_list], [
            (cv2.CAP_PROP_FPS, 30), (cv2.CAP_PROP_FPS, 20),
            (cv2.CAP_PROP_FRAME_WIDTH, 1280), (cv2.CAP_PROP_FRAME_HEIGHT, 720)])

    def test_reused_buffer_tracks_new_pixels_and_aspect_ratio(self):
        buffer = None
        for height, value in ((1080, 11), (1080, 92), (960, 134)):
            image = np.full((height, 1920, 3), value, np.uint8)
            image[:, :960] = (1, 2, 3)
            result = camera_preview._prepare_image(image, buffer)
            if buffer is not None and buffer.shape == result.shape:
                self.assertIs(result, buffer)
            expected = cv2.flip(cv2.resize(image, (960, height // 2)), 1)
            self.assertTrue(np.array_equal(result, expected))
            buffer = result

    def test_inference_pixels_match_original_without_mutating_capture(self):
        rng = np.random.default_rng(42)
        for width, height in ((640, 480), (960, 540), (1281, 721), (1920, 1080)):
            with self.subTest(width=width):
                image = rng.integers(256, size=(height, width, 3), dtype=np.uint8)
                original = image.copy()
                expected = original
                if width > 960:
                    expected = cv2.resize(original, (960, round(960 * height / width)))
                actual = camera_preview._prepare_image(image)
                self.assertTrue(np.array_equal(actual, cv2.flip(expected, 1)))
                self.assertTrue(np.array_equal(image, original))

    def test_win32_dispatches_keys_without_sleep(self):
        with patch.object(camera_preview, "cv2") as ui:
            ui.currentUIFramework.return_value = "WIN32"
            ui.pollKey.side_effect = [-1, 27, ord("q"), ord("s")]
            self.assertEqual([camera_preview._preview_key() for _ in range(4)],
                             [255, 27, ord("q"), ord("s")])
            ui.waitKey.assert_not_called()
