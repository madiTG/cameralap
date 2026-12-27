import unittest

from cameralap.ui_icons import ICON_NAMES, render_app_icon, render_icon


class IconRenderTests(unittest.TestCase):
    def test_all_icons_render_with_transparent_corners(self):
        for name in ICON_NAMES:
            with self.subTest(icon=name):
                image = render_icon(name, 18, "#e8eef5")
                self.assertEqual(image.mode, "RGBA")
                self.assertEqual(image.size, (18, 18))
                alpha = image.getchannel("A")
                self.assertIsNotNone(alpha.getbbox(), f"Ikona {name} jest pusta")
                self.assertEqual(alpha.getpixel((0, 0)), 0, f"Ikona {name} nie ma przezroczystego tła")
                self.assertEqual(alpha.getpixel((17, 17)), 0, f"Ikona {name} nie ma przezroczystego tła")

    def test_icon_uses_requested_size_and_color(self):
        small = render_icon("play", 16, "#ff6b00")
        large = render_icon("play", 32, "#ff6b00")
        self.assertEqual(small.size, (16, 16))
        self.assertEqual(large.size, (32, 32))
        # Środek trójkąta "play" jest wypełniony kolorem ikony.
        pixel = small.getpixel((8, 8))
        self.assertGreater(pixel[3], 200)
        self.assertGreater(pixel[0], 200)
        self.assertLess(pixel[2], 80)

    def test_unknown_icon_raises(self):
        with self.assertRaises(ValueError):
            render_icon("nie-ma-takiej", 18, "#ffffff")

    def test_app_icon_has_dark_badge_with_transparent_corners(self):
        image = render_app_icon(64)
        self.assertEqual(image.mode, "RGBA")
        self.assertEqual(image.size, (64, 64))
        alpha = image.getchannel("A")
        self.assertEqual(alpha.getpixel((0, 0)), 0)
        self.assertEqual(alpha.getpixel((63, 63)), 0)
        self.assertGreater(alpha.getpixel((32, 32)), 200)


if __name__ == "__main__":
    unittest.main()
