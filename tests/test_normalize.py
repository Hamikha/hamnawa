import unittest
from hamnawa.text.normalize import normalize_urdu_for_wer, normalize_urdu_target
from hamnawa.ears.noise import has_non_urdu_script

class NormalizeTests(unittest.TestCase):
    def test_arabic_to_urdu_and_numbers(self):
        self.assertEqual(normalize_urdu_for_wer("كيا، ١٬٢٣٤"), "کیا 1 234")

    def test_blank_and_spacing(self):
        self.assertEqual(normalize_urdu_for_wer(""), "")
        self.assertEqual(normalize_urdu_target("  آج   موسم اچھا ہے  "), "آج موسم اچھا ہے")

    def test_script_filter(self):
        self.assertTrue(has_non_urdu_script("یہ हिन्दी ہے"))
        self.assertFalse(has_non_urdu_script("یہ English ہے"))

if __name__ == "__main__":
    unittest.main()
