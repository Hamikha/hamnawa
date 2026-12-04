import unittest

from hamnawa.text.numbers import int_to_urdu, prepare_urdu_for_tts, unify_digits


class NumberTests(unittest.TestCase):
    def test_mixed_digit_scripts(self):
        self.assertEqual(unify_digits("۱٢۳"), "123")

    def test_currency_verbalization(self):
        self.assertEqual(int_to_urdu(1400), "ایک ہزار چار سو")
        self.assertIn("چوبیس روپے", prepare_urdu_for_tts("24 روپے"))
