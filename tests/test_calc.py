import unittest

from hamnawa.text.calc import calculation_for


class CalculationTests(unittest.TestCase):
    def test_multiplication(self):
        result = calculation_for("7 کو 8 سے ضرب دیں جواب کیا ہے؟")
        self.assertIsNotNone(result)
        self.assertEqual(result.action, "calc")
        self.assertEqual(result.text, "جواب چھپن ہے۔")

    def test_recognized_number_alias(self):
        result = calculation_for("تیسے کو 2 سے ضرب دیں جواب کیا ہے؟")
        self.assertEqual(result.text, "جواب ساٹھ ہے۔")

    def test_open_question_falls_through(self):
        self.assertIsNone(calculation_for("کراچی میں موسم کیسا ہے؟"))
