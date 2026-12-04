import unittest

from hamnawa.text.voice import VoiceStreamNormalizer, normalize_urdu_for_voice


class VoiceTests(unittest.TestCase):
    def test_streaming_is_independent_of_chunk_boundaries(self):
        text = "آج 24 روپے ہیں۔ پھر 8:45 پر ملاقات ہوگی۔"
        def streamed(width):
            normalizer = VoiceStreamNormalizer()
            output = [normalizer.push_text(text[i:i+width]) for i in range(0, len(text), width)]
            return "".join(output) + normalizer.flush()

        self.assertEqual(streamed(1), streamed(5))
        self.assertIn("چوبیس", streamed(1))

    def test_devanagari_number_word_uses_urdu_lexicon(self):
        self.assertEqual(normalize_urdu_for_voice("सौ روپے"), "سو روپے")

    def test_drops_thinking_wrapper(self):
        self.assertNotIn("ignore", normalize_urdu_for_voice("<think>ignore this</think>آج موسم اچھا ہے۔"))
        self.assertIn("موسم", normalize_urdu_for_voice("<think>ignore this</think>آج موسم اچھا ہے۔"))
