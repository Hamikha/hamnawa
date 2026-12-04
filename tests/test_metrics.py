import unittest
import numpy as np
from hamnawa.ears.evaluate import paired_delta, summarize_nonspeech, summarize_speech, utterance_counts
from hamnawa.ears.noise import strip_fillers
from hamnawa.text.normalize import normalize_urdu_for_wer

class MetricTests(unittest.TestCase):
    def test_corpus_wer_counts(self):
        pairs = [("ایک دو تین", "ایک"), ("چار", "چار")]
        rows = [dict(ref=r, hyp=h, counts=utterance_counts(r, h, normalize_urdu_for_wer)) for r, h in pairs]
        summary = summarize_speech(rows, b=50)
        self.assertEqual(summary["wer"], 50.0)
        self.assertEqual(summary["n"], 2)

    def test_paired_delta(self):
        a, b, sizes = (np.array(x) for x in ([0, 0], [1, 1], [2, 2]))
        result = paired_delta(a, b, sizes, b=50)
        self.assertEqual((result["delta_pp"], result["ci_lo"], result["ci_hi"]), (-50.0, -50.0, -50.0))

    def test_nonspeech(self):
        rows = [dict(hyp="", subset="noise"), dict(hyp="موسم", subset="noise")]
        self.assertEqual(summarize_nonspeech(rows, strip_fillers)["hallucination_pct"], 50.0)

if __name__ == "__main__":
    unittest.main()
