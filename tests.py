import unittest

import dopamine_predictor as dp


class MetadataFeatureTests(unittest.TestCase):
    def test_numbers_questions_and_you(self):
        f = dp.metadata_features("How $100 a month made you rich in 1994?", "desc", 3, 40)
        self.assertEqual(f["title_has_number"], 1.0)
        self.assertEqual(f["title_has_question"], 1.0)
        self.assertEqual(f["title_has_you"], 1.0)
        self.assertEqual(f["is_short"], 1.0)

    def test_long_video_is_not_short(self):
        f = dp.metadata_features("Plain title", "", 0, 600)
        self.assertEqual(f["is_short"], 0.0)
        self.assertEqual(f["desc_cta"], 0.0)

    def test_description_signals(self):
        desc = "Chapters\n0:00 intro\nSubscribe for more https://example.com #money"
        f = dp.metadata_features("t", desc, 2, 300)
        self.assertEqual(f["desc_chapters"], 1.0)
        self.assertEqual(f["desc_cta"], 1.0)
        self.assertEqual(f["desc_link"], 1.0)
        self.assertEqual(f["desc_hashtags"], 1.0)

    def test_arousal_and_debate_signals(self):
        f = dp.metadata_features(
            "Banks are a scam - stop doing this", "Comment below, prove me wrong", 0, 45
        )
        self.assertGreater(f["title_outrage"], 0.0)
        self.assertEqual(f["title_callout"], 1.0)
        self.assertEqual(f["desc_debate_invite"], 1.0)

    def test_us_vs_them_and_strong_claims(self):
        f = dp.metadata_features("Why they never want you to know this", "", 0, 45)
        self.assertGreater(f["title_us_vs_them"], 0.0)
        self.assertGreater(f["title_strong_claim"], 0.0)


class TranscriptTests(unittest.TestCase):
    def test_greeting_hook_scores_low(self):
        text = "Hey guys welcome back to the channel. Today we talk about index funds and how they work."
        sub, notes = dp.transcript_features(text, 30)
        self.assertLess(sub["hook"], 0.3)
        self.assertIn("filler", notes["hook"])

    def test_question_hook_scores_high(self):
        text = "Why does a $100 a month habit beat a lump sum? Here's the thing. The answer is time."
        sub, notes = dp.transcript_features(text, 12)
        self.assertGreaterEqual(sub["hook"], 0.9)
        self.assertIn("question", notes["hook"])

    def test_open_loops_and_payoff_detected(self):
        text = (
            "But here's the thing. Stay till the end. " * 3
            + "In the end, the answer is compounding. Subscribe if this helped."
        )
        sub, notes = dp.transcript_features(text, 40)
        self.assertGreater(sub["open_loops"], 0.5)
        self.assertGreater(sub["payoff"], 0.5)
        self.assertGreater(sub["cta"], 0.4)

    def test_arousal_and_reply_invite(self):
        text = (
            "Banks are stealing from you and it is a disgrace. They never tell you this. "
            "Prove me wrong in the comments."
        )
        sub, notes = dp.transcript_features(text, 20)
        self.assertGreater(sub["outrage"], 0.4)
        self.assertGreater(sub["us_vs_them"], 0.3)
        self.assertGreater(sub["reply_invite"], 0.5)

    def test_empty_transcript(self):
        sub, _ = dp.transcript_features("", 10)
        self.assertEqual(sub, {})
        self.assertIsNone(dp.transcript_score(sub))

    def test_score_in_range(self):
        text = "Why does this happen? Here's the thing. In the end, the answer is time."
        sub, _ = dp.transcript_features(text, 12)
        score = dp.transcript_score(sub)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)


class ScoringTests(unittest.TestCase):
    def test_score_shape(self):
        model = dp.load_model("model.json")
        res = dp.score(model, title="How $100 a month became $520,043", description="Subscribe", duration_sec=45)
        self.assertGreaterEqual(res["score"], 0)
        self.assertLessEqual(res["score"], 100)
        self.assertIn("disclaimer", res)
        self.assertTrue(res["fired_features"])

    def test_no_transcript_blends_metadata_only(self):
        model = dp.load_model("model.json")
        res = dp.score(model, title="A plain title", duration_sec=45)
        self.assertIsNone(res["transcript_score"])
        self.assertIn("metadata only", res["blend"])


if __name__ == "__main__":
    unittest.main()
