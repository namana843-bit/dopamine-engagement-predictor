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


class TranscriptMeasureTests(unittest.TestCase):
    def test_short_text_is_not_measured(self):
        m, notes = dp.transcript_measures("Too short to score.", 10)
        self.assertEqual(m, {})
        self.assertIn("empty", notes)

    def test_greeting_hook_is_flagged(self):
        text = " ".join(
            ["Hey guys welcome back to the channel. Today we talk about index funds "
             "and how they work, and why most people get this wrong."] * 3
        )
        m, notes = dp.transcript_measures(text, 30)
        self.assertEqual(m["t_hook_filler"], 1.0)
        self.assertIn("filler", notes["hook"])

    def test_question_hook_and_reply_invite(self):
        text = " ".join(
            ["Why does a hundred dollars a month beat a lump sum? " * 3,
             "Comment below with your take, I want to argue with you about it. " * 3]
        )
        m, _ = dp.transcript_measures(text, 40)
        self.assertEqual(m["t_hook_question"], 1.0)
        self.assertEqual(m["t_reply_invite"], 1.0)
        self.assertGreater(m["t_you_per_100"], 0.0)

    def test_open_loops_and_payoff_positions(self):
        text = (
            "But here's the thing. Stay till the end. " * 6
            + "In the end, the answer is compounding. Subscribe if this helped."
        )
        m, _ = dp.transcript_measures(text, 40)
        self.assertGreater(m["t_open_loops_per_100"], 0.0)
        self.assertGreater(m["t_payoff_pos"], 0.0)
        self.assertGreater(m["t_cta_pos"], 0.0)


class ModelTests(unittest.TestCase):
    def test_auc_handles_ties_and_perfect_ranking(self):
        self.assertAlmostEqual(dp.auc([0.1, 0.2, 0.8, 0.9], [0, 0, 1, 1]), 1.0)
        self.assertAlmostEqual(dp.auc([0.5, 0.5, 0.5, 0.5], [0, 1, 0, 1]), 0.5)

    def test_group_folds_keep_channels_together(self):
        groups = ["a", "a", "b", "b", "c", "c", "d", "d"]
        folds = dp.group_folds(groups, k=2)
        for fold in folds:
            channel_folds = {}
            for i in fold:
                channel_folds.setdefault(groups[i], set()).add(tuple(fold))
            self.assertEqual(len(channel_folds), len(set(groups[i] for i in fold)))

    def test_shipped_model_scores_both_layers(self):
        model = dp.load_model(dp.DEFAULT_MODEL)
        res = dp.score(model, title="Why your SIP loses to inflation", description="",
                       duration_sec=45)
        self.assertGreaterEqual(res["score"], 0)
        self.assertLessEqual(res["score"], 100)
        self.assertIn("metadata only", res["blend"])
        long_text = (
            "Why does a hundred dollars a month beat a lump sum? Here's the thing. "
            "Stay till the end, because the answer is not what you think. "
            "Comment below with your take. The answer is time in the market. "
        ) * 6
        res2 = dp.score(model, title="Why your SIP loses to inflation", description="",
                        duration_sec=45, transcript=long_text)
        self.assertIn("metadata + transcript", res2["blend"])
        self.assertTrue(res2["transcript_measures"])


if __name__ == "__main__":
    unittest.main()
