import unittest

from strip_silence.retakes import (
    AIRetakeError,
    RetakeCandidate,
    build_retake_candidates,
    build_script_lines,
    find_obvious_retake_ranges,
    find_timing_boundary_prefix_ranges,
    find_truncated_ranges,
    parse_ai_candidate_ids,
    parse_ai_word_ranges,
    validate_ai_candidates,
    validate_ai_word_ranges,
)
from strip_silence.repeats import (
    WordIndexRange,
    filter_words_by_ranges,
    merge_word_ranges,
)
from strip_silence.transcribe import WordTiming


class AIRetakeRangeTests(unittest.TestCase):
    def test_ai_can_remove_short_retake_prefix(self) -> None:
        words = [
            WordTiming("Well", 0.0, 0.1),
            WordTiming("actually", 0.2, 0.3),
            WordTiming("the", 0.4, 0.5),
            WordTiming("answer.", 0.6, 0.7),
        ]

        lines = build_script_lines(words)
        ranges = parse_ai_word_ranges(
            {
                "remove_word_ranges": [
                    {"start_word_index": 0, "end_word_index": 1}
                ]
            },
            word_count=sum(
                line.end_word_index - line.start_word_index + 1
                for line in lines
            ),
        )

        self.assertEqual(
            [WordIndexRange(0, 1)],
            validate_ai_word_ranges(
                ranges,
                lines,
                word_count=4,
                max_removal_ratio=1.0,
            ),
        )

    def test_ai_cannot_remove_middle_words(self) -> None:
        words = [
            WordTiming("Keep", 0.0, 0.1),
            WordTiming("this", 0.2, 0.3),
            WordTiming("sentence.", 0.4, 0.5),
        ]
        lines = build_script_lines(words)

        with self.assertRaises(AIRetakeError):
            validate_ai_word_ranges(
                [WordIndexRange(1, 1)],
                lines,
                word_count=3,
            )

    def test_ai_cannot_remove_most_of_the_script(self) -> None:
        words = [
            WordTiming("First.", 0.0, 0.1),
            WordTiming("Second.", 0.2, 0.3),
            WordTiming("Third.", 0.4, 0.5),
        ]
        lines = build_script_lines(words)

        with self.assertRaises(AIRetakeError):
            validate_ai_word_ranges(
                [
                    WordIndexRange(0, 0),
                    WordIndexRange(1, 1),
                ],
                lines,
                word_count=3,
                max_removal_ratio=0.5,
            )

    def test_out_of_bounds_word_is_rejected(self) -> None:
        with self.assertRaises(AIRetakeError):
            parse_ai_word_ranges(
                {
                    "remove_word_ranges": [
                        {"start_word_index": 4, "end_word_index": 4}
                    ]
                },
                word_count=2,
            )

    def test_empty_range_selection_keeps_everything(self) -> None:
        self.assertEqual(
            [],
            parse_ai_word_ranges({"remove_word_ranges": []}, word_count=4),
        )

    def test_ellipsis_line_is_removed_deterministically(self) -> None:
        words = [
            WordTiming("Every", 0.0, 0.1),
            WordTiming("time", 0.2, 0.3),
            WordTiming("I", 0.4, 0.5),
            WordTiming("start...", 0.6, 0.7),
            WordTiming("Every", 0.9, 1.0),
            WordTiming("time", 1.1, 1.2),
            WordTiming("I", 1.3, 1.4),
            WordTiming("start", 1.5, 1.6),
            WordTiming("again.", 1.7, 1.8),
        ]

        self.assertEqual(
            [WordIndexRange(0, 3)],
            find_truncated_ranges(words),
        )

    def test_dash_cutoff_and_duplicate_line_are_removed(self) -> None:
        words = [
            WordTiming("Now", 0.0, 0.1),
            WordTiming("it's", 0.2, 0.3),
            WordTiming("this--", 0.4, 0.5),
            WordTiming("Now", 0.7, 0.8),
            WordTiming("it's", 0.9, 1.0),
            WordTiming("time", 1.1, 1.2),
            WordTiming("to", 1.3, 1.4),
            WordTiming("act.", 1.5, 1.6),
            WordTiming("But", 1.8, 1.9),
            WordTiming("for", 2.0, 2.1),
            WordTiming("only", 2.2, 2.3),
            WordTiming("$27.", 2.4, 2.5),
            WordTiming("But", 2.7, 2.8),
            WordTiming("for", 2.9, 3.0),
            WordTiming("only", 3.1, 3.2),
            WordTiming("$27.", 3.3, 3.4),
        ]

        self.assertEqual(
            [
                WordIndexRange(0, 2),
                WordIndexRange(12, 15),
            ],
            find_obvious_retake_ranges(words),
        )

    def test_repeated_offer_suffix_is_removed(self) -> None:
        words = [
            WordTiming("Normally", 0.0, 0.1),
            WordTiming("this", 0.2, 0.3),
            WordTiming("costs", 0.4, 0.5),
            WordTiming("60", 0.6, 0.7),
            WordTiming("bucks,", 0.8, 0.9),
            WordTiming("but", 1.0, 1.1),
            WordTiming("for", 1.2, 1.3),
            WordTiming("a", 1.4, 1.5),
            WordTiming("limited", 1.6, 1.7),
            WordTiming("time,", 1.8, 1.9),
            WordTiming("I'm", 2.0, 2.1),
            WordTiming("offering", 2.2, 2.3),
            WordTiming("access", 2.4, 2.5),
            WordTiming("for", 2.6, 2.7),
            WordTiming("only", 2.8, 2.9),
            WordTiming("$27.", 3.0, 3.1),
            WordTiming("But", 3.3, 3.4),
            WordTiming("for", 3.5, 3.6),
            WordTiming("a", 3.7, 3.8),
            WordTiming("limited", 3.9, 4.0),
            WordTiming("time,", 4.1, 4.2),
            WordTiming("I'm", 4.3, 4.4),
            WordTiming("offering", 4.5, 4.6),
            WordTiming("access", 4.7, 4.8),
            WordTiming("for", 4.9, 5.0),
            WordTiming("only", 5.1, 5.2),
            WordTiming("$27.", 5.3, 5.4),
        ]

        self.assertEqual(
            [WordIndexRange(16, 26)],
            find_obvious_retake_ranges(words),
        )

    def test_inline_repeat_is_a_bounded_candidate(self) -> None:
        words = [
            WordTiming("You", 0.0, 0.1),
            WordTiming("also", 0.2, 0.3),
            WordTiming("set", 0.4, 0.5),
            WordTiming("up", 0.6, 0.7),
            WordTiming("You", 0.8, 0.9),
            WordTiming("also", 1.0, 1.1),
            WordTiming("set", 1.2, 1.3),
            WordTiming("up", 1.4, 1.5),
            WordTiming("automated", 1.6, 1.7),
            WordTiming("emails.", 1.8, 1.9),
        ]

        candidates = build_retake_candidates(words)
        inline = [candidate for candidate in candidates if candidate.kind == "inline_prefix"]

        self.assertEqual(1, len(inline))
        self.assertEqual(WordIndexRange(0, 3), inline[0].word_range)
        self.assertTrue(inline[0].auto_apply)

    def test_inline_prefixes_are_filtered_and_later_content_survives(self) -> None:
        words = [
            WordTiming("Every", 0.0, 0.1),
            WordTiming("time", 0.2, 0.3),
            WordTiming("I", 0.4, 0.5),
            WordTiming("start", 0.6, 0.7),
            WordTiming("again", 0.8, 0.9),
            WordTiming("Every", 1.0, 1.1),
            WordTiming("time", 1.2, 1.3),
            WordTiming("I", 1.4, 1.5),
            WordTiming("start", 1.6, 1.7),
            WordTiming("again,", 1.8, 1.9),
            WordTiming("I", 2.0, 2.1),
            WordTiming("follow", 2.2, 2.3),
            WordTiming("the", 2.4, 2.5),
            WordTiming("process.", 2.6, 2.7),
            WordTiming("You", 2.9, 3.0),
            WordTiming("also", 3.1, 3.2),
            WordTiming("set", 3.3, 3.4),
            WordTiming("up", 3.5, 3.6),
            WordTiming("You", 3.7, 3.8),
            WordTiming("also", 3.9, 4.0),
            WordTiming("set", 4.1, 4.2),
            WordTiming("up", 4.3, 4.4),
            WordTiming("automated", 4.5, 4.6),
            WordTiming("emails", 4.7, 4.8),
            WordTiming("for", 4.9, 5.0),
            WordTiming("$27.", 5.1, 5.2),
        ]

        kept = filter_words_by_ranges(
            words,
            find_obvious_retake_ranges(words),
        )
        kept_text = [word.text for word in kept]

        self.assertEqual(
            [
                "Every",
                "time",
                "I",
                "start",
                "again,",
                "I",
                "follow",
                "the",
                "process.",
                "You",
                "also",
                "set",
                "up",
                "automated",
                "emails",
                "for",
                "$27.",
            ],
            kept_text,
        )

    def test_ai_selects_candidate_ids_only(self) -> None:
        words = [
            WordTiming("You", 0.0, 0.1),
            WordTiming("also", 0.2, 0.3),
            WordTiming("set", 0.4, 0.5),
            WordTiming("up", 0.6, 0.7),
            WordTiming("You", 0.8, 0.9),
            WordTiming("also", 1.0, 1.1),
            WordTiming("set", 1.2, 1.3),
            WordTiming("up", 1.4, 1.5),
            WordTiming("automated", 1.6, 1.7),
            WordTiming("emails.", 1.8, 1.9),
        ]
        candidates = build_retake_candidates(words)
        inline = next(candidate for candidate in candidates if candidate.kind == "inline_prefix")

        selected = parse_ai_candidate_ids(
            {"remove_candidate_ids": [inline.candidate_id]},
            candidates,
        )

        self.assertEqual(
            [inline.word_range],
            validate_ai_candidates(selected, words, max_removal_ratio=1.0),
        )

    def test_repeated_short_line_keeps_longer_continuation(self) -> None:
        words = [
            WordTiming("This", 0.0, 0.1),
            WordTiming("is", 0.2, 0.3),
            WordTiming("the", 0.4, 0.5),
            WordTiming("foundation.", 0.6, 0.7),
            WordTiming("This", 0.9, 1.0),
            WordTiming("is", 1.1, 1.2),
            WordTiming("the", 1.3, 1.4),
            WordTiming("foundation", 1.5, 1.6),
            WordTiming("of", 1.7, 1.8),
            WordTiming("your", 1.9, 2.0),
            WordTiming("brand.", 2.1, 2.2),
        ]

        candidates = build_retake_candidates(words)
        repeated = next(
            candidate
            for candidate in candidates
            if candidate.kind == "repeated_suffix"
        )

        self.assertEqual(WordIndexRange(0, 3), repeated.word_range)
        self.assertFalse(repeated.auto_apply)

    def test_timing_boundary_repeat_handles_unsorted_words(self) -> None:
        words = [
            WordTiming("This", 1.0, 1.1),
            WordTiming("is", 1.2, 1.3),
            WordTiming("the", 1.4, 1.5),
            WordTiming("foundation", 1.6, 1.7),
            WordTiming("of", 1.8, 1.9),
            WordTiming("your", 2.0, 2.1),
            WordTiming("brand.", 2.2, 2.3),
            WordTiming("This", 0.0, 0.1),
            WordTiming("is", 0.2, 0.3),
            WordTiming("the", 0.4, 0.5),
            WordTiming("foundation.", 0.6, 0.7),
            WordTiming("The", 2.5, 2.6),
            WordTiming("price", 2.7, 2.8),
            WordTiming("is", 2.9, 3.0),
            WordTiming("$27.", 3.1, 3.2),
        ]

        ordered = sorted(words, key=lambda word: (word.start, word.end))
        ranges = find_timing_boundary_prefix_ranges(words)
        kept = filter_words_by_ranges(ordered, ranges)

        self.assertEqual([WordIndexRange(0, 3)], ranges)
        self.assertEqual(
            [
                "This",
                "is",
                "the",
                "foundation",
                "of",
                "your",
                "brand.",
                "The",
                "price",
                "is",
                "$27.",
            ],
            [word.text for word in kept],
        )

    def test_supplied_split_boundary_patterns_keep_later_continuations(self) -> None:
        phrases = [
            (
                "Every time I start a new business using this model,".split(),
                "Every time I start a new business using this model, I follow the same five-step process.".split(),
            ),
            (
                "You also set up".split(),
                "You also set up automated emails to follow up with your audience.".split(),
            ),
        ]
        words: list[WordTiming] = []
        cursor = 0.0
        for earlier, later in phrases:
            for text in earlier:
                words.append(WordTiming(text, cursor, cursor + 0.1))
                cursor += 0.2
            cursor += 0.8
            for text in later:
                words.append(WordTiming(text, cursor, cursor + 0.1))
                cursor += 0.2
            cursor += 0.8
        words.extend(
            [
                WordTiming("The", cursor, cursor + 0.1),
                WordTiming("offer", cursor + 0.2, cursor + 0.3),
                WordTiming("is", cursor + 0.4, cursor + 0.5),
                WordTiming("$27.", cursor + 0.6, cursor + 0.7),
            ]
        )

        ranges = find_obvious_retake_ranges(words)
        kept_text = [
            word.text for word in filter_words_by_ranges(words, ranges)
        ]

        self.assertEqual(
            [
                WordIndexRange(0, 9),
                WordIndexRange(26, 29),
            ],
            ranges,
        )
        self.assertIn("I", kept_text)
        self.assertIn("automated", kept_text)
        self.assertIn("$27.", kept_text)
        self.assertEqual(1, kept_text.count("Every"))
        self.assertEqual(1, kept_text.count("You"))

    def test_prefixes_survive_only_as_cutoff_line_boundaries(self) -> None:
        segments = [
            "Every time I start a new business using this model,".split(),
            "I follow the...".split(),
            "Every time I start a new business using this model, I follow the same five-step process.".split(),
            "You also set up".split(),
            "awesome...".split(),
            "You also set up automated emails to follow up on...".split(),
            "You also set up automated emails to follow up with your audience.".split(),
            "The offer is $27.".split(),
        ]
        words: list[WordTiming] = []
        cursor = 0.0
        for segment in segments:
            cursor += 0.6
            for text in segment:
                words.append(WordTiming(text, cursor, cursor + 0.1))
                cursor += 0.2

        kept_text = [
            word.text
            for word in filter_words_by_ranges(
                words,
                find_obvious_retake_ranges(words),
            )
        ]

        self.assertEqual("Every", kept_text[0])
        self.assertEqual(1, kept_text.count("Every"))
        self.assertEqual(1, kept_text.count("You"))
        self.assertIn("process.", kept_text)
        self.assertIn("audience.", kept_text)
        self.assertIn("$27.", kept_text)

    def test_workshop_cutoffs_leave_no_dangling_fragments(self) -> None:
        text = (
            "Welcome to the Jungle AI Accelerator Workshop. "
            "I've broken this workshop down into inven-- I've broken this "
            "workshop down into individual modules, allowing you to learn "
            "at your own pace. Whether you have thirty minutes a day or "
            "several hours, work through each lesson whether... Work through "
            "each lesson whenever your schedule allows. Next, we'll establish "
            "your brand by choosing a business name and... Next, we'll "
            "establish your brand by choosing a business name and creating "
            "digital assets you'll need. From there, we'll create your sales "
            "funnel, connect your sy-- From there, we'll create your sales "
            "funnel, connect your systems, and automate your email workflow. "
            "I encourage you to follow along, complete each step before... "
            "I encourage you to follow along and complete each step before "
            "moving on to the next module."
        )
        words = [
            WordTiming(word, index * 0.2, index * 0.2 + 0.1)
            for index, word in enumerate(text.split())
        ]

        kept_text = [
            word.text
            for word in filter_words_by_ranges(
                words,
                find_obvious_retake_ranges(words),
            )
        ]
        cleaned = " ".join(kept_text)

        self.assertEqual("Welcome", kept_text[0])
        self.assertNotIn("inven--", cleaned)
        self.assertNotIn("whether...", cleaned)
        self.assertNotIn("name and...", cleaned)
        self.assertNotIn("sy--", cleaned)
        self.assertNotIn("before...", cleaned)
        self.assertEqual(1, cleaned.count("whenever"))
        self.assertEqual(1, cleaned.count("creating"))

    def test_workshop_alternate_take_is_bounded_for_ai(self) -> None:
        words = [
            WordTiming(word, index * 0.2, index * 0.2 + 0.1)
            for index, word in enumerate(
                (
                    "From there, we'll create your sales funnel, connect your "
                    "systems, and automate your email workflow. From there, "
                    "we'll create your sales funnel, create your systems, and "
                    "automate your email follow-ups."
                ).split()
            )
        ]

        candidate = next(
            candidate
            for candidate in build_retake_candidates(words)
            if candidate.kind == "alternate_take"
        )

        self.assertFalse(candidate.auto_apply)
        selected_range = validate_ai_candidates(
            [candidate],
            words,
            max_removal_ratio=1.0,
        )
        kept = " ".join(
            word.text
            for word in filter_words_by_ranges(words, selected_range)
        )
        self.assertNotIn("connect your systems", kept)
        self.assertIn("create your systems", kept)

    def test_personal_intro_alternate_and_inline_restarts(self) -> None:
        segments = [
            "I have a background in computer science and over a decade of experience working at TechNet.".split(),
            "I have a background in computer science and over a decade of experience working in technology, software development, data analytics, and automation.".split(),
            "Over the years, I've developed a passion for building online businesses, exploring new technologies,".split(),
            "and finding ways to simplify,".split(),
            "and finding ways to simplify complicated processes through AI and automation.".split(),
            "I'm here to help you learn.".split(),
            "I'm here to help you learn, build, and grow.".split(),
        ]
        words: list[WordTiming] = []
        cursor = 0.0
        for segment in segments:
            cursor += 0.8
            for word in segment:
                words.append(WordTiming(word, cursor, cursor + 0.1))
                cursor += 0.2
        candidates = build_retake_candidates(words)
        alternate = next(
            candidate
            for candidate in candidates
            if candidate.kind == "alternate_take"
        )
        ranges = merge_word_ranges(
            find_obvious_retake_ranges(words)
            + validate_ai_candidates(
                [alternate],
                words,
                max_removal_ratio=1.0,
            )
        )
        cleaned = " ".join(
            word.text for word in filter_words_by_ranges(words, ranges)
        )

        self.assertIn("working in technology", cleaned)
        self.assertNotIn("working at TechNet", cleaned)
        self.assertEqual(1, cleaned.count("finding ways to simplify"))
        self.assertEqual(1, cleaned.count("I'm here to help you learn"))
        self.assertIn("learn, build, and grow.", cleaned)

    def test_intentional_repetition_without_continuation_is_preserved(self) -> None:
        words = [
            WordTiming("I", 0.0, 0.1),
            WordTiming("really", 0.2, 0.3),
            WordTiming("mean", 0.4, 0.5),
            WordTiming("it.", 0.6, 0.7),
            WordTiming("I", 0.9, 1.0),
            WordTiming("definitely", 1.1, 1.2),
            WordTiming("mean", 1.3, 1.4),
            WordTiming("it.", 1.5, 1.6),
        ]

        self.assertEqual([], find_obvious_retake_ranges(words))

    def test_ai_cannot_select_unknown_candidate(self) -> None:
        with self.assertRaises(AIRetakeError):
            parse_ai_candidate_ids(
                {"remove_candidate_ids": ["invented_candidate"]},
                [],
            )

    def test_unique_offer_fact_is_protected(self) -> None:
        words = [WordTiming("The", 0.0, 0.1), WordTiming("$27.", 0.2, 0.3)]
        candidate = RetakeCandidate(
            candidate_id="offer",
            word_range=WordIndexRange(0, 1),
            kind="line",
            text="The $27.",
        )

        with self.assertRaises(AIRetakeError):
            validate_ai_candidates([candidate], words, max_removal_ratio=1.0)


if __name__ == "__main__":
    unittest.main()
