import unittest

from nltk.tree import Tree

import parser


class TestParser(unittest.TestCase):
    def test_preprocess(self):
        self.assertEqual(parser.preprocess("Holmes sat."), ["holmes", "sat"])
        self.assertEqual(
            parser.preprocess("My Companion Smiled."),
            ["my", "companion", "smiled"]
        )
        self.assertEqual(
            parser.preprocess("It was 28 before Thursday."),
            ["it", "was", "before", "thursday"]
        )

    def test_np_chunk(self):
        tree = Tree.fromstring(
            "(S (NP (Det the) (N dog)) "
            "(VP (V sat) (PP (P in) (NP (Det the) (N park)))))"
        )
        chunks = [" ".join(c.flatten()) for c in parser.np_chunk(tree)]
        self.assertEqual(chunks, ["the dog", "the park"])

    def test_np_chunk_ignores_nested_np(self):
        tree = Tree.fromstring(
            "(S (NP (NP (Det the) (N dog)) "
            "(PP (P in) (NP (Det the) (N park)))) (VP (V sat)))"
        )
        chunks = [" ".join(c.flatten()) for c in parser.np_chunk(tree)]
        self.assertEqual(chunks, ["the dog", "the park"])

    def test_all_sentences_parse(self):
        for i in range(1, 11):
            with open(f"sentences/{i}.txt") as f:
                words = parser.preprocess(f.read())
            self.assertTrue(
                list(parser.parser.parse(words)),
                f"sentence {i} failed to parse"
            )

    def test_grammar_rejects_invalid(self):
        invalid = [
            "Holmes sat in the the armchair.",
            "Armchair on the sat Holmes."
        ]
        for sentence in invalid:
            words = parser.preprocess(sentence)
            self.assertFalse(list(parser.parser.parse(words)))

    def test_grammar_accepts_variations(self):
        valid = [
            "Holmes sat in the armchair.",
            "Holmes sat in the red armchair.",
            "Holmes sat in the little red armchair."
        ]
        for sentence in valid:
            words = parser.preprocess(sentence)
            self.assertTrue(list(parser.parser.parse(words)))


if __name__ == "__main__":
    unittest.main()