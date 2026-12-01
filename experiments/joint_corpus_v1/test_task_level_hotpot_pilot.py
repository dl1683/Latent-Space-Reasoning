"""Fast regression checks for the exploratory HotpotQA task-level pilot."""
from __future__ import annotations

import unittest

from experiments.joint_corpus_v1.task_level_hotpot_pilot import (
    _build_orientation_context,
    _extract_final_answer,
    _format_messages,
    _map_context_visible,
    _normalized_manifest_file_names,
    _render_answer_prompt,
    _source_normalize,
    fallback_queries,
    normalize_hotpot_answer,
    parse_query_plan,
    score_answer,
)


class _PlainTemplateTokenizer:
    def apply_chat_template(self, messages, *, tokenize, add_generation_prompt, enable_thinking):
        assert tokenize is False
        return "\n".join(f"<{item['role']}>\n{item['content']}" for item in messages)


class HotpotPilotHelpersTest(unittest.TestCase):
    def test_hotpot_normalization_removes_articles_and_punctuation(self):
        self.assertEqual(normalize_hotpot_answer("The U.S. (capital!)"), "us capital")

    def test_exact_match_and_multiset_f1(self):
        self.assertEqual(score_answer("the red red fox", "red fox"), {
            "exact_match": 0,
            "token_f1": 0.8,
        })
        self.assertEqual(score_answer("New York", "new york"), {
            "exact_match": 1,
            "token_f1": 1.0,
        })

    def test_empty_answer_pair_scores_exactly(self):
        self.assertEqual(score_answer("", ""), {"exact_match": 1, "token_f1": 1.0})

    def test_incomplete_thinking_is_not_scored_as_a_final_answer(self):
        self.assertEqual(_extract_final_answer("<think>unfinished private reasoning", thinking=True), ("", False))
        self.assertEqual(_extract_final_answer("<think>done</think> final answer", thinking=True), ("final answer", True))
        self.assertEqual(_extract_final_answer("  plain output  ", thinking=False), ("plain output", True))

    def test_query_plan_requires_three_distinct_bounded_strings(self):
        queries, valid = parse_query_plan(
            '{"queries":["first evidence","second evidence","third evidence"]}',
            "Who wrote the book?",
        )
        self.assertTrue(valid)
        self.assertEqual(queries, ["first evidence", "second evidence", "third evidence"])

    def test_malformed_query_plan_uses_deterministic_fallback(self):
        question = "Who wrote the book?"
        first = parse_query_plan('{"queries":["same","same","third"]}', question)
        second = parse_query_plan("not json", question)
        self.assertFalse(first[1])
        self.assertFalse(second[1])
        self.assertEqual(first[0], fallback_queries(question))
        self.assertEqual(first, second)
        self.assertEqual(len(set(item.casefold() for item in first[0])), 3)
        self.assertTrue(all(0 < len(item) <= 240 for item in first[0]))

    def test_source_paragraph_normalization_ignores_punctuation(self):
        self.assertEqual(
            _source_normalize("Stra\u00dfe \u2014 caf\u00e9!"),
            _source_normalize("STRASSE caf\u00e9"),
        )

    def test_dataset_manifest_qrel_paths_normalize_windows_separators(self):
        self.assertEqual(
            _normalized_manifest_file_names({
                "qrels\\train.jsonl": "train-hash",
                "qrels/test.jsonl": "test-hash",
            }),
            {"qrels/train.jsonl", "qrels/test.jsonl"},
        )

    def test_exact_map_block_must_reach_serialized_writer_prompt(self):
        view = {
            "orientation": {
                "text": "ATLAS says region r3 often contains scientific abstracts.",
                "latent_areas": [{
                    "slot_id": "r3",
                    "collection_chunk_counts": {"scifact": 42},
                    "supporting_source_count": 42,
                }],
            },
        }
        map_reads = [{
            "collection": "scifact",
            "source_id": "doc-7",
            "text": "A distinctive exact map passage.",
        }]
        context = _build_orientation_context(view, map_reads)
        messages = _render_answer_prompt("What is asked?", context, map_reads)
        serialized = _format_messages(_PlainTemplateTokenizer(), messages, thinking=True)
        self.assertTrue(_map_context_visible(context, serialized))
        self.assertFalse(_map_context_visible(context, serialized.replace(context, "ATLAS only")))

    def test_empty_map_is_never_reported_as_visible(self):
        self.assertFalse(_map_context_visible("", "The answer mentions ATLAS."))


if __name__ == "__main__":
    unittest.main()
