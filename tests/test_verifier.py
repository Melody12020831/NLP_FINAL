from __future__ import annotations

import json
import unittest
from pathlib import Path

from src.grpo.reward_funcs import answer_reward_func, shaped_reward_func
from src.verifier.check_24 import check_24_solution, extract_integer_tokens, has_correct_number_usage
from src.verifier.parser import extract_answer, extract_answer_blocks, has_r1_format, tag_count_score
from src.verifier.reward import compute_reward, score_completion, verify_24game_output


def completion(answer: str, think: str = "brief reasoning") -> str:
    return f"<think>{think}</think><answer>{answer}</answer>"


class ParserTests(unittest.TestCase):
    def test_extract_answer_requires_answer_tag(self) -> None:
        self.assertEqual(extract_answer("6 / (1 - 3 / 4)"), "")
        self.assertEqual(extract_answer(completion("6 / (1 - 3 / 4)")), "6 / (1 - 3 / 4)")

    def test_multiple_answer_blocks_are_visible(self) -> None:
        text = completion("1 + 2 + 3 + 4") + "<answer>6 / (1 - 3 / 4)</answer>"
        self.assertEqual(extract_answer_blocks(text), ["1 + 2 + 3 + 4", "6 / (1 - 3 / 4)"])
        self.assertFalse(has_r1_format(text))

    def test_tag_count_is_case_insensitive(self) -> None:
        text = "<THINK>x</THINK><ANSWER>1+2+3+4</ANSWER>"
        self.assertEqual(tag_count_score(text), 1.0)


class ExpressionTests(unittest.TestCase):
    def test_check_24_solution_accepts_correct_fraction_expression(self) -> None:
        self.assertTrue(check_24_solution("6 / (1 - 3 / 4)", [1, 3, 4, 6]))

    def test_check_24_solution_rejects_bare_24_reward_hack(self) -> None:
        self.assertFalse(check_24_solution("24", [1, 2, 3, 4]))

    def test_extract_integer_tokens_keeps_two_digit_numbers(self) -> None:
        self.assertEqual(extract_integer_tokens("(12 + 10) - 2"), [12, 10, 2])

    def test_number_usage_uses_counter_for_duplicate_numbers(self) -> None:
        self.assertTrue(has_correct_number_usage("12 * (2 + 1 - 1)", [1, 1, 2, 12]))
        self.assertFalse(has_correct_number_usage("12 * (2 + 1 - 2)", [1, 1, 2, 12]))


class VerifierTests(unittest.TestCase):
    def assert_verification(
        self,
        numbers: list[int],
        output: str,
        *,
        is_correct: bool,
        error_type: str | None,
    ) -> dict:
        verification = verify_24game_output(numbers, output)
        self.assertEqual(verification["is_correct"], is_correct)
        self.assertEqual(verification["error_type"], error_type)
        return verification

    def test_json_case_file(self) -> None:
        cases = json.loads((Path(__file__).parent / "test_reward_cases.json").read_text(encoding="utf-8"))
        for case in cases:
            with self.subTest(case=case["name"]):
                self.assert_verification(
                    case["numbers"],
                    case["output"],
                    is_correct=case["is_correct"],
                    error_type=case["error_type"],
                )

    def test_correct_expression_full_fields(self) -> None:
        verification = self.assert_verification(
            [1, 3, 4, 6],
            completion("6 / (1 - 3 / 4)"),
            is_correct=True,
            error_type=None,
        )
        self.assertTrue(verification["has_format"])
        self.assertTrue(verification["legal_chars"])
        self.assertTrue(verification["correct_number_usage"])
        self.assertTrue(verification["executable"])
        self.assertAlmostEqual(verification["value"], 24.0)

    def test_missing_answer_tag(self) -> None:
        verification = self.assert_verification(
            [1, 3, 4, 6],
            "6 / (1 - 3 / 4)",
            is_correct=False,
            error_type="missing_answer",
        )
        self.assertIsNone(verification["answer"])

    def test_duplicate_number_usage(self) -> None:
        self.assert_verification(
            [1, 2, 3, 4],
            completion("1 + 1 + 3 + 4"),
            is_correct=False,
            error_type="number_mismatch",
        )

    def test_missing_number_usage(self) -> None:
        self.assert_verification(
            [1, 2, 3, 4],
            completion("1 + 2 + 3"),
            is_correct=False,
            error_type="number_mismatch",
        )

    def test_extra_number_usage(self) -> None:
        self.assert_verification(
            [1, 2, 3, 4],
            completion("1 + 2 + 3 + 4 + 5"),
            is_correct=False,
            error_type="number_mismatch",
        )

    def test_duplicate_number_boundary_can_be_correct(self) -> None:
        self.assert_verification(
            [1, 1, 2, 12],
            completion("12 * (2 + 1 - 1)"),
            is_correct=True,
            error_type=None,
        )

    def test_two_digit_numbers_can_be_correct(self) -> None:
        self.assert_verification(
            [10, 10, 2, 2],
            completion("(10 + 10) + 2 + 2"),
            is_correct=True,
            error_type=None,
        )

    def test_division_by_zero(self) -> None:
        self.assert_verification(
            [1, 2, 2, 4],
            completion("1 + 4 / (2 - 2)"),
            is_correct=False,
            error_type="division_by_zero",
        )

    def test_illegal_characters(self) -> None:
        self.assert_verification(
            [1, 2, 3, 4],
            completion("sqrt(16) + 1 + 2 + 3"),
            is_correct=False,
            error_type="illegal_chars",
        )
        self.assert_verification(
            [1, 2, 3, 4],
            completion("1 + 2 + 3 + 4 = 10"),
            is_correct=False,
            error_type="illegal_chars",
        )

    def test_disallowed_power_operator(self) -> None:
        self.assert_verification(
            [1, 2, 3, 4],
            completion("2 ** 3 + 4 + 1"),
            is_correct=False,
            error_type="illegal_chars",
        )

    def test_legal_expression_that_is_not_24(self) -> None:
        verification = self.assert_verification(
            [1, 2, 3, 4],
            completion("1 + 2 + 3 + 4"),
            is_correct=False,
            error_type="arithmetic_error",
        )
        self.assertTrue(verification["valid_expr"] if "valid_expr" in verification else verification["executable"])

    def test_multiple_answers_are_rejected(self) -> None:
        output = completion("1 + 2 + 3 + 4") + "<answer>6 / (1 - 3 / 4)</answer>"
        self.assert_verification(
            [1, 3, 4, 6],
            output,
            is_correct=False,
            error_type="multiple_answers",
        )


class RewardTests(unittest.TestCase):
    def test_compute_reward_correct_expression_total(self) -> None:
        reward = compute_reward([1, 3, 4, 6], completion("6 / (1 - 3 / 4)"))
        self.assertAlmostEqual(reward["total_reward"], 1.6)
        self.assertEqual(reward["exact_24_reward"], 1.0)
        self.assertEqual(reward["length_penalty"], 0.0)

    def test_exact_reward_depends_on_number_usage(self) -> None:
        reward = compute_reward([1, 2, 3, 4], completion("24"))
        self.assertEqual(reward["exact_24_reward"], 0.0)
        self.assertEqual(reward["number_usage_reward"], 0.0)

    def test_missing_answer_gets_no_extraction_or_exact_reward(self) -> None:
        reward = compute_reward([1, 3, 4, 6], "6 / (1 - 3 / 4)")
        self.assertEqual(reward["extract_reward"], 0.0)
        self.assertEqual(reward["exact_24_reward"], 0.0)

    def test_score_completion_keeps_legacy_fields(self) -> None:
        scored = score_completion(completion("6 / (1 - 3 / 4)"), [1, 3, 4, 6])
        self.assertTrue(scored["success"])
        self.assertTrue(scored["is_correct"])
        self.assertTrue(scored["valid_expr"])
        self.assertEqual(scored["answer_reward"], 1.0)
        self.assertEqual(scored["format_reward"], 1.0)
        self.assertEqual(scored["error_type"], None)

    def test_grpo_reward_functions(self) -> None:
        completions = [completion("6 / (1 - 3 / 4)"), completion("24")]
        numbers = [[1, 3, 4, 6], [1, 2, 3, 4]]
        self.assertEqual(answer_reward_func(completions, numbers=numbers), [1.0, 0.0])
        shaped = shaped_reward_func(completions, numbers=numbers)
        self.assertAlmostEqual(shaped[0], 1.6)
        self.assertLess(shaped[1], shaped[0])


if __name__ == "__main__":
    unittest.main()