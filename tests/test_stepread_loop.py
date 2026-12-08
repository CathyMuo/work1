# -*- coding: utf-8 -*-
"""S4–S7 的整段解码：试写、择证、落笔、分支前缀同步、出处记录与终止条件（用按位置写好的假模型）。"""
import unittest

from fakes import EOS, TOK, FakeTok, ScriptLM, ids, prompts, seq_script
from steprag.config import ANSWER_MAX_TOKENS, FINAL_TOKENS, TRIAL_TOKENS
from steprag.lm import ReferenceSession
from steprag.stepread import generate_plain, generate_stepread, trim_at
from steprag.text import END_MARKER, END_NEWLINE, END_PERIOD

ANS = ids(" So", " the", " answer", " is")


def run(scripts, conf, n_rows, **kw):
    lm = ScriptLM(scripts, conf)
    sess = ReferenceSession(lm)
    out = generate_stepread(sess, FakeTok(), prompts(n_rows), record=True, **kw)
    return lm, sess, out


class TestFrozenConstants(unittest.TestCase):
    def test_values(self):
        self.assertEqual(TRIAL_TOKENS, 12)
        self.assertEqual(ANSWER_MAX_TOKENS, 192)
        self.assertEqual(FINAL_TOKENS, 20)


class TestSelectionInLoop(unittest.TestCase):
    def scripts_abc(self):
        tail_x = ids(" Xen", ".", " Quo")
        return {
            0: seq_script(ids(" Cat", " Cat", ".") + ANS + ids(" Yan", ".", " Quo")),
            1: seq_script(ids(" Ann", " Ann", ".") + ANS + tail_x),
            2: seq_script(ids(" Bob", " Bob", ".") + ANS + tail_x),
        }

    def test_strongest_support_writes_and_answer_line_stops(self):
        lm, sess, out = run(self.scripts_abc(), {0: 0.5, 1: 0.9, 2: 0.95}, 3)
        self.assertEqual([r.winner for r in out.rounds], [2, 2, 2])
        r0 = out.rounds[0]
        self.assertEqual(r0.tokens, ids(" Bob", " Bob", "."))
        self.assertEqual(r0.end, END_PERIOD)
        self.assertAlmostEqual(r0.supports[0], lm.expected_support(1, 0, ids(" Ann", " Ann", ".")), places=9)
        self.assertAlmostEqual(r0.supports[1], lm.expected_support(2, 0, ids(" Bob", " Bob", ".")), places=9)
        self.assertEqual(out.rounds[1].end, END_MARKER)
        self.assertEqual(out.stop_reason, "answer")
        self.assertFalse(out.finalized)
        self.assertEqual(out.prediction, "Bob Bob. So the answer is Xen.")
        self.assertTrue(out.sync_ok)
        self.assertEqual(sess.committed, out.answer_ids)            # 已落笔前缀即答案
        for p, n in zip(prompts(3), sess.committed_lengths()):      # 各分支看到同一个前缀
            self.assertEqual(n, len(p) + len(out.answer_ids))

    def test_tie_goes_to_earlier_rank(self):
        scripts = self.scripts_abc()
        scripts[2] = scripts[1]
        _, _, out = run(scripts, {0: 0.5, 1: 0.9, 2: 0.9}, 3)
        self.assertEqual(out.rounds[0].supports[0], out.rounds[0].supports[1])
        self.assertEqual(out.rounds[0].winner, 1)

    def test_all_nonpositive_closed_book_writes(self):
        s = seq_script(ids(" Ann", " Ann", ".") + ANS + ids(" Xen", ".", " Quo"))
        _, _, out = run({0: s, 1: s, 2: s}, {0: 0.8, 1: 0.6, 2: 0.7}, 3)
        self.assertTrue(all(r.winner == 0 for r in out.rounds))
        self.assertTrue(all(max(r.supports) < 0 for r in out.rounds))
        self.assertEqual(out.prediction, "Ann Ann. So the answer is Xen.")

    def test_zero_support_is_not_enough(self):
        s = seq_script(ids(" Ann", " Ann", ".") + ANS + ids(" Xen", ".", " Quo"))
        _, _, out = run({0: s, 1: s}, {0: 0.7, 1: 0.7}, 2)
        self.assertEqual(out.rounds[0].supports, [0.0])
        self.assertEqual(out.rounds[0].winner, 0)

    def test_provenance_recorded_per_sentence(self):
        _, _, out = run(self.scripts_abc(), {0: 0.5, 1: 0.9, 2: 0.95}, 3)
        self.assertEqual(len(out.rounds), 3)
        for r in out.rounds:
            self.assertIn(r.winner, (0, 1, 2))
            self.assertEqual(len(r.supports), 2)
            self.assertEqual(len(r.trials), 3)


class TestTrialAndCommit(unittest.TestCase):
    def test_trial_at_most_L_and_commit_continues_own_trial(self):
        long_a = ids(*([" Ann"] * 20 + ["."])) + ANS + ids(" Xen", ".", " Quo")
        long_c = ids(*([" Cat"] * 20 + ["."])) + ANS + ids(" Yan", ".", " Quo")
        _, _, out = run({0: seq_script(long_c), 1: seq_script(long_a)}, {0: 0.5, 1: 0.9}, 2)
        r0 = out.rounds[0]
        self.assertEqual(r0.winner, 1)
        self.assertEqual(max(len(t) for t in r0.trials), TRIAL_TOKENS)
        self.assertEqual(r0.trial_len, TRIAL_TOKENS)
        self.assertEqual(r0.tokens[:TRIAL_TOKENS], r0.trials[1])     # 落笔以自己的试写开头
        self.assertEqual(r0.tokens, long_a[:21])                       # 写到句号为止
        self.assertEqual(r0.end, END_PERIOD)

    def test_decimal_point_does_not_end_sentence(self):
        s = ids(" Ann", " 3", ".", "5", ".") + ANS + ids(" Xen", ".", " Quo")
        _, _, out = run({0: seq_script(s), 1: seq_script(s)}, {0: 0.5, 1: 0.9}, 2)
        self.assertEqual(out.rounds[0].tokens, ids(" Ann", " 3", ".", "5", "."))

    def test_newline_ends_sentence(self):
        s = ids(" Ann", "\n") + ids(" Bob", ".") + ANS + ids(" Xen", ".", " Quo")
        _, _, out = run({0: seq_script(s), 1: seq_script(s)}, {0: 0.5, 1: 0.9}, 2)
        self.assertEqual(out.rounds[0].tokens, ids(" Ann", "\n"))
        self.assertEqual(out.rounds[0].end, END_NEWLINE)


class TestTermination(unittest.TestCase):
    def test_budget_then_final_tail(self):
        tail = {192: TOK[" So"], 193: TOK[" the"], 194: TOK[" answer"], 195: TOK[" is"],
                196: TOK[" Xen"], 197: TOK["."], 198: TOK[" Quo"]}

        def script(pos, filler=" Ann"):
            return TOK[filler] if pos < 192 else tail.get(pos, EOS)

        _, sess, out = run({0: lambda p: script(p, " Cat"), 1: script}, {0: 0.5, 1: 0.9}, 2)
        body = [r for r in out.rounds if r.phase == "body"]
        self.assertEqual(sum(len(r.tokens) for r in body), ANSWER_MAX_TOKENS)
        self.assertEqual(body[-1].end, "budget")
        self.assertTrue(out.finalized)
        self.assertEqual(out.rounds[-1].phase, "final")
        self.assertEqual(len(out.answer_ids), ANSWER_MAX_TOKENS + 4 + 2)
        self.assertTrue(out.prediction.endswith("So the answer is Xen."))
        self.assertEqual(out.stop_reason, "max_tokens")

    def test_eos_stops_then_tail(self):
        s = seq_script(ids(" Ann", " Ann", "."), after=EOS)
        _, _, out = run({0: s, 1: s}, {0: 0.5, 1: 0.9}, 2)
        self.assertEqual(out.stop_reason, "eos")
        self.assertTrue(out.finalized)
        self.assertEqual(out.prediction, "Ann Ann. So the answer is")
        self.assertNotIn("<eos>", out.prediction)

    def test_stop_string_trims_and_finalizes(self):
        s = seq_script(ids(" Ann", ".", "\n", "Question:", " Bob", ".", " Xen", ".", " Quo"))
        _, sess, out = run({0: s, 1: s}, {0: 0.5, 1: 0.9}, 2)
        self.assertEqual(out.stop_reason, "stop_string")
        self.assertTrue(out.finalized)
        self.assertNotIn("Question:", out.prediction)
        self.assertEqual(out.prediction, "Ann. So the answer is Xen.")

    def test_trial_tokens_parameter_respected(self):
        long_a = ids(*([" Ann"] * 10 + ["."])) + ANS + ids(" Xen", ".", " Quo")
        _, _, out = run({0: seq_script(long_a), 1: seq_script(long_a)}, {0: 0.5, 1: 0.9}, 2, trial_tokens=4)
        self.assertEqual(out.rounds[0].trial_len, 4)
        self.assertEqual(out.rounds[0].tokens, long_a[:11])


class TestPlainGeneration(unittest.TestCase):
    def test_continues_after_answer_until_stop_string(self):
        s = seq_script(ids(" Ann", ".") + ANS + ids(" Xen", ".", "\n", "Question:", " Bob"))
        sess = ReferenceSession(ScriptLM({0: s}, {0: 0.9}))
        out = generate_plain(sess, FakeTok(), [1000])
        self.assertEqual(out.stop_reason, "stop_string")
        self.assertFalse(out.finalized)
        self.assertEqual(out.prediction, "Ann. So the answer is Xen.")

    def test_eos_without_marker_finalizes(self):
        lm = ScriptLM({0: lambda p: {0: TOK[" Ann"], 1: TOK["."], 6: TOK[" Xen"], 7: TOK["."], 8: TOK["\n"]}.get(p, EOS)},
                      {0: 0.9})
        out = generate_plain(ReferenceSession(lm), FakeTok(), [1000])
        self.assertEqual(out.stop_reason, "eos")
        self.assertTrue(out.finalized)
        self.assertEqual(out.prediction, "Ann. So the answer is Xen.")

    def test_trim_at(self):
        self.assertEqual(trim_at(FakeTok(), ids(" Ann", ".", "\n", "Question:"), "\nQuestion:"), ids(" Ann", "."))
        self.assertEqual(trim_at(FakeTok(), ids(" Ann", "."), "\nQuestion:"), ids(" Ann", "."))


if __name__ == "__main__":
    unittest.main()
