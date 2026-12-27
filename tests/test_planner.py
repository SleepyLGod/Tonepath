import unittest

from tonepath.evaluation import load_intent_cases
from tonepath.experience import plan_from_llm_payload
from tonepath.planner import parse_request, plan_session, request_constraints


class PlannerTest(unittest.TestCase):
    def test_chinese_focus_prompt(self) -> None:
        request = parse_request("我现在很烦，想半小时后进入写代码状态，不要人声")
        self.assertEqual(request.source_state, "irritated")
        self.assertEqual(request.target_state, "focus")
        self.assertEqual(request.duration_sec, 30 * 60)
        self.assertTrue(request.no_vocals)

    def test_plan_has_ordered_phases(self) -> None:
        plan = plan_session("从烦躁到专注，30分钟")
        self.assertGreaterEqual(len(plan.phases), 3)
        self.assertEqual(plan.phases[0].start_sec, 0)
        self.assertEqual(plan.phases[-1].end_sec, 30 * 60)

    def test_bilingual_intent_fixture_corpus(self) -> None:
        for case in load_intent_cases():
            with self.subTest(prompt=case["prompt"]):
                request = parse_request(str(case["prompt"]))
                self.assertEqual(request.source_state, case["source_state"])
                self.assertEqual(request.target_state, case["target_state"])
                self.assertEqual(request.duration_sec // 60, case["duration_min"])
                self.assertEqual(request.no_vocals, case["no_vocals"])
                self.assertEqual(request.quiet, case["quiet"])

    def test_intent_corpus_covers_both_languages_without_duplicate_prompts(self) -> None:
        cases = load_intent_cases()
        self.assertTrue({"zh", "en"} <= {case["lang"] for case in cases})
        self.assertEqual(len({case["prompt"] for case in cases}), len(cases))

    def test_request_constraints_include_low_stimulation(self) -> None:
        request = parse_request("我要写论文，四十五分钟，低刺激，最好不要人声")

        self.assertEqual(request_constraints(request), ["avoid_vocals", "low_stimulation"])

    def test_sad_to_gently_uplift_uses_hold_stabilize_lift(self) -> None:
        request = parse_request("我有点难过，想慢慢开心一点，但不要太吵")
        plan = plan_session(request.prompt)

        self.assertEqual(request.source_state, "low")
        self.assertEqual(request.target_state, "uplift")
        self.assertTrue(request.quiet)
        self.assertEqual(request_constraints(request), ["low_stimulation", "gentle_uplift"])
        self.assertEqual([phase.label for phase in plan.phases], ["hold", "stabilize", "lift"])
        self.assertLess(plan.phases[0].target_valence, plan.phases[-1].target_valence)
        self.assertLess(plan.phases[0].target_arousal, plan.phases[-1].target_arousal)

    def test_not_gloomy_is_modifier_when_calm_target_is_explicit(self) -> None:
        request = parse_request("我很焦虑，想二十分钟后平静下来，不要压抑")

        self.assertEqual(request.target_state, "calm")
        self.assertEqual(request_constraints(request), ["avoid_gloom"])

    def test_avoid_gloom_is_not_a_destination(self) -> None:
        for phrase in ("不要压抑", "不压抑", "别太压抑", "not gloomy", "avoid gloomy music",
                       "nothing too gloomy", "without making it gloomy"):
            with self.subTest(phrase=phrase):
                request = parse_request(phrase)
                self.assertEqual(request.target_state, "steady")
                self.assertEqual(request_constraints(request), ["avoid_gloom"])
                self.assertEqual(plan_session(f"focus, {phrase}").phases, plan_session("focus").phases)
        for prompt in ("I want gloomy music", "I feel gloomy", "想听压抑的音乐", "我很压抑", "最近心情特别压抑"):
            with self.subTest(prompt=prompt):
                request = parse_request(prompt)
                self.assertNotEqual(request.target_state, "uplift")
                self.assertEqual(request_constraints(request), [])

    def test_smart_parser_does_not_erase_explicit_constraints(self) -> None:
        prompt = "我想专注写代码，不要人声，不要太吵，不要压抑"
        plan = plan_from_llm_payload(prompt, {"target_state": "focus", "constraints": []})
        self.assertEqual(plan, plan_session(prompt))
        extra = plan_from_llm_payload("focus, 不要压抑", {"constraints": ["avoid_vocals"]})
        self.assertEqual(request_constraints(extra.request), ["avoid_vocals", "avoid_gloom"])
        inferred = plan_from_llm_payload("keep it light", {"constraints": ["avoid_gloom"]})
        self.assertTrue(inferred.request.avoid_gloom)

    def test_quiet_focus_keeps_phase_labels_but_lowers_targets(self) -> None:
        normal = plan_session("我要写论文，四十五分钟").phases
        quiet = plan_session("我要写论文，四十五分钟，低刺激").phases

        self.assertEqual([phase.label for phase in quiet], ["decompress", "stabilize", "focus"])
        self.assertLess(quiet[-1].target_energy, normal[-1].target_energy)
        self.assertLess(quiet[-1].target_arousal, normal[-1].target_arousal)

    def test_quiet_calm_keeps_phase_labels_but_lowers_targets(self) -> None:
        normal = plan_session("晚上准备睡觉，二十分钟").phases
        quiet = plan_session("晚上准备睡觉，二十分钟，很安静").phases

        self.assertEqual([phase.label for phase in quiet], ["soften", "settle", "calm"])
        self.assertLess(quiet[-1].target_energy, normal[-1].target_energy)
        self.assertLess(quiet[-1].target_arousal, normal[-1].target_arousal)


if __name__ == "__main__":
    unittest.main()
