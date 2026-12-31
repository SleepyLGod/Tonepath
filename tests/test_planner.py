import unittest

from tonepath.evaluation import evaluate_intent_pairs, load_intent_cases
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

    def test_local_and_smart_intent_pairs(self) -> None:
        for pair in evaluate_intent_pairs()["pairs"]:
            for case in pair["cases"]:
                with self.subTest(pair=pair["id"], prompt=case["prompt"], reply=case.get("reply")):
                    self.assertEqual(case["actual"], case["expected"])

    def test_context_does_not_erase_activity_or_constraints(self) -> None:
        for prompt in (
            "我现在在写代码，想听点安静的歌",
            "我正在工作，希望不要太吵",
            "I'm studying and want quiet music",
        ):
            with self.subTest(prompt=prompt):
                request = parse_request(prompt)
                self.assertEqual(request.target_state, "focus")
                self.assertTrue(request.quiet)
        request = parse_request("不要人声，我现在很清醒，想半小时后入睡")
        self.assertEqual(request.target_state, "calm")
        self.assertEqual(request.time_mode, "arrival")
        self.assertTrue(request.no_vocals)

    def test_current_state_is_not_a_goal_or_a_negated_feeling(self) -> None:
        for prompt, source, target in (
            ("我现在很不平静，想专注", "unspecified", "focus"),
            ("我现在不想睡觉，想专注", "unspecified", "focus"),
            ("我现在不困，但是很烦，想专注", "irritated", "focus"),
            ("我很焦虑，想平静下来，别让我犯困", "irritated", "calm"),
            ("我想工作，不想犯困", "unspecified", "focus"),
            ("我想提神，别让我更累", "unspecified", "energized"),
            ("我想专注，但我现在很清醒", "energized", "focus"),
            ("I am tired and don't want to sleep, help me study", "tired", "focus"),
            ("我现在很清醒，半小时后进入睡眠", "energized", "calm"),
            ("我现在很清醒，想听点安静的歌", "energized", "steady"),
            ("我很清醒。", "energized", "steady"),
            ("I feel calm", "calm", "steady"),
            ("现在放松一下，20分钟", "unspecified", "calm"),
            ("我现在专注工作三十分钟，不要人声", "unspecified", "focus"),
            ("我想睡觉，现在还很清醒", "energized", "calm"),
            ("我很平静，打算学习", "calm", "focus"),
            ("我想从平静到专注", "calm", "focus"),
            ("我很平静，我要写代码", "calm", "focus"),
            ("I'm calm, focus for 30 minutes", "calm", "focus"),
            ("I feel calm and would like to study", "calm", "focus"),
            ("I want to sleep, I feel alert", "energized", "calm"),
            ("I am calm but I don't want to sleep, help me focus", "calm", "focus"),
            ("I'm not very tired, help me focus", "unspecified", "focus"),
            ("我不太累，但有点难过，想专注", "low", "focus"),
            ("我现在想平静下来", "unspecified", "calm"),
            ("I want to feel calm", "unspecified", "calm"),
        ):
            with self.subTest(prompt=prompt):
                request = parse_request(prompt)
                self.assertEqual((request.source_state, request.target_state), (source, target))

    def test_maintenance_uses_a_stated_goal_compatible_state(self) -> None:
        for prompt, state in (
            ("我现在很专注，保持当前状态", "focus"),
            ("我已经很放松了，想维持现状", "calm"),
            ("我很平静，保持半小时", "calm"),
            ("我现在很清醒，继续保持", "energized"),
            ("我很专注请保持这个状态", "focus"),
            ("我很专注，想继续保持一会儿", "focus"),
            ("我很平静，保持现在这样就好", "calm"),
            ("I feel relaxed and want to stay that way", "calm"),
            ("I'm calm, keep me that way", "calm"),
            ("I'm focused, keep me in this state", "focus"),
            ("I'm alert, maintain my current state", "energized"),
        ):
            with self.subTest(prompt=prompt):
                request = parse_request(prompt)
                self.assertEqual((request.source_state, request.target_state), (state, state))

        plan = plan_session("我现在很专注，继续保持四十五分钟，不要人声，别太吵，不要压抑")
        explicit = plan_session("我现在很专注，保持专注四十五分钟，不要人声，别太吵，不要压抑")
        self.assertEqual(plan.phases, explicit.phases)
        self.assertEqual((plan.request.time_mode, plan.request.duration_sec), ("duration", 2700))
        self.assertEqual(request_constraints(plan.request), ["avoid_vocals", "low_stimulation", "avoid_gloom"])

    def test_maintenance_is_not_implied_by_other_requests(self) -> None:
        for prompt in (
            "继续保持当前状态", "我很焦虑，继续保持", "我很累，保持当前状态",
            "我现在很专注，不想继续保持", "我很平静，别维持现状",
            "我现在专注，不想继续保持", "我现在很清醒，保持这样的音量",
            "我很专注，继续保持音量", "我很清醒，继续播放", "我很平静，保持节奏",
            "我很专注，想继续保持安静", "I'm calm, don't want to stay that way",
            "I'm focused, keep playing", "I'm not focused, keep me there",
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(parse_request(prompt).target_state, "steady")
        self.assertEqual(parse_request("我很平静，先放松再专注，然后继续保持").target_state, "focus")
        self.assertEqual(parse_request("I'm focused, keep me there, then relax").target_state, "calm")

    def test_sleep_context_is_not_a_destination(self) -> None:
        for prompt, target in (
            ("刚睡醒，想阅读", "focus"),
            ("刚睡醒，还想睡一会儿", "calm"),
            ("I'm sleepy, help me study", "focus"),
            ("I'm half asleep, help me focus", "focus"),
            ("I'm falling asleep, help me study", "focus"),
            ("I'm sleepy, help me fall asleep", "calm"),
            ("Quiet music for sleeping", "calm"),
            ("Some relaxing music", "calm"),
            ("Something calming", "calm"),
            ("Study quietly", "focus"),
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(parse_request(prompt).target_state, target)
        self.assertTrue(parse_request("Study quietly").quiet)

    def test_explicit_goal_after_contrast_takes_priority(self) -> None:
        for prompt, target in (
            ("我现在想睡觉但需要专注工作", "focus"),
            ("刚工作完，但是我想放松", "calm"),
            ("想睡觉，但不要提神", "calm"),
            ("准备睡觉，不过希望不要太吵", "calm"),
            ("I want to relax, but I need to study", "focus"),
            ("Help me relax, but not fall asleep", "calm"),
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(parse_request(prompt).target_state, target)

    def test_ordered_goals_keep_the_last_affirmative_destination(self) -> None:
        for prompt, target in (
            ("我很焦虑，想先平静下来，再专注工作三十分钟", "focus"),
            ("我很累，想先提神再专注工作三十分钟", "focus"),
            ("我很烦，先让我冷静下来，然后写代码三十分钟", "focus"),
            ("先提神，再放松，最后专注", "focus"),
            ("先提神再放松再专注", "focus"),
            ("先放松再专注，然后不要太吵", "focus"),
            ("先专注，别再提神", "focus"),
            ("先学习，不要让我再睡着", "focus"),
            ("先提神再工作，然后别再让我睡着", "focus"),
            ("先放松再学习，但我想提神", "energized"),
            ("Relax, then study, then no vocals", "focus"),
            ("Wake up first, then relax", "calm"),
            ("Study first, then don't wake me up", "focus"),
            ("我想专注，不想再睡", "focus"),
            ("刚睡醒，想再睡三十分钟", "calm"),
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(parse_request(prompt).target_state, target)

    def test_sequence_preserves_start_deadline_and_constraints(self) -> None:
        request = parse_request("不要人声，我现在很清醒先放松半小时后再专注工作，别太吵，不要压抑")
        self.assertEqual((request.source_state, request.target_state), ("energized", "focus"))
        self.assertEqual((request.duration_sec, request.time_mode), (1800, "arrival"))
        self.assertEqual(request_constraints(request), ["avoid_vocals", "low_stimulation", "avoid_gloom"])

    def test_negation_applies_only_to_the_nearby_cue(self) -> None:
        for prompt, target in (
            ("不想睡觉，想工作", "focus"),
            ("我想放松，不需要提神", "calm"),
            ("不要人声，想提神", "energized"),
            ("别让我睡着，先工作", "focus"),
            ("工作，别让人睡着", "focus"),
            ("不想提神，想放松", "calm"),
            ("写代码，不想要提神的", "focus"),
            ("我现在没有动力，想学习", "focus"),
            ("别让我太清醒，准备睡觉", "calm"),
            ("不要睡太久，只想睡十分钟", "calm"),
            ("Don't wake me up, help me sleep", "calm"),
            ("Help me study, not fall asleep", "focus"),
            ("Help me focus without falling asleep", "focus"),
            ("我想focus，不要提神", "focus"),
            ("Not too loud, help me wake up", "energized"),
            ("Relax, no lift", "calm"),
        ):
            with self.subTest(prompt=prompt):
                self.assertEqual(parse_request(prompt).target_state, target)
        self.assertNotIn("gentle_uplift", request_constraints(parse_request("focus, not uplifting")))

    def test_optional_and_required_constraints(self) -> None:
        for prompt in (
            "不要带歌词的歌", "别有人声", "学习，不想听人声", "不想听到人声", "不想要人声", "别放人声",
            "study, without any vocals", "NO LYRICS", "no singing",
        ):
            with self.subTest(prompt=prompt):
                self.assertTrue(parse_request(prompt).no_vocals)
        for prompt in (
            "不要纯音乐", "不想要纯音乐", "不一定要纯音乐", "想要纯音乐以外的", "not necessarily instrumental", "vocals are fine",
            "no need to avoid vocals", "no need for instrumental music", "I don't need it to be instrumental",
        ):
            with self.subTest(prompt=prompt):
                self.assertFalse(parse_request(prompt).no_vocals)
        for prompt in ("别太安静", "不需要低刺激", "doesn't need to be quiet"):
            with self.subTest(prompt=prompt):
                self.assertFalse(parse_request(prompt).quiet)
        for prompt in ("特别安静", "别太吵", "not too loud", "low-stimulation"):
            with self.subTest(prompt=prompt):
                self.assertTrue(parse_request(prompt).quiet)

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
