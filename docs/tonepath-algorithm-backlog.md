# Tonepath Algorithm Backlog

Use these questions to investigate a listening problem before tuning the selector. The observations below come from one local library, not a benchmark target for other listeners.

## Local Evaluation Notes

1. **E1 complete. Warning noise.** Ordinary scoring adjustments no longer trigger `!`. The same 15 local scenarios retained all 104 queue positions, scores and timings. The 59 intensity warnings became ordinary trade-off notes. This checks the explanation, not how the tracks sound.
2. **E2 complete. Constraint comparison.** On the same 99-track library, adding “不要压抑” to the calm request changed the parsed label but none of 297 track/phase scores or conflict flags. Adding “不要人声” to the coding request lowered mean estimated vocalness from 0.213 to 0.169. Adding “不要太吵” to the chores request lowered mean loudness from -16.03 to -17.06 dBFS. These observations are not targets.
3. **E3 complete. Constraint handling.** “不要压抑” now adds `avoid_gloom`, not a goal to become upbeat. On this library, darkness and sadness both reflected the same valence estimate. Use the strongest signal once, not three separate penalties. The calm comparison changed 174 of 297 scores, but the same six songs still won. For 45 minutes of coding without vocals, adding the constraint lowered mean estimated darkness from 0.274 to 0.264, while tension rose from 0.175 to 0.195. Check this trade-off by ear. All 15 built-in full paths kept their order and timing (10 PASS, 5 WARN with preferences); the fixed candidate samples in `eval diagnose --limit 8` passed all 15.
4. **E4 complete. Repeated openings.** On 15 built-in requests, baseline and rules-only paths had five distinct openers. Likes alone and full preferences reduced this to two, yet mean queue overlap barely changed (28.9% baseline, 28.5% personalized). Even without Likes, one opener won ten times. Across the 85 pairs with different destinations, 39 shared an opener with preferences on, but mean song overlap was only 20.2%.

   The library had 99 files (97 distinct songs). For quiet sleep, 19 songs had no known conflict and the only close alternative already played second. For both wake-up prompts, the pool held 45 songs; a single Like reduced nearby alternatives from 44 to zero. Check narrow low-stimulation pools separately from preference strength. Neither counts nor score gaps prove listener fatigue.
5. **F1 complete. Like strength.** The former 1.5-point bonus exceeded the full 1-point timing window. A 0.05-point edge is enough to offset a small energy mismatch, not a whole feature. On the same library with one Like and two rules, distinct openers went from two to five and same-start pairs from 55 to 46 of 105. Mean song overlap rose from 28.5% to 29.1%. Ten paths still started with the same two songs.

   Compared with rules alone, the calibrated Like moved the song earlier in four paths without changing membership. The ten-minute wake-up path recovered its middle stage, but now starts with a march. Check by ear whether it feels gradual. The quiet sleep path still skips its middle stage even without Likes.
6. **F2 complete. Short transitions.** On the 20-minute sleep path, the opening left just 76 seconds before the planned handoff. The selector skipped the middle stage, then chose the same 4:33 track for the destination. It now scores that track as a transition. The five songs still play in the same order for 20:42.

   Across six requests (sleep, coding, calming down, waking up, gentle uplift and quiet work) at every whole minute from 2 to 40, paths missing a stage fell from 90 to 54 of 234. All kept their opener, songs and duration. Of the 36 recovered transitions, 16 swapped adjacent tracks and 20 kept playback order. Of the remaining 54, 39 had fewer than three songs, five had already passed the handoff and ten lacked a close fit within budget. Stage coverage alone is not evidence of a smoother listen.

```bash
uv run tonepath eval path "我很焦虑，想二十分钟后平静下来" --compare-request "我很焦虑，想二十分钟后平静下来，不要压抑"
uv run tonepath eval path "我想专注写代码四十五分钟" --compare-request "我想专注写代码四十五分钟，不要人声"
uv run tonepath eval path "我想专注写代码四十五分钟，不要人声" --compare-request "我想专注写代码四十五分钟，不要人声，也不要压抑"
uv run tonepath eval path "我想整理房间，来点有节奏的" --compare-request "我想整理房间，来点有节奏的，不要太吵"
uv run tonepath eval path "我心情低落" --compare-request "我心情低落，想温暖一点"
uv run tonepath eval path --suite --compare-preferences --json
uv run tonepath eval repetition
```

## G1: Feedback on the first song

```bash
uv run tonepath eval feedback --suite
uv run tonepath eval feedback "我刚睡醒，需要十分钟慢慢提神" --action more-energy
uv run tonepath eval feedback "深度工作四十五分钟，低刺激，不要人声" --action quieter
```

On the same 99-track library, compare the mean per song over the remaining queue. Quieter moved energy down in 7 of 15 cases, up in 2 and left it unchanged in 6. More energy moved it up in 6, down in 4 and left it unchanged in 5. All 9 new no-vocals requests lowered estimated vocalness; the other 6 already requested it. These are directions, not perceptual thresholds.

- **Direction:** In both cases where the next song lost energy after requesting more, a short song fit the internal handoff better. For the ten-minute wake-up request, a 63-second track ranked 57th but within one point of the top score filled a 62-second gap. Next energy fell from 0.636 to 0.504. Seven more-energy paths also introduced tracks flagged under the original phase targets but not the adjusted ones. Raising target energy can switch off a low-stimulation guard.
- **Timing:** Absolute target error grew in 13 of 25 timed adjustments, by 1 second to 9:45. The 45-minute work path went from 44:34 to 34:49. Shorter songs and per-phase slot limits left the queue short. In a diagnostic comparison, dropping those limits reached 43:12 with 11 songs instead of the original 10. This isolates a constraint, not a proposed change to the queue limit.

## G2.1: Preserve the original request during feedback

On the G1 library, raising the energy target used to switch off phase guards at thresholds such as 0.45. The 7 affected paths had 13 newly conflicting picks under the original targets (12 tag risks and one fast track). Keeping the stricter guard while scoring against the new target removed all 13. Initial selections, quieter and no-vocals reports were unchanged. A small library can still require a flagged fallback.

More-energy feedback raised mean remaining energy in 7 of 15 cases instead of 6. Three still went down and two next songs still went in the opposite direction. Check those separately. Across the 10 timed requests, mean absolute error fell from 96.4 to 72.5 seconds. For G3, keep an eye on `Deep work for one hour, low stimulation, instrumental`: the adjusted queue went from 60:06 to 58:44. With 195 seconds left and one slot, the closest eligible timing choice within the score window lasted 119 seconds.

## G2.2: Direction at internal handoffs

The two next-song reversals above came from timing, not a better match to the adjusted request. Keep the planned next song if it still fits the same stage, ranks higher without a conflict, and the timing substitution would move energy against the feedback. This does not override a requested end or arrival time.

On the same 99 tracks, only two of the 45 G1 reports changed from G2.1. After asking for more energy, both next songs stayed at 0.636 instead of dropping to 0.504 or 0.611. The ten-minute path went from 9:21 to 9:58; the twenty-minute path went from 19:59 to 20:04. No new conflicts appeared. Mean remaining energy still went the opposite way in two quieter and two more-energy cases. Check the actual substitutions and queue lengths before treating an average as a listening failure.

## G3: Recover time lost to shorter replacements

Run the G1 suite above. Reusing the original number of songs per stage cut the 45-minute writing path to 34:49 after quieter feedback. Lifting all stage limits also moved an on-time arrival and reversed one more-energy result. Instead, keep the rebuilt order and consider extra whole songs only at the requested boundary. Reserve the landing track first for arrival requests. Keep a fixed score window relative to the rebuilt tail; don't relax it as songs are added.

On the same 99 tracks, mean absolute error across 25 timed adjustments was 104.4s at G1, 93.4s at G2.2 and 41.4s at G3. Compared with G2.2, 7 errors shrank and 18 stayed the same. The writing path reached 43:12; the 30-minute focus arrival moved from 27:43 to 30:04. The initial queues, next songs and feedback direction counts were unchanged, with no new conflicts.

This only addresses shortfalls. Eleven adjustments still had more error than before the user gave feedback. In particular, quieter feedback on the one-hour deep work path still yields 62:30; the more-energy path stays at 58:44. Do not trade away stage fit just to hit the clock.

## K3: Sustained loud passages (evaluation only)

`tonepath eval sections --suite` measured all 103 positions on the K1 library. In the 12 calm, focus or explicitly quiet requests (87 positions, 21 tracks), 20 positions pointed to just **five tracks**. One track accounted for nine positions right at the 6 LU local-rise cutoff. Raising both 6 LU cutoffs to 7 left five positions on three tracks. These are repeated recommendations, not independent listening judgments.

A quiet opening alone would be misleading: one passage rose 23.8 LU from the opening but only 0.8 LU from the previous 15 seconds and 1.4 LU above the whole song. Conversely, the sleep path included a sustained passage 6.7 LU above the song but only 1.0 LU above the preceding window. Audition sustained levels separately from local rises before considering ranking changes.

Checking every eligible one-second start in the K1 raw series found the same five tracks as checking only each song's strongest middle window on those 21 tracks. This does not establish recall on other libraries.

Keeping the outer 15 seconds excluded and varying both the strongest and preceding window lengths (10/15/20 seconds) gave 5/5/1 tracks. Only one appeared at all three lengths. At 20 seconds two frequent examples landed just short of 6 LU (5.9 above the song and 5.8 above the preceding window). Do not use these cutoffs as automatic penalties.

## L1: Request understanding before selection

Run `tonepath eval intent --pairs --json` alongside the original 55 regression prompts. The paired suite checks only the fields named in each example. For now, “no lyrics” and “no vocals” both map to the existing `no_vocals` flag; the check says nothing about whether a recording contains speech or singing.

Baseline at `a1ae866` (parser and selector unchanged in L1):

- **Local:** 7/19 pairs passed. Of 38 inputs, 7 missed the destination, 4 missed or invented a vocal constraint and 1 inverted a quiet preference. Substring matching confuses “sleepy” with “sleep” and treats a negated destination as a goal. Fixed phrases miss variants such as “不要有人声”.
- **Simulated Smart replies:** 2/6 pairs passed. Missing or non-string destinations can become focus, a missing source can overwrite a known starting state, and a valid uplift destination is not accepted unless the local fallback already picked it. These are integration checks, not model scores.
- **Queue impact:** On one isolated 99-track library, hold preferences fixed, replace only mismatched request fields in memory, rebuild phases and rerun the same selector. The first three track IDs or their order changed in all 12 local mismatches (7 changed openers) and 3 of 4 Smart mismatches. Correcting the source alone left the queue unchanged. Several prompts exercise the same failure; these are not independent observations or evidence that a different queue sounds better.

## L2.1: Local request understanding

Local pairs improved from 7/19 to 19/19 without changing the examples or selector. The planner separates sleep context from sleep goals, checks negation next to each cue, and recognizes common variations in vocal and quiet requests. For example, “刚睡醒，想专注工作” leads to focus, while “刚睡醒，想再睡” still leads to calm.

On the same 99 eligible tracks with fixed preferences, all 12 corrected inputs produced the exact track order from L1's in-memory corrections. Seven changed the opening track. The other 26 local queues, 55 original intent checks and 15 standard path reports were unchanged. This measures agreement with the intended request, not listening quality.

Simulated Smart results stayed at 2/6. Check how partial replies are merged with the local plan separately. Local matching also does not resolve arbitrary compound requests or distinguish “fewer vocals” from a strict ban.

## L2.2: Partial Smart replies

The same six simulated Smart pairs improved from 2/6 to 6/6. Missing or invalid fields no longer supply a default goal or overwrite a known source. A valid `uplift` goal now selects the planner's existing hold, stabilize and lift stages.

On the same 99 tracks and preferences, three of the 50 inputs changed track order or membership from L2.1 (two changed openers). Correcting the missing source changed the starting state but not the queue. All 50 orders matched L1's reference orders, including the 26 originally correct local inputs. The 55 original intent checks and 15 local path reports were unchanged.

These fixtures test how Tonepath handles responses, not how often a provider understands a prompt. A supported but incorrect goal can still override the local one.

## L3: One time goal, two meanings

The local parser used to read the last digit of `1.5 hours` or stop at the first unit of a compound time. Smart could supply minutes without enabling timed selection. Both paths now pass the time and its meaning together. The selector still uses whole songs.

On the same 99 eligible tracks, `专注1.5小时`, `专注一个半小时` and `专注一小时三十分钟` used to queue 299:34, 30:03 and 59:49 respectively. All now match the 22 songs and stages of `专注90分钟` (90:52). With an arrival goal instead, the first focus track starts at 89:44 and ends at 92:21. The original 55 intent cases, 25 pairs and 15 standard path reports were unchanged. These are queue timings, not measurements of a listener's state.

## L4: Secondary constraints without changing the goal

At `0376558`, “想提神，但不要太吵” parsed as quiet but changed none of the 297 track/phase scores. Energized paths now use a bounded penalty for recordings above -9 dBFS instead of lowering tempo or energy targets. A secondary request for a brighter mood raises each phase's valence target without switching to the dedicated uplift path.

On 99 eligible tracks with fixed preferences, mean track loudness fell in 13 of 16 quiet wake-up comparisons and stayed the same in three. All retained the same stages. For “想提神三十分钟，但不要太吵”, 69 scores changed with no new conflicts. Mean loudness went from -9.77 to -10.89 dBFS, mean tempo from 123 to 127 BPM and queue length from 30:18 to 30:14. “工作三十分钟，想开心一点” changed scores but kept the same queue. The 15 standard path reports were unchanged. These are local estimates, not listening tests.

## M1: Current state versus destination

The local planner used to rank goal keywords across the entire request. In “我现在很清醒，想安静入睡二十分钟”, being alert won over the request to sleep. The planner now separates explicit starting descriptions from goals. It still reads timing and constraints from the whole request. A different starting label alone does not change ranking.

At `65a4aa2`, none of ten new pairs passed both sides. After M1, all 35 pairs passed (28 local, 7 simulated Smart). On the same 99 eligible tracks and preferences, 9 local inputs and 2 simulated replies corrected the destination and changed the opener. Six source-only corrections left the queues intact. All 20 new queues matched the original selector run with just the expected states substituted. The sleep example moved from warmup/lift/energize to soften/settle/calm (mean estimated energy 0.664 to 0.414).

The original 55 inputs, 50 paired inputs and 15 standard path reports were unchanged. These checks cover common bilingual phrases, not arbitrary multi-goal requests, live provider accuracy or listening quality.

## M3.1: Explicit goal order

The local parser used to apply keyword priority across steps. It now looks for the last affirmative goal in sequences such as “先放松再专注” and “wake up first, then study”. A trailing constraint or negation does not replace the goal. The planner still uses the destination's existing phases, not a custom schedule for each step.

On the same 99 eligible files, all six ordered requests from M2 reached the intended focus goal (previously zero). All 39 intent pairs passed, including eight with simulated Smart replies. The original 125 inputs kept their interpretations, queues and scores, and all 15 standard path reports were unchanged. This verifies goal selection, not whether the opening music fits the requested first step.

## M3.2: Maintaining a stated condition

“I'm focused, keep me there” used to fall back to steady because the local parser correctly excluded the starting description but found no named destination. An affirmative request to maintain a stated focus, calm or energized state now reuses it as the goal. A different explicit destination takes priority. “Keep playing” and “keep the volume low” do not ask to maintain a mood.

On 99 eligible files, all six M2 maintenance prompts matched their explicit destinations and reference queues (previously zero). All 44 pairs passed, including nine simulated Smart pairs. The previous 133 inputs and 15 standard path reports were unchanged. A focus-to-focus request still uses the usual decompress, stabilize and focus phases. Choosing a different opening is a separate listening question.

## Open Questions

- **K1/K2: Sections vs whole-track feel.** In one 97-file deduplicated library, 48 openings were at least 6 LU quieter than the middle and none were 6 LU louder. Simple same-phase swaps based on the outer 15 seconds reduced the average absolute level gap (after filtering very quiet readings) by 2.27% across 88 joins, but improved only one path and worsened two. This is not a listening-quality result. Optional [section summaries](user-guide.md) now capture sustained loudness and voice evidence without changing ranking.
- **Rhythm vs emotional color:** some songs have usable rhythm but feel gloomy or tense. Selector evidence needs better separation between movement, valence, tension, and darkness.
- **Sad to gently uplifting:** the path should lift gradually without jumping to loud, vocal-heavy, or dramatic tracks.
- **CLAP / hybrid promotion gate:** CLAP and hybrid remain evaluation-only until they show stable improvement over selector across emotion-transition scenarios.
- **Library coverage:** if a target mood has too few good candidates, selector tuning cannot create suitable music. Benchmark failures should distinguish library gaps from scoring mistakes.

## Evaluation Gates

- **Request fit before preferences:** use `eval path --suite --compare-preferences` to inspect actual changes in timing, phases and risks, keeping Dislikes excluded. Check the affected tracks by ear; a change in warning count alone is not a listening result.
- **Feedback scope:** Skip, too-loud, too-slow, and no-vocals may adjust the loaded path, never the next Request's scores. Keep saved events available for suggestions. Only explicit reactions and applied rules carry over as preferences.
- **K0: Candidate parity.** `eval bakeoff` and `eval diagnose` use the same in-scope, accessible, prepared files and Dislike exclusions (including verified copies) for all three engines. Coverage counts files before per-path deduplication. CLAP ranks only files with usable vectors; hybrid can fall back to local evidence. Partial coverage makes comparisons inconclusive, not a model win or regression. A withheld bonus is not a cache miss.
- **Safety is not listening quality:** existing checks primarily test stored feature thresholds, metadata, and affect estimates. A passing suite does not independently prove that music feels warm, reassuring, or gently uplifting.
- **Semantic promotion:** compare the engines on the same eligible tracks and fixed prompts; report safety regressions separately from semantic relevance and phase transitions. Use listening labels to establish improvement before enabling an experimental mode.
- **Retrieval infrastructure:** cached embeddings and exact similarity scoring already support the current small library. Consider LanceDB only after measured retrieval latency/scale or a concrete Memory retrieval requirement; adding an index alone does not improve audio evidence or emotion judgments.

## Current Rule

Keep explanation changes separate from ranking and model changes. Compare the same library, preferences and requests before and after each change.

Duration and arrival targets use whole songs. Use `eval path --suite` to spot skipped phases and timing differences, then verify the transition by ear. A queue can meet its total duration and still skip the middle phase.

Skip keeps the remaining slot limits. Other adjustments on timed paths may add suitable whole songs if shorter replacements increase the timing error (G3). Rebuilds do not return to earlier phases.
