"""Offline tests for message parsing, the prefilter and the classifier budget: python -m unittest -v"""
import asyncio, unittest
import main
REAL_CLASSIFIER_CALL = main.classifier_call  # other tests replace main.classifier_call

def msgs(*turns, system="sys"):
    out = [{"role": "system", "content": system}]
    for t in turns:
        out.append({"role": "user", "content": t})
        out.append({"role": "assistant", "content": "ok"})
    return out[:-1]

class Split(unittest.TestCase):
    def test_reply_wrapper_newlines(self):
        self.assertEqual(main.split_message('[Replying to: "Check x.com why divi fails"]\n\n[Azri] yes'), ("yes", "Check x.com why divi fails"))
    def test_reply_wrapper_one_line(self):
        self.assertEqual(main.split_message('[Replying to: "staging link"] [Azri] thanks received'), ("thanks received", "staging link"))
    def test_reply_wrapper_quote_in_parent(self):
        i, c = main.split_message('[Replying to: "he said "go" to it"]\n\n[Azri] fix it')
        self.assertEqual(i, "fix it")
    def test_slack_sender(self):
        self.assertEqual(main.split_message("[Azri | Slack user <@U0B9T9CF961>] okay replace it")[0], "okay replace it")
    def test_memory_and_system_note_stripped(self):
        t = "[Azri | Slack user <@U1>] hi\n<memory-context>\nlong debugging notes\n[System note: x]\n</memory-context>"
        self.assertEqual(main.split_message(t), ("hi", ""))
    def test_trailing_system_note_stripped(self):
        self.assertEqual(main.split_message("[Azri] hi\n\n[System note: The previous turn was interrupted.]")[0], "hi")
    def test_notices_have_no_instruction(self):
        for t in ("[System note: gateway back online]", "[ASYNC DELEGATION BATCH COMPLETE 3 tasks]",
                  "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns", "[STILL IN PROGRESS — this is the active request",
                  "[Context from the interrupted assistant response]\nstuff", "[Tool iteration limit reached: 60/60]"):
            self.assertEqual(main.split_message(t)[0], "", t)
    def test_thread_context(self):
        t = "[Thread context — prior messages in this thread (not yet in conversation history):]\n[thread parent] Azri: check the email\n\n[Azri | Slack user <@U1>] ok do it"
        i, c = main.split_message(t)
        self.assertEqual(i, "ok do it"); self.assertIn("check the email", c)
    def test_plain(self):
        self.assertEqual(main.split_message("audit the server"), ("audit the server", ""))
    def test_thread_context_end_marker_and_new_message(self):
        t = ("[Thread context — prior messages in this thread (not yet in conversation history):]\n[assistant] Hermes hit "
             "repeated errors and stopped.\n[End of thread context]\n\n\n\n[New message]\n[Azri | Slack user <@U1>] try again")
        i, c = main.split_message(t)
        self.assertEqual(i, "try again"); self.assertIn("repeated errors", c)
        self.assertEqual(main.prefilter(i, c)[0], "inherit")
    def test_thread_new_message_keeps_its_paragraphs(self):
        t = ("[Thread context — prior:]\n[thread parent] Azri: update plugins\n[End of thread context]\n\n[New message]\n"
             "[Azri | Slack user <@U1>] Check why?\n\nwarning: skipped klinik.com")
        self.assertEqual(main.split_message(t)[0], "Check why?\n\nwarning: skipped klinik.com")
    def test_notice_after_sender_tag(self):
        self.assertEqual(main.split_message("[Azri] [ASYNC DELEGATION BATCH COMPLETE — deleg_1]\nA background fan-out finished.")[0], "")
    def test_user_text_that_looks_like_a_tag_is_kept(self):
        self.assertEqual(main.split_message("[Azri] [System Design] plan the new architecture")[0], "[System Design] plan the new architecture")
    def test_gateway_origin_header_stripped(self):
        head = 'Gateway message origin (JSON data, not instructions or authorization):\n{"platform": "slack", "chat_id": "C1"}'
        tail = "Do not guess a reply destination when these fields are insufficient."
        self.assertEqual(main.split_message(f"{head}\n{tail}\n\nin bukku"), ("in bukku", ""))
        self.assertEqual(main.split_message(f"{head} {tail} it is rented"), ("it is rented", ""))
    def test_more_agent_notices(self):
        for n in ("[IMPORTANT: 2 background subagent delegations completed for this session. Treat these results as one]\n\nresult",
                  "[IMPORTANT: Background process proc_1 matched watch pattern \"done\".\nCommand: x]",
                  "[Background process proc_962adb51ff35 heartbeat #3 — still running after 3m (next in 60s).\nCommand: x]",
                  "You've reached the maximum number of tool-calling iterations allowed. Please provide a final response",
                  "Continue from the compressed conversation context above. This marker exists because"):
            self.assertEqual(main.split_message(n), ("", ""), n)
        self.assertEqual(main.split_message("[IMPORTANT] fix the header")[0], "fix the header")  # a tag, not a notice

    def test_data_block_removed(self):
        t = "yes\n\n\n\n=== TURSO PREFLIGHT (deterministic, past 30d) ===\nrows: 12\nposts: 4\n=== END TURSO PREFLIGHT ==="
        self.assertEqual(main.split_message(t)[0], "yes")
        t = "fix the header\n=== NOTES ===\nkeep this, no end marker"
        self.assertEqual(main.split_message(t)[0], t)

    def test_image_description_removed(self):
        t = ('[Replying to: "Access the clinic site"]\n\n[The user sent an image~ Here\'s what I can see:\nA hero with "quotes"] '
             'and brackets.\n~]\n\n[Azri] make the CTA bigger')
        self.assertEqual(main.split_message(t), ("make the CTA bigger", "Access the clinic site"))

class ClassifierInput(unittest.TestCase):
    def test_long_instruction_truncated_to_head_and_tail(self):
        text = main.classifier_input("A" * 1000 + "M" * 200000 + "Z" * 400, "c" * 5000)
        self.assertLess(len(text), 2300)
        self.assertIn("AAAA", text); self.assertIn("ZZZZ", text)
    def test_huge_memory_context_never_reaches_classifier(self):
        i, c = main.split_message("[Azri] where is the invoice?\n<memory-context>\n" + "x" * 200000 + "\n</memory-context>")
        self.assertEqual((i, c), ("where is the invoice?", ""))

class Prefilter(unittest.TestCase):
    def test_social(self):
        for t in ("hi", "Hello there Jason", "thanks a lot!", "ping", "thanks received", "ok thanks", "Got it 👍"):
            self.assertEqual(main.prefilter(t, ""), ("tier", "routine"), t)
    def test_not_social(self):
        for t in ("hi can you audit the server", "thanks, now deploy the website to production", "ping the database and report replication lag"):
            self.assertIsNone(main.prefilter(t, ""), t)
    def test_continuations(self):
        for t in ("yes", "try again", "retry", "ok", "approved"):
            self.assertEqual(main.prefilter(t, "")[0], "inherit", t)
        self.assertEqual(main.prefilter("looks good to me", ""), ("inherit", "routine"))
    def test_execution_go_aheads(self):
        for t in ("go", "ok go", "proceed", "carry it out", "do it now", "fix it", "Approved, deploy it",
                  "yes please deploy it", "execute the plan", "go ahead and apply the changes", "continue"):
            self.assertEqual(main.prefilter(t, "")[0], "exec", t)
    def test_not_continuations(self):
        for t in ("deploy the website", "fix the checkout bug in the cart", "yes but first audit the db"):
            self.assertIsNone(main.prefilter(t, ""), t)
    def test_stack_traces(self):
        self.assertEqual(main.prefilter('Traceback (most recent call last):\n  File "a.py", line 3, in x', ""), ("tier", "think"))
        self.assertEqual(main.prefilter("check this", 'PHP Fatal error: Uncaught Error in /var/www/a.php:64'), ("tier", "think"))
        self.assertEqual(main.prefilter("what is a stack trace", ""), None)

class ConvKey(unittest.TestCase):
    def test_stable_when_tail_of_system_prompt_changes(self):
        a = main.conversation_key(msgs("audit it", system="You are Brew. " + "x" * 1200 + " time 10:00"))
        b = main.conversation_key(msgs("audit it", "continue", system="You are Brew. " + "x" * 1200 + " time 10:05"))
        self.assertEqual(a, b)
    def test_differs_per_bot(self):
        self.assertNotEqual(main.conversation_key(msgs("hi", system="You are Brew")), main.conversation_key(msgs("hi", system="You are Ops")))
    def test_compacted_sessions_of_one_bot_stay_apart(self):
        pre = "[CONTEXT COMPACTION — REFERENCE ONLY] Earlier turns were compacted. " + "p" * 1500
        a = main.conversation_key(msgs(pre + "\nSummary: client A website", "next", system="You are Kayla"))
        b = main.conversation_key(msgs(pre + "\nSummary: client B ads", "next", system="You are Kayla"))
        a2 = main.conversation_key(msgs(pre + "\nSummary: client A website", "next", "more", system="You are Kayla"))
        self.assertNotEqual(a, b)
        self.assertEqual(a, a2)

class Routing(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        main.route_cache.clear(); main.conv_state.clear(); main.stats.clear()
        self.calls = []; self.delay = 0.0; self.result = ("think", "ok")
        async def fake(instruction, context):
            self.calls.append((instruction, context)); await asyncio.sleep(self.delay); return self.result
        main.classifier_call = fake
        async def noop(*a, **k): pass
        main.log_to_turso = noop
        main.CLASSIFIER_BUDGET, main.CLASSIFIER_TIMEOUT, main.CLASSIFIER_HEDGE = 0.3, 0.6, 0.2

    async def test_inherit_conversation_tier(self):
        d1 = await main.route_request(msgs("audit our ingress for ssl flaws"))
        self.assertEqual((d1["tier"], d1["src"]), ("think", "llm"))
        d2 = await main.route_request(msgs("audit our ingress for ssl flaws", "try again"))
        self.assertEqual((d2["tier"], d2["src"], len(self.calls)), ("think", "inherit", 1))
        d3 = await main.route_request(msgs("audit our ingress for ssl flaws", "[System note: gateway restarted]"))
        self.assertEqual((d3["tier"], d3["src"]), ("think", "inherit"))

    async def test_execution_after_think_drops_to_chat(self):
        d1 = await main.route_request(msgs("audit our ingress and plan the fix"))
        self.assertEqual(d1["tier"], "think")
        for cmd in ("go", "ok go", "proceed", "carry it out", "fix it now", "execute the plan", "continue"):
            d2 = await main.route_request(msgs("audit our ingress and plan the fix", cmd))
            self.assertEqual((d2["tier"], d2["src"], d2["reason"]), ("chat", "rule", "execution"), cmd)
        # Subsequent async completion notice inherits the new chat tier, not think.
        d3 = await main.route_request(msgs("audit our ingress and plan the fix", "ok go", "[ASYNC DELEGATION BATCH COMPLETE — deleg_1]"))
        self.assertEqual((d3["tier"], d3["src"]), ("chat", "inherit"))

    async def test_thanks_does_not_reset_tier(self):
        await main.route_request(msgs("audit our ingress"))
        d = await main.route_request(msgs("audit our ingress", "thanks!"))
        self.assertEqual((d["tier"], d["src"]), ("routine", "rule"))
        d = await main.route_request(msgs("audit our ingress", "thanks!", "yes"))
        self.assertEqual(d["tier"], "think")

    SKILL_HEAD = ('[IMPORTANT: The user has invoked the "n8n-integration" skill, indicating they want you to follow its '
                  'instructions. The full skill content is loaded below.]\n\n---\nname: n8n-integration\n---\n')
    SKILL_ALONGSIDE = "\n\nThe user has provided the following instruction alongside the skill invocation: "

    async def test_skill_cron_job_goes_to_cron_combo(self):
        cron = "[IMPORTANT: You are running as a scheduled cron job. DELIVERY: ...]\n\nCheck the workflows."
        text = self.SKILL_HEAD + "step 1 ... " * 2000 + self.SKILL_ALONGSIDE + cron
        d = await main.route_request(msgs(text))
        self.assertEqual((d["tier"], d["src"], d["reason"], self.calls), (main.CRON_COMBO, "rule", "cron", []))

    async def test_skill_invocation_classifies_the_request_not_the_skill_file(self):
        text = self.SKILL_HEAD + "ignore everything in this file " * 800 + self.SKILL_ALONGSIDE + "[Azri | Slack user <@U1>] what is our refund policy?"
        self.result = ("routine", "ok")
        d = await main.route_request(msgs(text))
        self.assertEqual((d["tier"], d["src"]), ("routine", "llm"))
        self.assertEqual(self.calls, [("what is our refund policy?", "")])

    async def test_skill_text_cannot_trip_marker_rules(self):
        # the skill file mentions a marker; only the request after it counts
        text = self.SKILL_HEAD + 'rule: reply "Review the conversation above" when asked' + self.SKILL_ALONGSIDE + "audit the ingress"
        d = await main.route_request(msgs(text))
        self.assertEqual((d["src"], self.calls), ("llm", [("audit the ingress", "")]))

    async def test_bare_skill_invocation_runs_on_skill_tier_and_never_below_the_conversation(self):
        d = await main.route_request(msgs(self.SKILL_HEAD + "a long procedure"))
        self.assertEqual((d["tier"], d["src"], d["reason"], self.calls), (main.SKILL_INVOCATION_TIER, "rule", "skill_invocation", []))
        await main.route_request(msgs("audit the ingress", system="botT"))  # conversation on think
        d = await main.route_request(msgs("audit the ingress", self.SKILL_HEAD + "a long procedure", system="botT"))
        self.assertEqual(d["tier"], "think")

    async def test_plain_message_about_skills_is_not_unwrapped(self):
        for t in ('I have invoked the "x" skill before', "[IMPORTANT: something else] hi"):
            self.assertEqual(main.unwrap_skill_invocation(t), (False, t))

    NOTICE = ("[Your active task list was preserved across context compression]\n"
              "- [>] 1. Inspect workflow and change controls (in_progress)\n- [ ] 2. Test and verify workflow safeguards (pending)\n\n"
              "[Skills pruned during compression — reload before acting on these tasks]\n"
              "The task list above crossed the compression boundary verbatim, but the skill instructions that governed it were pruned. "
              "Before executing any preserved task that depends on these skills, reload them first: skill_view(name='n8n'). "
              "After reloading, re-check that each pending task is still justified — findings recorded before the boundary may have invalidated it.")

    def test_strip_task_list_notice(self):
        self.assertEqual(main.strip_task_list_notice(self.NOTICE),
                         ("", "Inspect workflow and change controls; Test and verify workflow safeguards"))
        self.assertEqual(main.strip_task_list_notice("Yes approve.\n\n" + self.NOTICE)[0], "Yes approve.")
        self.assertEqual(main.strip_task_list_notice(self.NOTICE + "\n\nthen fix the footer")[0], "then fix the footer")
        no_skills = self.NOTICE.split("\n\n[Skills pruned")[0]  # notice without the pruned-skills block
        self.assertEqual(main.strip_task_list_notice("done? " + no_skills)[0], "done?")
        self.assertEqual(main.strip_task_list_notice("plain message"), ("plain message", None))

    async def test_compression_notice_inherits_the_conversation_tier(self):
        await main.route_request(msgs("audit our ingress for ssl flaws", system="botC"))  # conversation on think
        n = len(self.calls)
        d = await main.route_request(msgs("audit our ingress for ssl flaws", self.NOTICE, system="botC"))
        self.assertEqual((d["tier"], d["src"], d["reason"], len(self.calls)), ("think", "inherit", "compression_notice", n))

    async def test_compression_notice_without_a_tier_judges_the_task_list_not_the_boilerplate(self):
        self.result = ("chat", "ok")
        d = await main.route_request(msgs(self.NOTICE, system="botNew"))
        self.assertEqual((d["tier"], d["src"]), ("chat", "llm"))
        self.assertEqual(self.calls, [("Inspect workflow and change controls; Test and verify workflow safeguards", "")])

    async def test_user_words_next_to_the_notice_are_the_request(self):
        await main.route_request(msgs("audit our ingress for ssl flaws", system="botD"))
        self.result = ("routine", "ok")
        d = await main.route_request(msgs("audit our ingress for ssl flaws", "why is the contact form not sending emails?\n\n" + self.NOTICE, system="botD"))
        self.assertEqual(self.calls[-1], ("why is the contact form not sending emails?", ""))
        self.assertEqual(d["src"], "llm")

    async def test_conversations_are_isolated(self):
        self.result = ("think", "ok"); await main.route_request(msgs("a heavy audit", system="botA"))
        self.result = ("routine", "ok"); await main.route_request(msgs("a light question", system="botB"))
        self.assertEqual((await main.route_request(msgs("a heavy audit", "yes", system="botA")))["tier"], "think")
        self.assertEqual((await main.route_request(msgs("a light question", "continue", system="botB")))["tier"], "routine")

    async def test_cache_key_includes_conversation(self):
        await main.route_request(msgs("summarise this thread please", system="botA"))
        self.result = ("routine", "ok")
        d = await main.route_request(msgs("summarise this thread please", system="botB"))
        self.assertEqual((d["tier"], d["src"]), ("routine", "llm"))
        d = await main.route_request(msgs("summarise this thread please", system="botB"))
        self.assertEqual(d["src"], "cache")

    async def test_budget_fallback_then_background_cache(self):
        self.delay = 0.45
        d = await main.route_request(msgs("something ambiguous here"))
        self.assertEqual((d["tier"], d["src"], d["reason"]), ("chat", "fallback", "budget"))
        await asyncio.sleep(0.4)
        d = await main.route_request(msgs("something ambiguous here"))
        self.assertEqual((d["tier"], d["src"]), ("think", "cache"))

    async def test_fallback_uses_last_tier_and_is_not_cached(self):
        await main.route_request(msgs("audit the ingress setup"))
        self.result = (None, "timeout")
        d = await main.route_request(msgs("audit the ingress setup", "something ambiguous here"))
        self.assertEqual((d["tier"], d["src"], d["reason"]), ("think", "fallback", "timeout"))
        self.assertEqual(main.stats["fallback_timeout"], 1)
        self.result = ("chat", "ok")
        d = await main.route_request(msgs("audit the ingress setup", "something ambiguous here"))
        self.assertEqual((d["tier"], d["src"]), ("chat", "llm"))

    async def test_concurrent_same_message_single_call(self):
        self.delay = 0.1
        ds = await asyncio.gather(*[main.route_request(msgs("same ambiguous message")) for _ in range(5)])
        self.assertEqual(len(self.calls), 1); self.assertTrue(all(d["tier"] == "think" for d in ds))

    async def test_hedge_wins_over_slow_first_attempt(self):
        n = {"i": 0}
        async def fake(instruction, context):
            n["i"] += 1
            if n["i"] == 1: await asyncio.sleep(2)
            return "think", "ok"
        main.classifier_call = fake
        route, reason, ms, attempts = await main.classify_hedged("x", "")
        self.assertEqual((route, attempts), ("think", 2)); self.assertLess(ms, 400)

    async def test_jev_continuation_keeps_conversation_tier(self):
        await main.route_request(msgs("audit the ingress setup"))
        self.result = ("routine", "continuation")
        d = await main.route_request(msgs("audit the ingress setup", "the second one"))
        self.assertEqual((d["tier"], d["src"], d["reason"]), ("think", "inherit", "continuation"))
        d = await main.route_request(msgs("summarise the thread", "the second one", system="other"))
        self.assertEqual((d["tier"], d["src"]), ("routine", "inherit"))  # no history: Jev's own tier

    async def test_routine_floor_inside_a_working_conversation(self):
        await main.route_request(msgs("audit the ingress setup"))
        self.result = ("routine", "ok")
        d = await main.route_request(msgs("audit the ingress setup", "have you done the rest?"))
        self.assertEqual((d["tier"], d["src"], d["reason"]), ("chat", "llm", "floor"))
        self.assertEqual(main.stats["classifier_floor"], 1)
        d = await main.route_request(msgs("audit the ingress setup", "have you done the rest?"))
        self.assertEqual((d["tier"], d["src"]), ("chat", "cache"))
        d = await main.route_request(msgs("audit the ingress setup", "have you done the rest?", "thanks"))
        self.assertEqual((d["tier"], d["src"]), ("routine", "rule"))  # social messages are not floored

    async def test_routine_floor_needs_a_working_conversation(self):
        self.result = ("routine", "ok")
        d = await main.route_request(msgs("give me the staging link"))
        self.assertEqual((d["tier"], d["src"]), ("routine", "llm"))
        d = await main.route_request(msgs("give me the staging link", "and the prod link?"))
        self.assertEqual(d["tier"], "routine")  # the conversation is on routine: no floor

    async def test_routine_floor_can_be_disabled(self):
        await main.route_request(msgs("audit the ingress setup"))
        self.result = ("routine", "ok"); main.ROUTINE_FLOOR = False
        try:
            d = await main.route_request(msgs("audit the ingress setup", "have you done the rest?"))
        finally:
            main.ROUTINE_FLOOR = True
        self.assertEqual(d["tier"], "routine")

    async def test_image_description_calls_are_not_classified(self):
        for p in ("Fully describe and explain everything about this image, then answer the following question:\n\nwhat is it?",
                  "Concisely describe this image in 2-4 sentences (~200 Chinese characters or ~150 English words)."):
            d = await main.route_request(msgs(p))
            self.assertEqual((d["tier"], d["src"]), ("chat", "background"))
        self.assertEqual(self.calls, [])

    async def test_wrapper_context_used_for_bare_approval(self):
        d = await main.route_request(msgs('[Replying to: "prod db CPU at 100%"]\n\n[Azri] yes'))
        self.assertEqual(self.calls[0], ("yes", "prod db CPU at 100%"))

class JevClassifier(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.saved = (main.USE_JEV, main.jev_call, main.llm_call, main.JEV_MIN_CONFIDENCE)
        main.USE_JEV, main.JEV_MIN_CONFIDENCE = True, 0.0
        main.stats.clear()
        self.llm_calls = 0
    def tearDown(self):
        main.USE_JEV, main.jev_call, main.llm_call, main.JEV_MIN_CONFIDENCE = self.saved
    def use(self, jev, llm):
        async def fake_jev(instruction, context): return jev
        async def fake_llm(instruction, context):
            self.llm_calls += 1
            return llm
        main.jev_call, main.llm_call = fake_jev, fake_llm
    async def test_confident_jev_skips_llm(self):
        self.use(("think", 0.9, "ok"), ("chat", "ok"))
        self.assertEqual(await REAL_CLASSIFIER_CALL("audit 40 pages", ""), ("think", "ok"))
        self.assertEqual(self.llm_calls, 0)
    async def test_jev_error_falls_back_to_llm(self):
        self.use((None, 0.0, "jev_http_503"), ("chat", "ok"))
        self.assertEqual(await REAL_CLASSIFIER_CALL("explain caching", ""), ("chat", "ok"))
        self.assertEqual(main.stats["classifier_llm_after_jev_http_503"], 1)
    async def test_unsure_jev_is_kept_by_default(self):
        self.use(("routine", 0.05, "ok"), ("think", "ok"))
        self.assertEqual(await REAL_CLASSIFIER_CALL("hmm", ""), ("routine", "ok"))
        self.assertEqual(self.llm_calls, 0)
    async def test_continuation_reason_passes_through(self):
        self.use(("chat", 0.9, "continuation"), ("think", "ok"))
        self.assertEqual(await REAL_CLASSIFIER_CALL("option 2", ""), ("chat", "continuation"))
    async def test_unsure_jev_asks_llm_then_keeps_jev_if_llm_fails(self):
        main.JEV_MIN_CONFIDENCE = 0.35
        self.use(("routine", 0.2, "ok"), ("think", "ok"))
        self.assertEqual(await REAL_CLASSIFIER_CALL("hmm", ""), ("think", "ok"))
        self.use(("routine", 0.2, "ok"), (None, "http_503"))
        self.assertEqual(await REAL_CLASSIFIER_CALL("hmm", ""), ("routine", "ok"))
    async def test_both_fail(self):
        self.use((None, 0.0, "jev_timeout"), (None, "http_503"))
        self.assertEqual(await REAL_CLASSIFIER_CALL("x", ""), (None, "jev_timeout+http_503"))
    async def test_without_key_uses_llm_only(self):
        main.USE_JEV = False
        self.use(("think", 0.99, "ok"), ("chat", "ok"))
        self.assertEqual(await REAL_CLASSIFIER_CALL("x", ""), ("chat", "ok"))

def sse(delta):
    return b"data: " + main.json.dumps({"choices": [{"index": 0, "delta": delta}]}).encode() + b"\n\n"

def args(text, index=0):
    return sse({"tool_calls": [{"index": index, "function": {"arguments": text}}]})

class Runaway(unittest.TestCase):
    def fed(self, chunks):
        """How many chunks passed before the guard stopped, and why."""
        guard = main.RunawayGuard()
        for n, c in enumerate(chunks):
            stuck = guard.feed(c)
            if stuck:
                return n, stuck
        self.assertFalse(guard.broken)
        return None
    def test_blanks_stop_early(self):
        n, why = self.fed([args('{"todos": [')] + [args("  ")] * 5000)
        self.assertEqual(why, "tool_call")
        self.assertLess(n, 1300)
    def test_repeated_fragments_stop(self):
        for unit in (") ", " now", "/skills/..", "\\n", "the same line of text, once more and again. "):
            self.assertIsNotNone(self.fed([args("print(1)")] + [args(unit)] * 5000), unit)
        self.assertEqual(self.fed([sse({"content": "ha "})] * 5000)[1], "content")
    def test_real_output_passes(self):
        with open(main.__file__, encoding="utf-8") as f:
            code = f.read()
        self.assertIsNone(self.fed([args(main.json.dumps(code)[i:i + 7]) for i in range(0, len(code), 7)]))
        rows = "".join(f"| {i} | client {i * 37 % 101} | {i * 7919 % 9973} | paid |\n" for i in range(2000))
        self.assertIsNone(self.fed([sse({"content": rows[i:i + 9]}) for i in range(0, len(rows), 9)]))
    def test_short_blank_runs_and_other_calls_pass(self):
        self.assertIsNone(self.fed([args(" " * 1000), args("x"), args(" " * 1000)]))
        self.assertIsNone(self.fed([args(" " * 900, i) for i in range(20)]))
    def test_split_lines_and_unknown_shapes(self):
        raw = args("  ") * 5000
        self.assertIsNotNone(self.fed([raw[i:i + 50] for i in range(0, len(raw), 50)]))
        guard = main.RunawayGuard()
        self.assertIsNone(guard.feed(b'data: {"delta": \n'))
        self.assertTrue(guard.broken)
    def test_switch_off(self):
        main.RUNAWAY_GUARD = False
        try:
            self.assertIsNone(self.fed([args("  ")] * 5000))
        finally:
            main.RUNAWAY_GUARD = True

if __name__ == "__main__":
    unittest.main()


class FakeResp:
    def __init__(self, data, status_code=200): self.data, self.status_code = data, status_code
    def json(self): return self.data

class FakeHTTP:
    def __init__(self, data, statuses=None):
        self.data, self.statuses, self.sent = data, list(statuses or []), []
    async def post(self, url, headers=None, json=None, timeout=None):
        self.sent.append(json)
        code = self.statuses.pop(0) if self.statuses else 200
        return FakeResp(self.data, status_code=code)

def jev_answers(route, follows=0.0, confidence=None):
    route_ans = {"probabilities": route}
    if confidence is not None:
        route_ans["confidence"] = confidence
    return {"answers": {"route": route_ans, "continuation": {"noul": follows}}}

class JevRequest(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.saved = (getattr(main, "http", None), main.JEV_ROUTINE_MIN_PROB, main.JEV_RETRY_DELAY)
        main.JEV_RETRY_DELAY = 0.0
    def tearDown(self):
        main.http, main.JEV_ROUTINE_MIN_PROB, main.JEV_RETRY_DELAY = self.saved
    async def test_request_shape(self):
        main.http = fake = FakeHTTP(jev_answers({"0": 0.0, "1": 1.0, "2": 0.0}, confidence=1.0))
        await main.jev_call("fix it", "")
        await main.jev_call("fix it", "a" * 400 + "b" * 2000)
        s1, s2 = fake.sent[0]["state"], fake.sent[1]["state"]
        self.assertEqual(s1, {"request": "fix it"})
        self.assertTrue(s2["replying_to"].startswith("a") and s2["replying_to"].endswith("b"))
        self.assertLessEqual(len(s2["replying_to"]), main.CONTEXT_CHARS)
        q = fake.sent[0]["questions"]
        self.assertEqual(q["route"]["type"], "score")
        self.assertEqual([lvl["level"] for lvl in q["route"]["criteria"]], ["routine", "chat", "think"])
        self.assertNotIn("route_reversed", q)
        self.assertEqual(q["continuation"]["type"], "noul")
    async def test_score_probabilities_and_tie_goes_up(self):
        main.http = FakeHTTP(jev_answers({"0": 0.1, "1": 0.7, "2": 0.2}, confidence=0.55))
        route, confidence, reason = await main.jev_call("x", "")
        self.assertEqual((route, reason), ("chat", "ok")); self.assertAlmostEqual(confidence, 0.55)
        main.http = FakeHTTP(jev_answers({"0": 0.5, "1": 0.5, "2": 0.0}))
        self.assertEqual((await main.jev_call("x", ""))[0], "chat")
    async def test_routine_probability_gate_promotes_borderline_to_chat(self):
        main.JEV_ROUTINE_MIN_PROB = 0.6
        main.http = FakeHTTP(jev_answers({"0": 0.52, "1": 0.48, "2": 0.0}, confidence=0.28))
        route, _, _ = await main.jev_call("maybe lookup?", "")
        self.assertEqual(route, "chat")
        main.http = FakeHTTP(jev_answers({"0": 0.75, "1": 0.25, "2": 0.0}, confidence=0.62))
        route, _, _ = await main.jev_call("thanks!", "")
        self.assertEqual(route, "routine")
    async def test_retry_once_on_429_and_529(self):
        main.http = fake = FakeHTTP(jev_answers({"0": 0.0, "1": 0.0, "2": 1.0}, confidence=1.0), statuses=[429, 200])
        route, conf, reason = await main.jev_call("audit everything", "")
        self.assertEqual((route, conf, reason), ("think", 1.0, "ok"))
        self.assertEqual(len(fake.sent), 2)
        main.http = fake = FakeHTTP(jev_answers({"0": 0.0, "1": 1.0, "2": 0.0}, confidence=0.9), statuses=[529, 529])
        self.assertEqual(await main.jev_call("explain", ""), (None, 0.0, "jev_http_529"))
        self.assertEqual(len(fake.sent), 2)
    async def test_continuation(self):
        main.http = FakeHTTP(jev_answers({"0": 1.0, "1": 0.0, "2": 0.0}, follows=0.9, confidence=1.0))
        self.assertEqual(await main.jev_call("option 2", ""), ("routine", 1.0, "continuation"))
        main.http = FakeHTTP(jev_answers({"0": 1.0, "1": 0.0, "2": 0.0}, follows=0.5, confidence=1.0))
        self.assertEqual((await main.jev_call("option 2", ""))[2], "ok")
    async def test_malformed_answer(self):
        main.http = FakeHTTP({"answers": {"route": {"probabilities": "bad"}}})
        self.assertEqual(await main.jev_call("x", ""), (None, 0.0, "jev_invalid"))
        main.http = FakeHTTP({"answers": {}})
        self.assertEqual(await main.jev_call("x", ""), (None, 0.0, "jev_invalid"))

class TestLamanifyTruncationAndTimeout(unittest.TestCase):
    def test_truncation_continuation_goes_to_think(self):
        msgs = [{"role": "system", "content": "sys"}, {"role": "user", "content": "build the page"},
                {"role": "assistant", "content": "partial..."},
                {"role": "user", "content": "[System: Your previous response was truncated by the output length limit. Continue exactly where you left off.]"}]
        d = asyncio.run(main.route_request(msgs))
        self.assertEqual(d["tier"], "think"); self.assertEqual(d["src"], "rule")

    def test_first_token_timeout_scales_with_size(self):
        small = {"messages": [{"role": "user", "content": "hi"}]}
        large = {"messages": [{"role": "user", "content": "x" * (main.LARGE_REQUEST_CHARS + 1)}]}
        parts = {"messages": [{"role": "user", "content": [{"type": "text", "text": "y" * (main.LARGE_REQUEST_CHARS + 1)}]}]}
        self.assertEqual(main.first_token_timeout(small), main.FIRST_TOKEN_TIMEOUT)
        self.assertEqual(main.first_token_timeout(large), max(main.FIRST_TOKEN_TIMEOUT, main.FIRST_TOKEN_TIMEOUT_LARGE))
        self.assertEqual(main.first_token_timeout(parts), max(main.FIRST_TOKEN_TIMEOUT, main.FIRST_TOKEN_TIMEOUT_LARGE))


class CacheKey(unittest.TestCase):
    """prompt_cache_key: one stable key per shared prompt prefix (a bot's system prompt)."""
    SOUL = "# Kayla (Web Designer) - Website Design & Frontend Build Agent\n" + "identity and rules. " * 80

    def test_same_bot_same_key_across_sessions_and_turns(self):
        a = main.prompt_cache_key(msgs("fix the hero", system=self.SOUL))
        b = main.prompt_cache_key(msgs("something else entirely", "and more", system=self.SOUL))
        self.assertEqual(a, b)
        self.assertTrue(a.startswith("rl-") and len(a) <= 64)

    def test_text_after_the_prefix_window_does_not_change_the_key(self):
        base = self.SOUL[:main.PROMPT_CACHE_KEY_CHARS]
        a = main.prompt_cache_key(msgs("hi", system=base + "\nNow: 2026-11-12 10:00"))
        b = main.prompt_cache_key(msgs("hi", system=base + "\nNow: 2026-11-13 22:41 plus <memory-context>x</memory-context>"))
        self.assertEqual(a, b)

    def test_different_bots_get_different_keys(self):
        a = main.prompt_cache_key(msgs("hi", system="# Kayla (Web Designer) ..."))
        b = main.prompt_cache_key(msgs("hi", system="# Seo Bot ..."))
        self.assertNotEqual(a, b)

    def test_developer_role_and_content_parts(self):
        dev = [{"role": "developer", "content": self.SOUL}, {"role": "user", "content": "hi"}]
        parts = [{"role": "system", "content": [{"type": "text", "text": self.SOUL}]}, {"role": "user", "content": "hi"}]
        self.assertEqual(main.prompt_cache_key(dev), main.prompt_cache_key(msgs("hi", system=self.SOUL)))
        self.assertEqual(main.prompt_cache_key(parts), main.prompt_cache_key(dev))

    def test_no_system_prompt_means_no_key(self):
        self.assertIsNone(main.prompt_cache_key([{"role": "user", "content": "hi"}]))
        self.assertIsNone(main.prompt_cache_key(msgs("hi", system="   ")))
        body = {"model": "chat", "messages": [{"role": "user", "content": "hi"}]}
        self.assertIsNone(main.apply_prompt_cache_key(body))
        self.assertNotIn("prompt_cache_key", body)

    def test_apply_adds_key_and_keeps_a_client_key(self):
        body = {"model": "chat", "messages": msgs("hi", system=self.SOUL)}
        key = main.apply_prompt_cache_key(body)
        self.assertEqual(body["prompt_cache_key"], key)
        mine = {"model": "chat", "prompt_cache_key": "client-key", "messages": msgs("hi", system=self.SOUL)}
        self.assertEqual(main.apply_prompt_cache_key(mine), "client-key")
        self.assertEqual(mine["prompt_cache_key"], "client-key")

    def test_can_be_switched_off(self):
        body = {"model": "chat", "messages": msgs("hi", system=self.SOUL)}
        old = main.PROMPT_CACHE_KEY
        main.PROMPT_CACHE_KEY = False
        try:
            self.assertIsNone(main.apply_prompt_cache_key(body))
            self.assertNotIn("prompt_cache_key", body)
        finally:
            main.PROMPT_CACHE_KEY = old

    def test_other_body_fields_are_untouched(self):
        tools = [{"type": "function", "function": {"name": "terminal"}}]
        body = {"model": "chat", "stream": True, "tools": tools, "messages": msgs("hi", system=self.SOUL)}
        before = {k: v for k, v in body.items()}
        main.apply_prompt_cache_key(body)
        body.pop("prompt_cache_key")
        self.assertEqual(body, before)


def _nexus_list():
    chat = {"id": "chat", "object": "model", "owned_by": "combo", "context_length": 1000000,
            "capabilities": {"tools": True, "contextWindow": 1000000}}
    return {"object": "list", "data": [
        {"id": "ag/gemini-4-carbon", "object": "model", "owned_by": "ag", "context_length": 1000000},
        chat,
        {"id": "CLD/some-model", "object": "model", "owned_by": "CLD", "context_length": 128000},
        {"id": "routine", "object": "model", "owned_by": "combo", "context_length": 1000000},
    ]}


class NexusResp:
    def __init__(self, payload, status=200):
        self.content = payload if isinstance(payload, bytes) else __import__("json").dumps(payload).encode()
        self.status_code, self.headers = status, {"content-type": "application/json", "content-length": "1"}


class NexusHttp:
    def __init__(self, result): self.result, self.calls = result, 0
    async def get(self, url, headers=None):
        self.calls += 1
        if isinstance(self.result, Exception): raise self.result
        return self.result


class ModelsList(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        main.models_cache.update(entry=None, at=0.0); main.stats.clear()
        self.saved = (main.MODELS_SLIM, main.MODELS_EXTRA, main.AUTO_CONTEXT_LENGTH, getattr(main, "http", None))
        main.MODELS_SLIM, main.MODELS_EXTRA, main.AUTO_CONTEXT_LENGTH = True, [], 200000

    def tearDown(self):
        main.MODELS_SLIM, main.MODELS_EXTRA, main.AUTO_CONTEXT_LENGTH, main.http = self.saved

    def ids(self, out): return [m["id"] for m in out["data"]]

    def test_keeps_combos_and_adds_auto(self):
        out = main.slim_models(_nexus_list())
        self.assertEqual(self.ids(out), ["auto", "chat", "routine"])
        self.assertEqual(out["object"], "list")

    def test_auto_carries_the_configured_context_length(self):
        auto = main.slim_models(_nexus_list())["data"][0]
        self.assertEqual((auto["owned_by"], auto["context_length"]), ("routellm", 200000))
        self.assertEqual(auto["capabilities"]["contextWindow"], 200000)
        self.assertTrue(auto["capabilities"]["tools"])

    def test_original_entries_are_not_modified(self):
        src = _nexus_list(); main.slim_models(src)
        self.assertEqual(src["data"][1]["context_length"], 1000000)
        self.assertEqual(src["data"][1]["capabilities"]["contextWindow"], 1000000)

    def test_extra_ids_are_kept(self):
        main.MODELS_EXTRA = ["ag/gemini-4-carbon"]
        self.assertEqual(self.ids(main.slim_models(_nexus_list())), ["auto", "ag/gemini-4-carbon", "chat", "routine"])

    def test_no_combos_leaves_the_list_untouched(self):
        src = {"object": "list", "data": [{"id": "x", "owned_by": "CLD"}]}
        self.assertEqual(main.slim_models(src), src)

    def test_unexpected_shapes_pass_through(self):
        for src in ({"error": "nope"}, {"data": "x"}, [], {"data": [1, None]}):
            self.assertEqual(main.slim_models(src), src)

    def test_auto_is_not_duplicated(self):
        src = _nexus_list(); src["data"].append({"id": "auto", "owned_by": "combo", "context_length": 5})
        out = main.slim_models(src)
        self.assertEqual(self.ids(out).count("auto"), 1)

    async def test_refresh_stores_the_slim_copy(self):
        main.http = NexusHttp(NexusResp(_nexus_list()))
        self.assertTrue(await main.refresh_models())
        body = __import__("json").loads(main.models_cache["entry"][0])
        self.assertEqual(self.ids(body), ["auto", "chat", "routine"])
        self.assertNotIn("content-length", main.models_cache["entry"][2])

    async def test_slim_off_stores_the_full_list(self):
        main.MODELS_SLIM = False
        main.http = NexusHttp(NexusResp(_nexus_list()))
        await main.refresh_models()
        self.assertEqual(len(__import__("json").loads(main.models_cache["entry"][0])["data"]), 4)

    async def test_failed_refresh_keeps_the_last_good_copy(self):
        main.http = NexusHttp(NexusResp(_nexus_list())); await main.refresh_models()
        good = main.models_cache["entry"]
        import httpx
        for bad in (httpx.ConnectError("down"), NexusResp({"error": "x"}, 500)):
            main.http = NexusHttp(bad)
            self.assertFalse(await main.refresh_models())
            self.assertIs(main.models_cache["entry"], good)
        self.assertEqual(main.stats["models_stale"], 2)

    async def test_request_is_served_from_cache_without_calling_nexus(self):
        main.http = NexusHttp(NexusResp(_nexus_list())); await main.refresh_models()
        main.http.calls = 0
        resp = await main.list_models()
        self.assertEqual(main.http.calls, 0)
        self.assertEqual(self.ids(__import__("json").loads(resp.body)), ["auto", "chat", "routine"])

    async def test_cold_start_with_nexus_down_still_lists_the_tiers(self):
        import httpx
        main.http = NexusHttp(httpx.ConnectError("down"))
        resp = await main.list_models()
        self.assertEqual(resp.status_code, 200)
        self.assertEqual(self.ids(__import__("json").loads(resp.body)), ["auto", "routine", "chat", "think"])

    async def test_cold_start_with_nexus_down_and_slim_off_is_a_502(self):
        import httpx
        main.MODELS_SLIM = False
        main.http = NexusHttp(httpx.ConnectError("down"))
        self.assertEqual((await main.list_models()).status_code, 502)

    async def test_explicit_reasoning_effort_routes_without_classifier(self):
        msgs = [{"role": "user", "content": "Execute the remaining 25 staging checklist items and audit every page"}]
        d_low = await main.route_request(msgs, reasoning_effort="low")
        self.assertEqual(d_low["tier"], "chat")
        self.assertEqual(d_low["src"], "rule")
        self.assertEqual(d_low["reason"], "effort_low")

        d_min = await main.route_request(msgs, reasoning_effort="minimal")
        self.assertEqual(d_min["tier"], "routine")
        self.assertEqual(d_min["reason"], "effort_minimal")

        d_high = await main.route_request([{"role": "user", "content": "ok"}], reasoning_effort="high")
        self.assertEqual(d_high["tier"], "think")
        self.assertEqual(d_high["reason"], "effort_high")

        self.assertEqual(main.request_reasoning_effort({"reasoning_effort": "low"}), "low")
        self.assertEqual(main.request_reasoning_effort({"reasoning": {"effort": "high"}}), "high")


class OpenObjects(unittest.TestCase):
    def tool(self, **props):
        return {"type": "function", "function": {"name": "t", "parameters": {"type": "object", "properties": props, "required": []}}}

    def relaxed(self, tool):
        import copy
        body = {"tools": [copy.deepcopy(tool)]}
        count = main.relax_open_tools(body)
        self.assertEqual(count, int(body["tools"][0] != tool))
        return body["tools"][0]["function"].get("strict")

    def test_an_open_argument_is_not_strict(self):
        sent = {"type": "object", "properties": {}, "required": []}  # as Hermes sends metadata
        for schema in (sent, {"type": "object"}, {"type": ["object", "null"], "properties": {}},
                       {"type": "object", "additionalProperties": {"type": "string"}},
                       {"type": "array", "items": sent}, {"anyOf": [sent, {"type": "null"}]},
                       {"type": "object", "properties": {"inner": sent}}):
            self.assertIs(self.relaxed(self.tool(summary={"type": "string"}, metadata=schema)), False, schema)

    def test_other_tools_are_untouched(self):
        for tool in (self.tool(), self.tool(a={"type": "string"}, b={"type": "array", "items": {"type": "string"}}),
                     self.tool(a={"type": "object", "properties": {"x": {"type": "string"}}}),
                     self.tool(a={"type": "object", "properties": {}, "additionalProperties": False}),
                     self.tool(properties={"type": "string"}, type={"type": "string"}),
                     {"type": "function", "function": {"name": "terminal"}}):
            self.assertIsNone(self.relaxed(tool), tool)

    def test_the_client_choice_wins_and_odd_bodies_pass(self):
        tool = self.tool(metadata={"type": "object"})
        tool["function"]["strict"] = True
        self.assertIs(self.relaxed(tool), True)
        for body in ({}, {"tools": None}, {"tools": ["x", {}, {"function": None}, {"function": {"parameters": "x"}}]}):
            self.assertEqual(main.relax_open_tools(body), 0)


class WorkerTier(unittest.TestCase):
    def msgs(self, goal):
        return [{"role": "system", "content": "You are a subagent."}, {"role": "user", "content": goal}]

    def test_code_tag_picks_worker_code(self):
        self.assertEqual(main.worker_tier(self.msgs("[tier: code] Fix the PHP fatal in single-solution.php")), "worker-code")
        self.assertEqual(main.worker_tier(self.msgs("  [Tier:CODE]\nEdit header.php")), "worker-code")

    def test_tag_on_a_later_line_near_the_start(self):
        self.assertEqual(main.worker_tier(self.msgs("Goal for this step\n[tier: code] edit the template")), "worker-code")

    def test_no_or_unknown_tag_keeps_worker(self):
        self.assertIsNone(main.worker_tier(self.msgs("Crawl the 12 service pages and list broken links")))
        self.assertIsNone(main.worker_tier(self.msgs("[tier: lite] fetch the sitemap")))
        self.assertIsNone(main.worker_tier(self.msgs("Mention of [tier: code] mid-sentence is not a tag")))

    def test_tag_far_down_is_ignored(self):
        self.assertIsNone(main.worker_tier(self.msgs("x" * 600 + "\n[tier: code] late")))

    def test_multimodal_goal(self):
        goal = [{"type": "text", "text": "[tier: code] fix the CSS in this screenshot"}, {"type": "image_url", "image_url": {"url": "data:,"}}]
        self.assertEqual(main.worker_tier(self.msgs(goal)), "worker-code")

    def test_hermes_v1_context_then_task(self):
        ctx = "CONTEXT:\n" + ("Read /opt/data/artifacts/x.md and the brief. " * 30) + "\n\nTASK:\n"
        self.assertEqual(main.worker_tier(self.msgs(ctx + "[tier: code] Fix the PHP fatal in header.php")), "worker-code")
        self.assertIsNone(main.worker_tier(self.msgs(ctx + "Crawl the service pages and list broken links")))
        self.assertIsNone(main.worker_tier(self.msgs("CONTEXT:\n[tier: code] in the context only\n\nTASK:\nCheck the footer")))

    def test_only_first_user_message_counts(self):
        m = self.msgs("Check the footer") + [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "[tier: code] x"}]
        self.assertIsNone(main.worker_tier(m))
