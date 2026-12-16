# Prompt caching implementation plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** An opt-in `Agent::with_prompt_cache(PromptCache)` that places up to 4 cache breakpoints on every model call of a run, so Anthropic (and explicit-cache OpenAI models) reuse the prompt prefix across iterations and runs.

**Architecture:** `agentai` converts its messages to genai as today, then marks the genai `ChatRequest` right before each call: a static-prefix marker (system message for Anthropic, else the last tool), up to two markers on finished-turn boundaries, and one on the last message. Markers never touch the caller's `Message`/`Tool` values. The adapter is resolved once per run with the genai client, so custom resolvers set via `Agent::from_client` are respected.

**Tech Stack:** Rust, genai 0.7.7 (crates.io), no new dependencies.

**Spec:** `docs/superpowers/specs/2026-12-15-prompt-cache-design.md`

## Global Constraints

- Work on branch `feat/prompt-cache` (already created from `bdf1e4b`, design doc committed as `0fca3e7`).
- Public types are our own, no genai types in the public API; `#[non_exhaustive]`; setters are `with_*`, getters bare names (CLAUDE.md).
- Keep the core runtime-neutral: no tokio, no new dependencies.
- CI gates: `cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test`. Offline tests: `cargo test -p agentai --lib`.
- Test rule from CLAUDE.md: write a test only when a plausible change to our code would make it fail. No tests of genai's own behaviour, no constant-value tests.
- Commits: `<type>(<scope>): <message>` (CONTRIBUTING.md), every commit message ends with `Co-Authored-By: OpenCode <noreply@opencode.ai>`.
- All new public items live in `crates/agentai/src/agent/cache.rs` and are re-exported at the crate root (lib.rs already has `pub use agent::*`).
- Anthropic quirk that the design leans on: `ChatRequest::with_system` cannot carry a marker in genai 0.7.7, so for Anthropic the system prompt is sent as a `system`-role `ChatMessage` with `MessageOptions::cache_control` (genai hoists it into the `system` array with `cache_control` on the block).
- TTL mapping: `CacheTtl::FiveMinutes` → `genai::chat::CacheControl::Ephemeral`, `CacheTtl::OneHour` → `genai::chat::CacheControl::Ephemeral1h`.

## Review Focus

The failure modes most likely to bite a user, each with the test that pins it:

1. **A request would get more than 4 markers** (Anthropic answers 400 when a request exceeds 4 breakpoints). Pinned by `at_most_four_breakpoints` in Task 1.
2. **The user sets both `PromptCache` and their own top-level `cache_control` through `with_extra_body`** — 4 explicit plus the automatic one exceeds the limit. Cannot be prevented in code without parsing `extra_body`; pinned by the rustdoc warning in Task 1 and documented in Task 4.
3. **The last part of the last message cannot carry a marker** (reasoning / thought-signature block — Anthropic rejects `cache_control` on a thinking block). Pinned by `breakpoints_skip_messages_ending_in_reasoning` in Task 1.
4. **A custom resolver or `from_client` routes a `claude-*` model to a non-Anthropic API or vice versa** — markers must follow the resolved adapter, not the model name. Pinned by the Anthropic-kind mock client tests in Task 2 (the existing `MockLlm::anthropic_agent` builds the client with an explicit `AdapterKind::Anthropic`).
5. **The user overrides `chat_options` per run** — caching must survive, because it is a separate setting from `ChatOptions`. Pinned by `per_run_prompt_cache_overrides_the_agent_and_survives_chat_options` in Task 3.

---

### Task 1: `PromptCache` types and breakpoint placement

**Files:**
- Create: `crates/agentai/src/agent/cache.rs` (types, placement function, unit tests at the bottom in `mod tests`)
- Modify: `crates/agentai/src/agent/mod.rs` (declare the module and re-export: add `pub mod cache;` is NOT used — add `mod cache;` plus `pub use cache::{CacheTtl, PromptCache};` next to the other module declarations in `agent/mod.rs`)

**Interfaces:**
- Consumes: genai 0.7.7 `chat::{ChatRequest, ChatMessage, MessageContent, ContentPart, CacheControl}`, `chat_message::with_options`, `Tool::with_cache_control` (genai's, not ours).
- Produces (used by Task 2):
  ```rust
  // crates/agentai/src/agent/cache.rs, public via agent/mod.rs
  #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
  #[non_exhaustive]
  pub struct PromptCache { pub ttl: CacheTtl }
  impl PromptCache { pub fn with_ttl(self, ttl: CacheTtl) -> Self }

  #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
  #[non_exhaustive]
  pub enum CacheTtl { #[default] FiveMinutes, OneHour }

  // crate-private, used from agent/core.rs
  pub(super) fn apply_cache_breakpoints(
      chat_req: &mut ChatRequest,
      system: &str,          // the agent's system prompt, may be empty
      cache: &PromptCache,
      is_anthropic: bool,
  )
  pub(super) fn to_genai_cache_control(ttl: CacheTtl) -> genai::chat::CacheControl
  ```

- [ ] **Step 1: Write the failing tests** in `cache.rs` `mod tests`. Build `ChatRequest`s directly; after calling `apply_cache_breakpoints`, assert on `chat_req.messages` (each `ChatMessage` has `role`, `content` and `options.cache_control`) and `chat_req.tools` / `chat_req.system`. The helper `fn marked(chat_req: &ChatRequest) -> Vec<usize>` returns the indexes of messages whose `options.cache_control` is `Some`. Tests, each with the assertions that matter:

  - `static_prefix_marks_the_system_message_when_anthropic`: request with empty system, tools `[Tool::new("a")]`, `is_anthropic = true`, system `"You are helpful"`. Expect: `chat_req.system` is `None`; `messages[0].role == ChatRole::System`, its text is `"You are helpful"` and `options.cache_control == Some(CacheControl::Ephemeral)`; no tool carries a marker.
  - `static_prefix_marks_the_last_tool_without_a_system_prompt`: system `""`, tools `[a, b]`, `is_anthropic = true`. Expect: tool `b` has `cache_control == Some(Ephemeral)`, tool `a` none, no system message added.
  - `static_prefix_is_untouched_for_other_adapters`: system `"S"`, tools `[a]`, `is_anthropic = false`, messages empty. Expect: `chat_req.system == Some("S")`, no tool marker, no message added. (The system stays on the request through `with_system`; `apply_cache_breakpoints` itself must call `chat_req.with_system` when `!system.is_empty()` and `!is_anthropic`.)
  - `breakpoints_land_on_the_last_three_boundaries_and_the_last_message`: messages `[assistant-no-tools A, user U1, assistant-with-tool B, tool-result U2, assistant-no-tools C, user U3]` (boundaries A and C; `ChatMessage::assistant_tool_calls` style for B), plus a tool call in the loop sense — simpler: use `ChatMessage::assistant` for text-only and for the tool-call message build it with `ContentPart::ToolCall(genai::chat::ToolCall::new("id1", "tool"))`. Expect: `marked` == the indexes of C, the last message (U3) and none for A/B; with three boundaries `[A, B2, C]` and more messages, exactly the last two boundaries plus the last message are marked.
  - `breakpoints_merge_when_the_last_message_is_a_boundary`: messages `[assistant-text]` only. Expect exactly one marked message (the single message is boundary and last message at once).
  - `breakpoints_skip_messages_ending_in_reasoning`: messages `[assistant-text, assistant ending with ContentPart::ReasoningContent("r")]` as the last message. Expect: the reasoning-ending message is NOT marked; the earlier assistant-text (a boundary) is marked instead.
  - `at_most_four_breakpoints`: a conversation with 6 finished turns and a user message. Expect: total markers (system message + tools + messages) == 4.
  - `to_genai_cache_control_maps_the_ttls`: `FiveMinutes → CacheControl::Ephemeral`, `OneHour → CacheControl::Ephemeral1h`.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test -p agentai --lib agent::cache`
Expected: FAIL to compile (`cache.rs` does not exist / function not defined).

- [ ] **Step 3: Implement the types and `apply_cache_breakpoints`** in `cache.rs`. Rules, in order, exactly:

  1. Static prefix. If `is_anthropic && !system.is_empty()`: do NOT touch `chat_req.system`; insert at position 0 of `chat_req.messages` a `ChatMessage::system(MessageContent::from_parts(vec![ContentPart::Text(system.to_string())]))` with `with_options(to_genai_cache_control(cache.ttl))`. Else: if `!system.is_empty()` call `chat_req.with_system(system.to_string())`; if `system.is_empty()` and `chat_req.tools` is non-empty, set `cache_control` on the LAST tool via genai's `Tool::with_cache_control`. For `!is_anthropic` never mark tools when a system prompt exists (OpenAI ignores tool markers anyway).
  2. Message markers. Collect candidate message indexes: the LAST message, the LAST boundary (last assistant message with no `ContentPart::ToolCall` in its content), the SECOND-TO-LAST boundary. A candidate is skipped when its last content part is not `Text` or `Binary` (genai `ContentPart::ReasoningContent`, `ThoughtSignature`, `Custom` are skipped); when skipped, fall back to the nearest earlier candidate message that can carry a marker (for the last-message slot: walk backwards). De-duplicate indexes. Mark each kept message with `with_options(to_genai_cache_control(cache.ttl))` — `ChatMessage` is cloned in place via the owned vec.
  3. Never mark the same message twice; never exceed 4 markers total; never panic on empty history (with no messages and no tools the function is a no-op apart from step 1).

  Rustdoc on `PromptCache`: what it does, that caching is off unless set, that providers other than Anthropic (and OpenAI gpt-5.6+ models) ignore it, the Anthropic minimum prompt size (512–4096 tokens by model, caching silently skipped below), and the warning: "Do not set `cache_control` yourself through [`ChatOptions::with_extra_body`](crate::ChatOptions::with_extra_body): the combination exceeds Anthropic's four-breakpoint limit and the request fails." Rustdoc on `CacheTtl`: 5m refreshes for free on every hit on Anthropic; 1h costs 2x the base input price to write (vs 1.25x for 5m).

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cargo test -p agentai --lib agent::cache`
Expected: PASS, all tests from Step 1 green.

- [ ] **Step 5: Check formatting and lints, then commit**

```bash
cargo fmt && cargo clippy -p agentai --lib -- -D warnings
git add crates/agentai/src/agent/cache.rs crates/agentai/src/agent/mod.rs
git commit -m "feat(agent): prompt cache types and breakpoint placement

Co-Authored-By: OpenCode <noreply@opencode.ai>" -- crates/agentai/src/agent/cache.rs crates/agentai/src/agent/mod.rs
```

---

### Task 2: Wire the setting through Agent, RunOptions and the run loop

**Files:**
- Modify: `crates/agentai/src/agent/mod.rs` (`Agent` struct field + `with_prompt_cache`)
- Modify: `crates/agentai/src/agent/request.rs` (`RunOptions` field + setter + `merge`, `AgentRequest::with_prompt_cache`, `resolve`)
- Modify: `crates/agentai/src/agent/core.rs` (`ResolvedRun` field, adapter resolution, call the placement function)
- Test: `crates/agentai/src/agent/tests.rs` (new mock reply helper + 4 tests)

**Interfaces:**
- Consumes from Task 1: `PromptCache`, `CacheTtl`, `apply_cache_breakpoints(&mut ChatRequest, &str, &PromptCache, bool)`.
- Produces (used by Task 3): the working end-to-end wiring; `MockLlm::anthropic_agent()` (existing) and the new `anthropic_text_reply` helper in `tests.rs`.

- [ ] **Step 1: Write the failing tests** in `agent/tests.rs`. Add the helper first:

  ```rust
  fn anthropic_text_reply(text: &str) -> (u16, String) {
      let body = json!({
          "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
          "content": [{ "type": "text", "text": text }],
          "stop_reason": "end_turn",
          "usage": { "input_tokens": 1, "output_tokens": 1 }
      });
      (200, body.to_string())
  }
  ```

  Tests (each builds `let llm = MockLlm::start(vec![anthropic_text_reply("ok")]).await;` unless noted; parse `llm.requests()[0]` with `serde_json::from_str` and assert on the `Value`):

  - `prompt_cache_marks_the_system_and_the_last_message_for_anthropic`: `llm.anthropic_agent()` gets `.with_prompt_cache(PromptCache::default())`; run `"hi"` to completion. Assert: `body["system"]` is an array, `body["system"][0]["cache_control"] == json!({"type": "ephemeral"})`; the last content block of the last message has `cache_control == json!({"type": "ephemeral"})`; the string `"ttl"` does not appear in the body.
  - `one_hour_ttl_sets_the_one_hour_breakpoint`: same with `PromptCache::default().with_ttl(CacheTtl::OneHour)`. Assert: `body["system"][0]["cache_control"] == json!({"type": "ephemeral", "ttl": "1h"})`.
  - `no_prompt_cache_sends_no_cache_control`: plain `llm.anthropic_agent()`, run `"hi"`. Assert: `"cache_control"` does not appear in the body, and `body["system"]` is a plain string (`"system"`).
  - `prompt_cache_does_not_change_openai_requests`: `MockLlm::start(vec![text_reply("ok")])`, `llm.agent()` (OpenAI kind) with `.with_prompt_cache(PromptCache::default())`, run `"hi"`. Assert: the run succeeds and the recorded body contains no `"cache_control"` and no `"prompt_cache_options"` key (the model `"m"` needs no explicit caching; markers are ignored).

  Also in `request.rs` scope, the compile-level checks are covered by these tests calling `with_prompt_cache` on both `Agent` and the request builder.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test -p agentai --lib agent::tests::prompt_cache agent::tests::one_hour_ttl agent::tests::no_prompt_cache agent::tests::prompt_cache_does_not_change_openai`
Expected: FAIL to compile (`with_prompt_cache` does not exist).

- [ ] **Step 3: Implement the wiring**

  - `agent/mod.rs`: add field `prompt_cache: Option<PromptCache>` to `Agent` (next to `chat_options`, after `history_processors`), initialize `None` in `from_parts`, add setter:
    ```rust
    /// Turns prompt caching on for every run of this agent, unless the run replaces it with
    /// [`AgentRequest::with_prompt_cache`]. Off by default. See [`PromptCache`].
    pub fn with_prompt_cache(mut self, prompt_cache: PromptCache) -> Self
    ```
  - `agent/request.rs`: `RunOptions` gets field `pub prompt_cache: Option<PromptCache>` (after `chat_options`), setter `with_prompt_cache(mut self, prompt_cache: PromptCache) -> Self`, and `merge` gains `prompt_cache: other.prompt_cache.or(self.prompt_cache)`. `AgentRequest::with_prompt_cache` delegates to `self.options.prompt_cache`. In `resolve`, `ResolvedRun` gets `prompt_cache: options.prompt_cache.or(agent.prompt_cache)`.
  - `agent/core.rs`: `ResolvedRun` gets field `pub(super) prompt_cache: Option<super::cache::PromptCache>`. Before the iteration loop (where `genai_history` is computed), resolve the adapter once:
    ```rust
    let is_anthropic = run
        .client
        .resolve_service_target(run.model.clone())
        .await
        .map(|target| target.model.adapter_kind == genai::adapter::AdapterKind::Anthropic)
        .unwrap_or(false);
    ```
    In the loop, replace the current `if !run.system.is_empty() { chat_req = chat_req.with_system(...) }` with:
    ```rust
    match &run.prompt_cache {
        Some(cache) => super::cache::apply_cache_breakpoints(&mut chat_req, &run.system, cache, is_anthropic),
        None => {
            if !run.system.is_empty() {
                chat_req = chat_req.with_system(run.system.clone());
            }
        }
    }
    ```
    (Note: the current code builds `chat_req` before tools are added; keep the existing order — messages, then system/cache, then tools — but `apply_cache_breakpoints` needs the tools to mark the last tool, so move the tool-definitions block BEFORE the cache/system block. Tool definitions currently use `?` inside the stream; keep that.)

- [ ] **Step 4: Run the tests to verify they pass**

Run: `cargo test -p agentai --lib`
Expected: PASS (new tests plus everything existing).

- [ ] **Step 5: Check formatting and lints, then commit**

```bash
cargo fmt && cargo clippy -p agentai --lib -- -D warnings
git add crates/agentai/src/agent/mod.rs crates/agentai/src/agent/request.rs crates/agentai/src/agent/core.rs crates/agentai/src/agent/tests.rs
git commit -m "feat(agent): opt-in prompt caching for runs

Co-Authored-By: OpenCode <noreply@opencode.ai>" -- crates/agentai/src/agent/mod.rs crates/agentai/src/agent/request.rs crates/agentai/src/agent/core.rs crates/agentai/src/agent/tests.rs
```

---

### Task 3: Loop-level tests — iterations, per-run override, pruning

**Files:**
- Test: `crates/agentai/src/agent/tests.rs`

**Interfaces:**
- Consumes: everything from Tasks 1–2; `HistoryPruning` (already exported from `agentai`); `MockLlm` helpers.

- [ ] **Step 1: Write the failing tests**

  - `prompt_cache_marks_every_iteration_of_a_tool_loop`: OpenAI mock with `[tool_call_reply(), text_reply("done")]`, agent with toolbox `echo` (reuse the existing simple toolbox pattern from `tests.rs`), `.with_prompt_cache(PromptCache::default())`, `.with_toolbox(...)`. Run to completion. Assert: BOTH recorded bodies contain `cache_control` (the static prefix marker on the last message of iteration 2's request differs but is present in each), and no body has more than 4 `"cache_control"` occurrences.
  - `per_run_prompt_cache_overrides_the_agent_and_survives_chat_options`: agent WITHOUT `with_prompt_cache`; request gets `.with_prompt_cache(PromptCache::default())` and `.with_chat_options(ChatOptions::default().with_temperature(0.5))`. Run against `anthropic_agent`. Assert: body has `cache_control` and `"temperature": 0.5` is sent (check `body["temperature"]`), proving the two settings are independent.
  - `streamed_run_marks_every_call`: streaming run (`run_stream`) with two responses `[tool_call_reply(), anthropic_streamed... ]` — use the OpenAI mock with `text_reply` SSE-style replies already supported by `MockLlm` (responses starting with `data:`); assert the final request bodies contain `cache_control` like the non-streaming test.
  - `pruning_keeps_the_previous_request_prefix_sent_unchanged` (unit-style, in `agent/cache.rs` `mod tests` or `tests.rs`): build the genai messages for a two-turn conversation with a media part in the first turn (`Message::from` with `Part::Media`) plus a finished assistant answer; call `agentai_core::history::HistoryPruning::default().with_media(true).prune(&messages)`; assert: the pruned conversation still contains the first user turn's text unchanged up to the media (the media part is replaced), and `apply_cache_breakpoints` on the pruned messages marks the boundary of the finished turn while the marker's text content up to that boundary matches what the unpruned request would have marked. Concretely: assert the marked boundary message exists in both requests and its text is equal between them.

- [ ] **Step 2: Run the tests to verify they fail**

Run: `cargo test -p agentai --lib agent::tests::prompt_cache_marks_every_iteration agent::tests::per_run_prompt_cache agent::tests::streamed_run_marks agent::cache::tests::pruning`
Expected: some fail or do not compile (`pruning` test needs the new helper arrangement); iterate until they fail for the right reason (missing assertions on current behaviour), then make them pass by adjusting only test expectations if the behaviour is already correct — the wiring from Tasks 1–2 should make all four pass; if any fails, fix the cause in Tasks 1–2 code.

- [ ] **Step 3: Verify the whole offline suite, formatting and lints**

Run: `cargo fmt && cargo clippy -p agentai --lib -- -D warnings && cargo test -p agentai --lib`
Expected: all PASS.

- [ ] **Step 4: Commit**

```bash
git add crates/agentai/src/agent/tests.rs crates/agentai/src/agent/cache.rs
git commit -m "test(agent): prompt cache across iterations, overrides and pruning

Co-Authored-By: OpenCode <noreply@opencode.ai>" -- crates/agentai/src/agent/tests.rs crates/agentai/src/agent/cache.rs
```

---

### Task 4: Documentation

**Files:**
- Modify: `CLAUDE.md` (Agent paragraph in Architecture; Runs paragraph)
- Modify: `llms.txt`
- Modify: `llms-full.txt`
- Verify only: `crates/agentai/src/lib.rs` (no "What's New" entry — release-plz generates it; do not add one)

**Interfaces:**
- Consumes: the shipped API from Tasks 1–3.

- [ ] **Step 1: Update `CLAUDE.md`** — in the **Agent** paragraph of Architecture, after the `with_history_processor` sentence, add: prompt caching is opt-in with `Agent::with_prompt_cache(PromptCache)` (`with_ttl(CacheTtl::OneHour)` for 1h); the breakpoints are placed by `agent/cache.rs` on every model call (system message for Anthropic or the last tool, the last two finished-turn boundaries, the last message; at most four), the adapter is resolved per run with `resolve_service_target`, and the caller's history never carries markers. In the **Runs** paragraph, mention `RunOptions::with_prompt_cache` / `AgentRequest::with_prompt_cache`.

- [ ] **Step 2: Update `llms.txt` and `llms-full.txt`** — add `PromptCache` and `CacheTtl` with the user-facing behaviour: off by default; opt-in per agent or per run; Anthropic 5m/1h TTLs; other providers ignore it; four-breakpoint limit and the `extra_body` warning; caching survives `HistoryPruning` across runs. Follow the existing style and the version each file names (bump the named version only if the release tooling requires it — check how previous entries name versions and match; if versions are named per release, do not bump, the feature lands with the next release).

- [ ] **Step 3: Verify docs compile and everything is green**

Run: `cargo doc -p agentai --no-deps` and `cargo fmt --check && cargo clippy -p agentai --lib -- -D warnings && cargo test -p agentai --lib`
Expected: no warnings, all PASS.

- [ ] **Step 4: Commit**

```bash
git add CLAUDE.md llms.txt llms-full.txt
git commit -m "docs: opt-in prompt caching

Co-Authored-By: OpenCode <noreply@opencode.ai>" -- CLAUDE.md llms.txt llms-full.txt
```
