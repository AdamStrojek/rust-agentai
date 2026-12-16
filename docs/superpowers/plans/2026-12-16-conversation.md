# Conversation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a storable `Conversation` whose stale Claude thinking is left out of requests automatically, can be checked in advance, and which can keep a run the user stopped.

**Architecture:** Every answer with signed thinking from a Claude model gets a `ThinkingStamp` in its `Message`: a hash of what was sent before it, and a hash of the thinking before it. Before each call to such a model, `agent/thinking.rs` recomputes the hashes over the outgoing messages and removes thinking that no longer matches. `Conversation`, `check_conversation` and `RunProgress` are thin layers over that.

**Tech Stack:** Rust 2024 (MSRV 1.88), genai 0.7, `sha2` 0.11, serde_json, async-stream.

**Spec:** `docs/superpowers/specs/2026-12-16-conversation-design.md`

## Global Constraints

- The stored history is never changed by a run; only the request is.
- Models that are not checked take the same path as today: nothing hashed, removed or stamped.
- Checked models: genai adapter `Anthropic`; adapter `Vertex` or one whose `as_str()` starts with `Bedrock`, when the model name contains `claude`.
- "Thinking" is `Part::Reasoning`, `Part::ReasoningSignature`, tool call signatures, and `Part::ProviderData` whose `data.type` is `thinking` or `redacted_thinking`. Other provider data is content.
- No genai type in the public API. Setters are `with_*`, getters are bare names. Public types are `#[non_exhaustive]`.
- The core stays runtime-neutral: no tokio, clock or randomness. `cargo tree -i aws-lc-rs` must find nothing.
- Tests only for our own logic and wire format (see "Tests" in `CLAUDE.md`).
- Commits: `<type>(<scope>): <message>`, ending with `Co-Authored-By: OpenCode <noreply@opencode.ai>`.
- Every task ends with `cargo fmt --check`, `cargo clippy --all-targets -- -D warnings` and `cargo test -p agentai -p agentai-core --lib` passing. `test_get_location` and the MCP tests need network and `uvx`; report them if they fail for that reason.

## Review Focus

- **History stored in a database that reorders JSON keys (Postgres `jsonb`):** tool call arguments come back in another key order; the thinking must still be sent. (Task 2)
- **A conversation started on an OpenAI-compatible model and continued on Claude:** unsigned reasoning is left out, text and tool calls are sent. (Task 2)
- **Run stopped before the stream is read for the first time:** the prompt is kept. (Task 4)
- **Answer cut off by the token limit, or a lost connection:** progress keeps the text, no thinking, and no tool call without a result. (Task 4)
- **The stop arrives just after the run finished:** progress holds exactly the messages of the finished result. (Task 4)

## Files

| File | Responsibility |
|---|---|
| `crates/agentai-core/src/message.rs` | `ThinkingStamp`, `Message::thinking_stamp` |
| `crates/agentai-core/src/history.rs` | `without_reasoning` clears the stamp |
| `crates/agentai/src/agent/thinking.rs` (new, private) | hashing, filtering, which models are checked |
| `crates/agentai/src/agent/progress.rs` (new) | `RunProgress` |
| `crates/agentai/src/conversation.rs` (new) | `Conversation`, `ConversationCheck` |
| `crates/agentai/src/agent/{core,request,stream,mod}.rs` | wiring |
| `crates/agentai/src/agent/tests.rs` | wire tests on the mock server |

---

### Task 1: The stamp on `Message`

**Files:** Modify `crates/agentai-core/src/message.rs`, `crates/agentai-core/src/history.rs`, `crates/agentai/src/lib.rs` (re-export `ThinkingStamp`).

**Interfaces, produces:**

```rust
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct ThinkingStamp {
    pub prefix: String,
    /// `None` when no thinking was sent before this answer. Skipped in JSON when `None`.
    pub previous: Option<String>,
}
impl ThinkingStamp { pub fn new(prefix: impl Into<String>, previous: Option<String>) -> Self }

// Message: new field `pub(crate) thinking_stamp: Option<ThinkingStamp>`, serde default, skipped when None
impl Message {
    pub fn thinking_stamp(&self) -> Option<&ThinkingStamp>;
    pub fn with_thinking_stamp(self, stamp: Option<ThinkingStamp>) -> Self;
}
```

The doc comments say: the agent sets it, keep it as it is, and building a new `Message` from the parts of an old one loses it, so that thinking is not sent to Claude again.

- [ ] **Step 1: Write the tests.** In `message.rs`, add `.with_thinking_stamp(Some(ThinkingStamp::new("p", Some("t".into()))))` to the message in `messages_round_trip_through_json`. `json_format_is_stable` stays untouched and proves that a message without a stamp has the same JSON. In `history.rs`:

```rust
#[test]
fn without_reasoning_clears_the_stamp() {
    let message = Message::new(
        Role::Assistant,
        vec![Part::Reasoning("r".into()), Part::Text("a".into())],
    )
    .with_thinking_stamp(Some(ThinkingStamp::new("p", None)));
    assert_eq!(message.without_reasoning(), Message::assistant("a"));
}
```

- [ ] **Step 2:** Run `cargo test -p agentai-core --lib`. Expected: does not compile, `ThinkingStamp` not found.
- [ ] **Step 3:** Implement the interfaces above.
- [ ] **Step 4:** Run `cargo test -p agentai-core --lib`. Expected: PASS.
- [ ] **Step 5:** Commit: `feat(core): messages can carry a thinking stamp`.

### Task 2: Leave stale thinking out of requests

**Files:** Create `crates/agentai/src/agent/thinking.rs`. Modify `agent/core.rs`, `agent/mod.rs` (`mod thinking;`), `crates/agentai/Cargo.toml` (`sha2 = "0.11"`). Test in `thinking.rs` and `agent/tests.rs`.

**Interfaces:**
- Consumes: Task 1.
- Produces, all `pub(super)`:

```rust
/// Whether the provider ties this model's thinking to what came before it.
pub(super) fn is_checked(model: &genai::ModelIden) -> bool;

pub(super) struct Prepared {
    pub messages: Vec<Message>,
    /// For the answer to this request.
    pub stamp: ThinkingStamp,
    /// Assistant messages whose thinking is sent / left out.
    pub valid: usize,
    pub stale: usize,
}
pub(super) fn prepare(
    system: &str,
    tools: &[Tool],
    extra_body: Option<&Value>,
    messages: Vec<Message>,
) -> Prepared;

/// Sets `stamp` if the message has signed thinking, otherwise returns it unchanged.
pub(super) fn stamped(message: Message, stamp: ThinkingStamp) -> Message;

// in core.rs, used again by Task 3
pub(super) async fn process_history(
    processors: &[Arc<dyn HistoryProcessor>],
    messages: Vec<Message>,
) -> Result<Vec<Message>, AgentError>;
pub(super) async fn is_checked_model(client: &Client, model: &str) -> Result<bool, AgentError>;
```

**Algorithm of `prepare`:**

```text
const FORMAT_VERSION = "1"   // raise when convert.rs changes how existing messages are sent
hasher = Sha256; every value is fed as canonical JSON (object keys sorted at every level) + "\n"
feed FORMAT_VERSION
feed extra_body.system if present, else system
feed extra_body.tools  if present, else [{name, description, schema, strict}] in the given order
last = None                                   // hash of the last thinking kept
for message in messages:
    if message is Assistant and has thinking:
        prefix = hex(hasher.clone().finalize())
        keep = stamp exists and stamp.prefix == prefix
               and (last is None or stamp.previous == last)
        if keep: last = hex(sha256(canonical JSON of its thinking parts and tool call signatures)); valid += 1
        else:    remove its thinking, tool call signatures and stamp; stale += 1
    content = the message's role and its parts without thinking and tool call signatures
    if content has no parts: drop the message if its thinking was removed, and feed nothing
    else: feed content
stamp = ThinkingStamp { prefix: hex(hasher), previous: last }
```

Do not use `Message::without_reasoning` here: it also removes other provider data.

- [ ] **Step 1: Write the unit tests** in `thinking.rs`. Helper `answer(text, signature, stamp)` builds `[ReasoningSignature, Reasoning, Text]`.

```rust
#[test]
fn the_key_order_of_tool_arguments_does_not_matter() {
    // serde_json keeps insertion order in this build; a jsonb column does not
    let call = |args: &str| Message::new(Role::Assistant, vec![Part::ToolCall(
        ToolCall::new("1", "echo", serde_json::from_str(args).unwrap()))]);
    let stamp = |m| prepare("s", &[], None, vec![m]).stamp;
    assert_eq!(stamp(call(r#"{"a":1,"b":{"c":2,"d":3}}"#)), stamp(call(r#"{"b":{"d":3,"c":2},"a":1}"#)));
    assert_ne!(stamp(call(r#"{"a":1}"#)), stamp(call(r#"{"a":2}"#)));
}

#[test]
fn a_gap_in_the_thinking_drops_what_follows_it() {
    // Build q1, a1, q2, a2, q3, a3, each answer stamped by `prepare` over what came before it.
    // Then remove the thinking of a2, as a processor could.
    let out = prepare("s", &[], None, history);
    assert_eq!((out.valid, out.stale), (1, 1)); // a1 stays; a3 followed a2's thinking
}

#[test]
fn leaving_out_the_oldest_thinking_keeps_the_rest() {
    // Same history, the thinking of a1 removed
    assert_eq!((out.valid, out.stale), (2, 0));
}

#[test]
fn tools_and_system_from_extra_body_count() {
    let stamp = |body: Value| prepare("s", &[], Some(&body), vec![]).stamp;
    assert_ne!(stamp(json!({"system": "x"})), stamp(json!({"system": "y"})));
    assert_eq!(stamp(json!({"top_k": 1})), stamp(json!({"top_k": 2})));
}

#[test]
fn claude_is_checked_on_every_platform_and_gemini_is_not() {
    // Anthropic "m" => true, Vertex "claude-sonnet-5-5" => true, Vertex "gemini-3.8-flash" => false,
    // BedrockApi "us.anthropic.claude-opus-5-5" => true, OpenRouter "anthropic/claude-opus-5.5" => false
}
```

- [ ] **Step 2: Write the wire tests** in `agent/tests.rs`. Add `fn anthropic_reply(content: Value, stop_reason: &str) -> (u16, String)` (a non-streamed Messages API reply with `usage` of 1 input and 1 output token), `fn thinking(text: &str, signature: &str) -> Value`, and `fn sent_signatures(llm: &MockLlm, index: usize) -> Vec<String>`, which collects `signature` of every `thinking` block in the request's `messages`. Each test grows `history` with `extend(result.new_messages)`.

| Test | Assertion |
|---|---|
| `unchanged_agent_sends_the_thinking_back` (history saved to JSON and loaded between runs) | request 1 has `["sig-1"]` |
| `a_new_system_prompt_drops_only_the_older_thinking` (run 1 with `system`; runs 2 and 3 after `with_system("new")`) | request 1 `[]`, its assistant text is still `"Hello"`; request 2 `["sig-2"]` |
| `going_back_to_the_first_prompt_sends_its_thinking_again` (prompts A, B, A) | request 2 `["sig-1"]` |
| `new_tools_drop_the_thinking_but_not_the_tool_calls` (run 1 uses `EchoToolBox` with thinking before `tool_use`; run 2 uses a toolbox with another description) | last request: `[]`, still has the `tool_use` and its `tool_result` |
| `thinking_of_the_current_tool_loop_is_sent` (one run, thinking, `tool_use`, answer) | request 1 `["sig-1"]` |
| `a_processor_that_edits_an_old_message_drops_the_thinking_after_it` (three questions; in run 3 a closure rewrites the second question) | request 2 `["sig-1"]` |
| `thinking_without_a_stamp_is_not_sent_to_claude` (hand-built: `Reasoning` without a signature plus text, and signed thinking without a stamp) | request 0 `[]`, both texts are sent |
| `other_models_get_the_same_request_as_before` (OpenAI mock, history with reasoning, signature and a stamp) | request `messages` equal those for the same history without the stamp; `new_messages` have no stamp |

- [ ] **Step 3:** Run `cargo test -p agentai --lib agent`. Expected: does not compile, `thinking` is missing.
- [ ] **Step 4:** Implement `thinking.rs`, `process_history` (the existing processor loop, moved) and `is_checked_model` (`client.resolve_service_target(model)`, error as `AgentError::Llm`).
- [ ] **Step 5:** Wire into `run_loop`:
  - Resolve `is_checked_model` once before the loop.
  - Read the tool definitions before building the messages, because `prepare` needs them. Their error stays `AgentError::Tool { tool: "", .. }`.
  - Checked: history + new messages → `process_history` → `prepare` → `messages_into_genai`. After the step, `step.message = stamped(step.message, prepared.stamp)`, for streamed and awaited runs alike.
  - Not checked: today's code, including the history converted once when there are no processors.
  - On the first call of a run with `stale > 0`: `warn!("Thinking of {stale} answers is not sent: the system prompt, tools or earlier messages changed, or it has no stamp")`.
- [ ] **Step 6:** Run `cargo test -p agentai --lib agent`. Expected: PASS, including the existing `streamed_final_answer_keeps_its_signed_thinking`, unchanged.
- [ ] **Step 7:** Commit: `feat(agent): leave stale thinking out of requests to Claude`.

### Task 3: `Conversation` and the check

**Files:** Create `crates/agentai/src/conversation.rs`. Modify `lib.rs` (`mod conversation; pub use conversation::{Conversation, ConversationCheck};`), `agent/request.rs`, `agent/mod.rs`. Test in `agent/tests.rs`.

**Interfaces:**
- Consumes: `prepare`, `process_history`, `is_checked_model` (Task 2).
- Produces:

```rust
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Conversation {
    pub messages: Vec<Message>,
    #[serde(default)]
    pub usage: Usage,
}
impl From<Vec<Message>> for Conversation
impl Conversation { pub fn append<D>(&mut self, result: &AgentResult<D>) }

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ConversationCheck { pub valid: usize, pub stale: usize }
impl ConversationCheck { pub fn is_clean(&self) -> bool } // stale == 0

// AgentRequest: the same as with_history(&conversation.messages)
pub fn with_conversation(self, conversation: &'a Conversation) -> Self
// Agent
pub async fn check_conversation(&self, conversation: &Conversation, options: &RunOptions)
    -> Result<ConversationCheck, AgentError>
```

`check_conversation` takes model, toolbox and chat options from `options`, else from the agent; without a model it returns `MissingModel`. For an unchecked model it returns `stale: 0`, with `valid` counting assistant messages that have thinking (add `pub(super) fn has_thinking(&Message) -> bool` to `thinking.rs`).

- [ ] **Step 1: Write the tests.**
  - `a_conversation_continues_after_being_saved`: two Anthropic runs with `with_conversation` and `append`, the conversation going through JSON in between. Request 1 has `["sig-1"]`, `conversation.messages.len() == 4`, `conversation.usage` is the sum of both runs.
  - `check_conversation_agrees_with_the_request`: after one Anthropic run, the check is `(1, 0)` for the same agent and `(0, 1)` for `with_system("new")`. It is also `(0, 1)` for the same agent with `RunOptions::default().with_toolbox(EchoToolBox)`, and the run with those options then sends no signatures. `llm.requests().len()` is the same before and after each check.
  - `check_conversation_is_clean_for_other_models`: the same messages checked with an OpenAI-adapter agent give `(1, 0)`.
- [ ] **Step 2:** Run `cargo test -p agentai --lib conversation`. Expected: does not compile.
- [ ] **Step 3:** Implement. Doc comments cover: the whole history is kept; a prompt that changes every turn loses thinking every turn, so put such values in the user message; the check runs the history processors but makes no model request of its own.
- [ ] **Step 4:** Run the same command. Expected: PASS.
- [ ] **Step 5:** Commit: `feat(agent): Conversation keeps the history and usage, check_conversation finds stale thinking`.

### Task 4: Keep a stopped run

**Files:** Create `crates/agentai/src/agent/progress.rs`. Modify `agent/core.rs`, `agent/request.rs`, `agent/stream.rs`, `agent/mod.rs` (export `RunProgress`), `conversation.rs`. Test in `agent/tests.rs`.

**Interfaces, produces:**

```rust
/// Cheap clone, shared with the run. `Send + Sync`.
#[derive(Clone, Debug)]
pub struct RunProgress { /* Arc<Mutex<State>> */ }
impl RunProgress {
    pub fn new_messages(&self) -> Vec<Message>;
    pub fn usage(&self) -> Usage;
}
// State { messages: Vec<Message>, text: String, tool_running: bool, usage: Usage }

impl<D> AgentStream<D> { pub fn progress(&self) -> RunProgress }
impl Conversation { pub fn append_interrupted(&mut self, progress: &RunProgress) }
```

`new_messages()` returns `messages`, completed so that it can be sent:
1. If the last assistant message has tool calls and fewer `Role::Tool` messages follow it than it has calls, add a response for each missing call, in order. With `tool_running`, the first missing one gets `Tool call was interrupted before it finished. It may already have had effects.` The others get `Tool was not executed because the run was stopped`.
2. Otherwise, if `text` is not empty, add `Message::assistant(text)`.

Rules for the loop:
- `State` replaces the local `new_messages` and `usage` as the single source. It is created with the prompt in it by `run_loop` **before** `try_stream!`, so a stream that was never polled still has the prompt. `run_loop` takes a `RunProgress` parameter, and `AgentStream::new` gets a clone.
- Text is appended to `text` **before** `TextDelta` is yielded. `text` is cleared when a step's message is pushed and at the start of each model call. An answer cut off by the token limit returns before that, so its text stays.
- `tool_running` is set right before `call_tool` is awaited and cleared when its response is pushed.
- The mutex guard is never held across `.await` or `yield`. Recover from poisoning with `PoisonError::into_inner`, as `tool/mod.rs` does.
- The finished result clones the messages when `streaming` and takes them otherwise.

- [ ] **Step 1: Write the tests.** Generalise `anthropic_streamed_thinking_reply` into `anthropic_stream(blocks: &[Value], stop_reason: &str)` that also streams `tool_use` blocks (`input_json_delta`), and keep the old function as a wrapper. Read events with `next()` up to the stopping point, drop the stream, `append_interrupted`, then run again with the prompt `"go on"` and check that request.

| Test | Stop | Assertion |
|---|---|---|
| `stopped_before_the_first_event` | stream never polled | `new_messages() == [Message::user("question")]` |
| `stopped_while_thinking` | after `ReasoningDelta` | the conversation holds only the prompt; the next request has only `user` messages |
| `stopped_in_the_text` | after the first `TextDelta` `"Hel"`, following signed thinking | the next request has assistant text `"Hel"`, no signatures, and ends with the user's `"go on"` |
| `stopped_while_the_first_of_two_tools_runs` | the tool future is `std::future::pending()`; poll with a 50 ms `tokio::time::timeout` after `ToolCall` | the next request has `["sig-1"]`, two `tool_use` and two `tool_result` blocks with the two texts above, in order |
| `a_cut_off_answer_can_be_kept` | `stop_reason: "max_tokens"` after thinking and text `"Hel"`; the stream ends with `MaxTokens` | `new_messages()` is the prompt and `Message::assistant("Hel")` |
| `progress_of_a_finished_run_matches_its_result` | read to `Finished` | `messages_json(&progress.new_messages()) == messages_json(&result.new_messages)`, and the usage is equal |

- [ ] **Step 2:** Run `cargo test -p agentai --lib stopped`. Expected: does not compile.
- [ ] **Step 3:** Implement.
- [ ] **Step 4:** Run `cargo test -p agentai --lib agent`. Expected: PASS, with the existing streaming, deferred task and budget tests unchanged. Run it again with `--features budget`.
- [ ] **Step 5:** Update the docs of `AgentStream`: dropping it cancels the run, and `progress()` is how to keep it. Show the `tokio::select!` example from the spec as a `no_run` doc test.
- [ ] **Step 6:** Commit: `feat(agent): keep and continue a stopped streamed run`.

### Task 5: Documentation and example

**Files:** `crates/agentai/src/lib.rs`, `README.md` (generated), `llms.txt`, `llms-full.txt`, `CLAUDE.md`, `crates/agentai/examples/simple.rs`, `crates/agentai/src/agent/mod.rs` (`Agent`, `with_system`, `run`), `crates/agentai-core/src/{history,message}.rs`.

- [ ] **Step 1:** `simple.rs` uses `Conversation`, `with_conversation` and `append`. The docs module includes the file, so nothing else changes there.
- [ ] **Step 2:** Replace the advice to clean histories by hand in `Agent::with_system`, `Message::without_reasoning` and `llms-full.txt` ("Changed system prompt or tools"). New text: the agent leaves stale thinking out by itself. Keep `without_reasoning` documented as the way to delete it for good.
- [ ] **Step 3:** In `lib.rs`, update the "You own the conversation" feature and the quick-start code, and add `#### 0.7.6 - Conversations that survive prompt changes` to What's New. Order: `Conversation`; stale thinking left out, also with `with_history`; `check_conversation`; stopped runs. State that thinking stored before 0.7.6 is not sent to Claude. There is no Breaking changes paragraph and no `MIGRATION.md` section, because no user code has to change.
- [ ] **Step 4:** Run `cargo rdme --force -w agentai` if that is what the installed version accepts (see `cargo rdme --help`), and check that only the generated section of `README.md` changed.
- [ ] **Step 5:** Update `llms.txt` and `llms-full.txt` with the new types, `RunProgress` and the version. In `CLAUDE.md`, describe `thinking.rs`, the stamp, `Conversation` and `RunProgress`, and add this rule: raise `FORMAT_VERSION` when `convert.rs` changes how existing messages are sent.
- [ ] **Step 6:** Run `cargo doc -p agentai --no-deps` (no warnings), `cargo test -p agentai --doc --no-run` and `cargo tree -i aws-lc-rs` (finds nothing). With `AGENTAI_MODEL` and its key set, also run `cargo run --example simple`; otherwise report that it was not run.
- [ ] **Step 7:** Commit: `docs(agent): Conversation, stale thinking and stopped runs`.

## Before merging

A live check against Anthropic, because the mock does not check signatures. It needs `ANTHROPIC_API_KEY`, so ask first. Use `claude-haiku-5-5` with the header `anthropic-beta: thinking-binding-controls-2026-08-01` and `"prefix_mismatch_behavior": "error"` in `thinking.block_binding`, so that every mismatch is a 400:

1. Two runs with a tool call and thinking, unchanged agent: both succeed.
2. The same conversation after a new system prompt, then one more run: both succeed.
3. A run stopped in the text, then `"go on"`: succeeds.
