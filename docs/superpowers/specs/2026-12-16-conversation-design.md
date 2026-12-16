# Conversation: a history that knows which thinking is still valid

Status: approved

## Why

Users keep the history as plain `Vec<Message>` JSON. Anthropic binds every thinking block to what
came before it: `system`, `tools` and the earlier messages. After a deployment changes the prompt
or a tool, the thinking in stored histories is stale. Anthropic then answers 400 ("bound to a
different conversation"), or on some accounts and models says nothing and gives the model reasoning
about a prompt that no longer exists. Today users must notice this and call
`Message::without_reasoning` on the whole history by hand.

## Goals

- A stored conversation keeps working after the system prompt, the tools or a history processor
  change, with no cleaning by hand.
- The stored history stays complete: stale thinking is left out of the request only.
- You can ask whether a conversation is clean for an agent without calling the model.
- A streamed run the user stopped can be kept and continued, without sending broken thinking.

## Non-goals

- Keeping the old prompt and tools for running conversations. The new configuration always wins.
- Retrying after a 400 with `drop_block`. It can be added later without an API change.
- A conversation store, IDs, revisions, branches. Deferred task handles are not stored either: they
  live only in the process.
- OpenRouter's `reasoning_details` for Claude models, and Gemini signatures. They are sent as today.

## Approaches

1. **A stamp on every answer with thinking (chosen).** The agent knows before sending what is stale.
   It costs us our own copy of Anthropic's rule: a difference we miss still gives a 400, and one we
   see where there is none drops good thinking.
2. **Retry with `drop_block` after the 400** (pydantic-ai). The API decides, but there is no signal
   on accounts where the check is not enforced, the state must be remembered anyway, and it needs a
   beta header and, on some models, adaptive thinking.
3. **Both.** Most robust, but two mechanisms and Anthropic-specific retries in the agent loop.

Adam chose 1 because it is the only one that can tell in advance whether a conversation is clean.

One flag per conversation is not enough: after a change the old thinking is stale and the new
thinking is valid, so the stamp belongs to each answer. It lives in `Message`, not next to it in
`Conversation`, because history processors take and return `Vec<Message>` and would lose the link.

## What the user sees

```rust
let mut conversation = Conversation::default(); // or Conversation::from(old_messages)

let result: AgentResult<String> = agent.run("Why is the sky blue?")
    .with_conversation(&conversation)
    .await?;
conversation.append(&result);

let json = serde_json::to_string(&conversation)?;
```

```rust
let check = agent.check_conversation(&conversation, &RunOptions::default()).await?;
if !check.is_clean() {
    println!("{} of {} answers lose their thinking", check.stale, check.stale + check.valid);
}
```

- `Conversation { messages: Vec<Message>, usage: Usage }`: `Default`, `Clone`, `Debug`, `PartialEq`,
  `Serialize`, `Deserialize`, `#[non_exhaustive]`, `From<Vec<Message>>`. It lives in `agentai`.
- `append(&result)` adds `new_messages` and the run's `usage`. It works for any answer type, and for
  the `AgentResult` of `AgentEvent::Finished`. A run that fails or is stopped changes nothing
  unless you keep it, see [Stopped runs](#stopped-runs).
- `with_conversation(&conversation)` is `with_history(&conversation.messages)`; the last one called
  wins. `with_history` stays and gets the same protection.
- `check_conversation` takes `RunOptions`, because a run can replace the model and the toolbox. It
  runs the history processors, makes no request to the model itself, and returns
  `ConversationCheck { valid, stale }`, counted in assistant messages with thinking that would be
  sent. For a model that is not checked, everything is `valid`.
- A run that leaves out stale thinking logs one `warn!` with the count.

## The stamp

`Message` gets an optional stamp, skipped in JSON when empty, with a getter and a `with_*` setter
(like `ToolCall::signatures`). Only assistant messages with signed thinking returned by a checked
model get one, so other messages and their JSON do not change. `Message::without_reasoning` clears it.

It holds two strings:

- `prefix`: SHA-256 of a format version, the system prompt, the tool definitions in order, and the
  messages sent before this answer, without their thinking.
- `previous`: SHA-256 of the last thinking sent before this answer, empty when there was none.
  Anthropic also rejects a block when a thinking block between two others is missing.

Rules for the hash:

- It covers the messages **after** the history processors, as they are sent.
- "Thinking" is `Part::Reasoning`, `Part::ReasoningSignature`, tool call signatures, and
  `Part::ProviderData` of type `thinking` or `redacted_thinking`. Other provider data is content.
- JSON object keys are sorted first: `serde_json` keeps insertion order in our build, and Anthropic
  ignores the order.
- `system` and `tools` in `ChatOptions::extra_body` replace what we send, so they are included.
- Model, effort, temperature, tool choice and the answer schema are not included: Anthropic does not
  compare them.
- The format version is raised whenever `convert.rs` changes what existing messages look like on the
  wire, for example when tool media move into the tool result.

## Before each model call

This applies to checked models: genai's Anthropic adapter, and Claude models on Vertex and Bedrock,
except Claude 3 and 4.x, which predate the check. Those take the same path as other models.
The adapter is resolved once per run with `Client::resolve_service_target`, so custom clients work.

1. Run the history processors, as today.
2. Walk the messages in order. Keep an answer's thinking when its `prefix` matches and it is either
   the first thinking kept or its `previous` matches the last thinking kept. Otherwise remove the
   thinking from the request, and the message too if nothing else is left in it.
   Only the thinking at the start of an answer is sent: genai moves all thinking of an answer to
   its front, so a block written after some text or a tool call would have another prefix.
3. Send. If the answer has signed thinking, stamp it with the values computed for this request.

Thinking without a stamp (histories stored before this release, or messages built by hand) is not
sent to these models, because it cannot be checked. Such a history loses its old thinking once.
Going back to an earlier prompt makes the thinking created under it valid again.

Other models take the same path as today, with nothing hashed or removed.

`run` and `run_stream` share all of this in `run_loop`.

## Stopped runs

Today, dropping an `AgentStream` loses the whole run: the prompt, finished tool calls and the text
the user already saw. The messages exist only inside the stream. A handle taken before reading the
stream keeps them reachable, also when `listen` or `print_to` owns the stream:

```rust
let stream = agent.run_stream::<String>(question).with_conversation(&conversation).await?;
let progress = stream.progress();

tokio::select! {
    result = stream.print_to(std::io::stdout()) => conversation.append(&result?),
    _ = stop_button => conversation.append_interrupted(&progress),
}
```

`RunProgress` is a cheap clone with `new_messages()` and `usage()`. It also works after an error, for
example a lost connection. A stream that ends before the answer is complete is now a transient
`AgentError::Llm`, not an empty answer. What it returns can always be sent back:

- The prompt and every finished step stay, with their thinking and stamps. They are complete.
- Of the answer being written, only the text stays, as an assistant message. Its thinking is left
  out, all of it: a block that was cut off has no signature, and Anthropic does not accept it. A
  block finished before the stop would be valid, but genai gives reliable complete blocks only at
  the end of the answer, and leaving out the newest thinking is allowed.
- With no text yet, there is no assistant message. A tool call still being written is left out.
- A tool call without a result gets one, because providers reject a call without it: a call that had
  started says it was interrupted and may have had effects, the others say they were not executed.
- `usage` counts finished model calls only: the provider reports it at the end of an answer.

Continuing is an ordinary next run with a new prompt, for example "go on". Claude 4.6 and later do
not take a half-written assistant message as the last one, so the run never ends the request with it.
Awaited runs (`agent.run`) have no such handle: use `run_stream` when the user can stop a run.

## Known limits

- A new signed URL for the same file counts as a change here, although Anthropic compares the bytes.
- A prompt that changes on every turn, for example with the time, loses the thinking on every turn.
  The docs say to put such values in the user message.
- Claude 5 models without the prefix check, such as Opus 5, are treated as checked, so they also lose
  stale thinking.
- Thinking between tool calls of one answer is lost until genai keeps its place.

## Where it goes

- `agentai-core`: the stamp in `message.rs`, cleared in `history.rs`.
- `agentai`: a new private module for hashing and filtering, a new `conversation.rs`, and changes in
  `agent/core.rs`, `agent/request.rs`, `agent/stream.rs` and `agent/mod.rs`.
- New dependency: `sha2` (pure Rust, works on wasm).
- Docs: crate docs and README, `llms.txt`, `llms-full.txt`, `CLAUDE.md` (no `MIGRATION.md` section:
  no user code has to change), and the
  passages that tell users to clean histories by hand. The `simple` example uses `Conversation`.

## Tests

On the mock Anthropic server, checking request bodies:

- Unchanged configuration: the second run sends the thinking back.
- Changed system prompt, then changed tools: old thinking is left out, text and tool calls stay, and
  in the third run the thinking of the second is sent.
- Back to the first prompt: its thinking is sent again.
- A history processor that edits an old message drops only the thinking after it.
- A conversation saved to JSON and loaded again still sends its thinking.
- Thinking without a stamp is not sent to Anthropic, and an OpenAI-compatible request is unchanged.
- `check_conversation` agrees with what the run then sends, with a toolbox from `RunOptions`.

Stopped runs, each followed by a second run whose request body is checked:

- Stopped during thinking: the prompt stays, no thinking and no empty assistant message are sent.
- Stopped during the text after thinking: the text is sent, the thinking is not.
- Stopped while the first of two tools runs: both calls have results, and the thinking of that step
  is sent.

Unit tests: key order does not change the hash, and a gap in the thinking drops what follows it.

## Calls made while writing, open to correction

- The stamp has no provider field, unlike the first sketch: only checked Claude models write one.
- The check lives on `Agent` and takes `RunOptions`, so per-run toolboxes are covered.
- Stopped runs use a handle (`stream.progress()`), because `listen` and `print_to` consume the
  stream. Nothing is kept unless `append_interrupted` is called.
- Stale thinking is reported by `check_conversation` and the log, not in `AgentResult`.
