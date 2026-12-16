# Conversation: a history that knows which thinking is still valid

Status: waiting for approval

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
  the `AgentResult` of `AgentEvent::Finished`. A failed run changes nothing, as today, so its usage
  is not counted.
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

This applies to checked models: genai's Anthropic adapter, and Claude models on Vertex and Bedrock.
The adapter is resolved once per run with `Client::resolve_service_target`, so custom clients work.

1. Run the history processors, as today.
2. Walk the messages in order. Keep an answer's thinking when its `prefix` matches and it is either
   the first thinking kept or its `previous` matches the last thinking kept. Otherwise remove the
   thinking from the request, and the message too if nothing else is left in it.
3. Send. If the answer has signed thinking, stamp it with the values computed for this request.

Thinking without a stamp (histories stored before this release, or messages built by hand) is not
sent to these models, because it cannot be checked. Such a history loses its old thinking once.
Going back to an earlier prompt makes the thinking created under it valid again.

Other models take the same path as today, with nothing hashed or removed.

`run` and `run_stream` share all of this in `run_loop`.

## Known limits

- A new signed URL for the same file counts as a change here, although Anthropic compares the bytes.
- A prompt that changes on every turn, for example with the time, loses the thinking on every turn.
  The docs say to put such values in the user message.
- Claude models without the prefix check are treated the same, so they also lose stale thinking. A
  list of model names would go out of date.

## Where it goes

- `agentai-core`: the stamp in `message.rs`, cleared in `history.rs`.
- `agentai`: a new private module for hashing and filtering, a new `conversation.rs`, and changes in
  `agent/core.rs`, `agent/request.rs` and `agent/mod.rs`.
- New dependency: `sha2` (pure Rust, works on wasm).
- Docs: crate docs and README, `llms.txt`, `llms-full.txt`, `MIGRATION.md`, `CLAUDE.md`, and the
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

Unit tests: key order does not change the hash, and a gap in the thinking drops what follows it.

## Calls made while writing, open to correction

- The stamp has no provider field, unlike the first sketch: only checked Claude models write one.
- The check lives on `Agent` and takes `RunOptions`, so per-run toolboxes are covered.
- Stale thinking is reported by `check_conversation` and the log, not in `AgentResult`.
