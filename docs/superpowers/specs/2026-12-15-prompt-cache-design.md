# Prompt caching in `agentai` — design

Date: 2026-12-15. Status: draft for approval.

## Intent

An agent loop sends the same prefix (tools, system prompt, the growing history) on every model
call. Providers can reuse it from a cache at a fraction of the price and latency, but only when
the request marks where the reusable part ends. `agentai` today reads cache usage
(`Usage::cached_input_tokens`, `cache_write_tokens`) and prices it in `with_budget`, but gives
the user no way to switch caching on. The goal: a user can opt in with one setting and get
correct cache placement for Anthropic, in every run of an agent, with or without tools, with or
without history processors such as `HistoryPruning`.

## Goals

- Opt-in, per agent, overridable per run: `Agent::with_prompt_cache(PromptCache)`.
- Correct placement of cache breakpoints for the Anthropic adapter of genai, computed by
  `agentai` on every model call of a run (streaming and non-streaming alike).
- Provider-neutral own types in the public API (no genai types), consistent with the rest of
  the crate (`with_*` setters, `#[non_exhaustive]`).
- Caching keeps working across runs when `HistoryPruning` (or another processor) changes older
  messages.
- The caller's history and `new_messages` stay free of cache markers.

## Non-goals

- On by default (decided: opt-in only).
- Markers in the public `Message`, `Part` or `Tool` types (user-placed breakpoints). May be
  added later on top of this design; note that the automatic placement uses all 4 Anthropic
  slots, so such a layer would have to take slots from it.
- Gemini explicit `cachedContent`, OpenAI `prompt_cache_key`, 24h retention.
- Per-TTL breakdown in `Usage` and exact 1h pricing in `with_budget`. Known limitation:
  `llm-budget` has one cache-write price, so 1h writes (2x base price on Anthropic) are
  under-reported. Follow-up.
- Guaranteeing a cache hit: below the provider's minimum prompt size (512 to 4096 tokens
  depending on the model) the provider silently skips caching.

## Anti-goals

- The library must not set any marker unless the user opted in.
- A run with a per-run `chat_options` override must not silently lose caching (this is why the
  setting is not part of `ChatOptions`, whose per-run value replaces the agent's as a whole).

## Constraints

- genai 0.7.7 (crates.io) is the backend. It already maps `MessageOptions::cache_control` and
  `Tool::cache_control` for Anthropic (`cache_control` on blocks, `ephemeral`, `ttl: "1h"`) and
  for OpenAI models that need explicit caching (gpt-5.6 and newer; the TTL is fixed at 30m, so
  `OneHour` has no effect there). For other adapters the markers are ignored, which must be
  verified by a test and documented.
- Anthropic allows at most 4 breakpoints per request and a 20-block lookback window. A cache
  entry is written only at a breakpoint, and read by walking back up to 20 positions to an entry
  an earlier request wrote. All breakpoints of a request must use one TTL (a 1h entry must not
  follow a 5m one), which a single TTL per `PromptCache` guarantees.
- genai quirks in 0.7.7: `ChatRequest::with_system` cannot carry a marker; the request-level
  `ChatOptions::cache_control` is skipped as soon as any message has its own marker and covers
  only the static prefix, so it is not used. A system-role message with a marker becomes a
  `system` block with `cache_control`.
- Anthropic cannot cache `thinking` blocks and empty text blocks, and genai puts the marker on
  the last part of a message.
- Public types are our own; genai is an implementation detail (CLAUDE.md). Keep the core
  runtime-neutral. Markers are added only to the genai request built for a call, never stored.
- Branch work is on `feat/prompt-cache`. The `feat/image-generation` branch (genai fork) is
  independent.

## Approaches considered

1. Top-level `cache_control` injected through `extra_body` (Anthropic "automatic caching").
   Rejected: it is a workaround hidden in the library, depends on the shallow `extra_body`
   merge (collides with the user's own `extra_body`), fails on Bedrock `bedrock-runtime`
   (HTTP 400) and does not cover OpenAI.
2. **Chosen:** `agentai` places explicit breakpoints on the genai request right before each
   call. Works on the Anthropic and OpenAI mapping of genai, keeps our types and the history
   clean, and lets `agentai` reason about turns (needed for `HistoryPruning`).
3. Markers in public `Message`/`Tool`. Rejected as the base: pollutes the serialized history the
   caller owns, makes the user manage the 4-breakpoint limit and TTL ordering, and needs
   changes to the serde format and both conversion directions. Can be a layer later.

## Design

### Public API

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct PromptCache { pub ttl: CacheTtl }

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CacheTtl { #[default] FiveMinutes, OneHour }

impl PromptCache {
    pub fn with_ttl(self, ttl: CacheTtl) -> Self;
}

Agent::with_prompt_cache(self, PromptCache) -> Self        // off unless called
RunOptions::with_prompt_cache(self, PromptCache) -> Self   // replaces the agent's setting
AgentRequest::with_prompt_cache(self, PromptCache) -> Self
```

`PromptCache` and `CacheTtl` live in a new `agent/cache.rs` and are re-exported at the crate
root like `ChatOptions`. `PromptCache` is a struct (not a bare enum) so more options can be
added without breaking users. Per-run disabling is not provided in the first version.

### Placement

A private function applies the policy to the genai `ChatRequest` of every model call, after the
history processors and `messages_into_genai` ran, so it marks what is really sent. It adds at
most four breakpoints (the Anthropic limit; none is ever added beyond four), all with the TTL of
the `PromptCache`. A "boundary" is an assistant message without tool calls (the same definition
`HistoryPruning` uses for a finished turn); the marker sits on that assistant message itself,
i.e. on the last message of the finished turn.

1. **Static prefix.** Anthropic order is tools, system, messages. If a system prompt is set,
   the marker goes on the system prompt (covering tools and system); if there is no system
   prompt but there are tools, on the last tool; with neither, no marker. The last tool is not
   marked when a system prompt exists (one marker is enough, and a slot is saved).
2. **Previous boundary.** The boundary of the second-to-last finished turn.
3. **Last boundary.** The boundary of the last finished turn.
4. **The last message.** It moves forward with each iteration of the tool loop and is the
   equivalent of Anthropic's automatic caching.

Breakpoints that fall on the same message are merged. A message whose last part cannot carry a
marker (reasoning, thought signature, empty text) is skipped in favour of the nearest earlier
message that can. With no history and no tools the call gets only breakpoint 4 or none, never
an error.

Why this survives pruning, including long tool loops. In run N+1 the turn finished in run N is
pruned, so it is sent differently than in run N, but everything up to the end of the turn
before it is byte-identical. In run N, breakpoint 3 was written on the end of that earlier
turn; in run N+1 the same message is breakpoint 2, so it is a direct, explicit read that does
not depend on the 20-block lookback, however long the newest turn is. Breakpoint 3 of run N+1
(the end of the newly pruned turn) is written there and read as breakpoint 2 in run N+2. The
cost of a run is re-writing one turn instead of the whole conversation. Within a run, the
growth since the last request is at most one assistant message plus its tool results, well
inside the lookback window.

Where the system prompt goes. `ChatRequest::with_system` cannot carry a marker in genai 0.7.7,
so when the adapter of the model is Anthropic the system prompt is sent as the first
`system`-role message with the marker instead of through `with_system`. The adapter is found
with the genai client's `resolve_service_target` for the run's model, so custom resolvers set
through `Agent::from_client` are respected. For every other adapter the system prompt keeps
going through `with_system` (on OpenAI Responses that field becomes `instructions`, a message
would change the wire format) and breakpoint 1 falls back to the last tool, or is absent.
`agentai` histories have no system role (`Role` is `User`, `Assistant` or `Tool`), so the
system prompt built from `with_system` is the only system content and no history system message
can disturb TTL ordering.

### Provider behaviour (documented, tested)

- Anthropic adapter: all four breakpoints, TTL 5m (`ephemeral`) or 1h (`ttl: "1h"`).
- OpenAI models that require explicit caching: genai maps the message markers (breakpoints 2 to
  4), TTL fixed at 30m. Tool markers are ignored there, and the system prompt is not marked, so
  the prefix is covered by the message breakpoints only.
- Everything else: markers are ignored; setting `PromptCache` is harmless. Doc comments say so.
- Invalidation rules the user should know (doc text, no code): changing `tool_choice`, thinking
  or effort settings, adding or removing images, changing tool definitions or the system prompt
  invalidates the cache from that point; a changing timestamp in the system prompt defeats it.

### Files

- New `crates/agentai/src/agent/cache.rs`: types, placement function, unit tests.
- `agent/mod.rs`: `Agent` field and `with_prompt_cache`; `agent/request.rs`: `RunOptions` field,
  `AgentRequest::with_prompt_cache`, resolution of agent vs per-run value; `agent/core.rs`:
  call the placement function where `chat_req` is built.
- Docs: `CLAUDE.md` (Agent and Runs paragraphs), `llms.txt` and `llms-full.txt`, rustdoc on the
  new types, "What's New" only at release time (release-plz).

### Testing

Tests must be able to fail on a real bug in our code:

- Placement unit tests on the genai `ChatRequest`: no history, tools only, system only, system
  and tools, zero, one, two and three finished turns, a last message with a non-cacheable last
  part, merged breakpoints, never more than 4 markers, history and caller messages untouched,
  system prompt sent through `with_system` for non-Anthropic adapters.
- The cross-run property as a test: two consecutive requests of a conversation with
  `HistoryPruning`; the message marked as breakpoint 3 in the first request is marked as
  breakpoint 2 in the second and has identical content.
- Wire format through the genai Anthropic adapter against a mock server (system sent as an
  array with `cache_control`, `ttl` only for `OneHour`, marker on the last block of the chosen
  messages, nothing without `with_prompt_cache`). If the existing mock (OpenAI-compatible)
  cannot serve an Anthropic model, the plan adds a small Anthropic-shaped mock; building the
  request with the genai adapter directly is the fallback.
- Agent loop: markers present on every iteration of a tool loop, in streaming and
  non-streaming mode, and a per-run `with_prompt_cache` overriding the agent's.
- The doc tests that hit a live LLM in CI are not extended.

### Delivery

Implementation is delegated to a subagent running on `omlx/Qwen4-35B-A3B-oQ4e-mtp` (the user's
choice), following the plan from `writing-plans`; the result is reviewed and verified
(`cargo fmt --check`, `cargo clippy -- -D warnings`, `cargo test -p agentai --lib`) before it is
reported done. Commits use `feat(agent): ...`.

## Left to the builder

- Exact names of private helpers and the test file layout.
- Whether `agent/cache.rs` is also where the Anthropic mock helper for tests lives.
- Wording of the rustdoc.
