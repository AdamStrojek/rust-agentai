//! Leaving out thinking that a Claude model would not accept any more.
//!
//! Anthropic ties every thinking block to the system prompt, tools and messages before it, and to
//! the thinking block before it. Every answer with signed thinking gets a [`ThinkingStamp`] with
//! hashes of both. Before a request they are computed again, over the messages as they are sent,
//! and thinking whose stamp does not match is left out.
//!
//! genai sends the thinking of an answer before its other content. Thinking that the model wrote
//! after some of that content would be sent with another prefix than its own, so only the thinking
//! at the start of an answer is sent.

use crate::message::{Message, Part, Role, ThinkingStamp};
use crate::tool::Tool;
use genai::ModelIden;
use genai::adapter::AdapterKind;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

/// Part of every hash. Raise it when `convert.rs` changes how existing messages are sent: the
/// thinking created after them is then stale, although the messages are the same.
const FORMAT_VERSION: &str = "1";

/// Claude models from before the check. They take thinking from any conversation, and some need
/// it in an open tool loop. The list is closed: every later model is checked, as Anthropic may
/// introduce the check for it.
const UNCHECKED_CLAUDE: [&str; 4] = [
    "claude-3",
    "claude-haiku-4",
    "claude-opus-4",
    "claude-sonnet-4",
];

/// Whether the provider ties the thinking of this model to what came before it.
pub(super) fn is_checked(model: &ModelIden) -> bool {
    let name = model.model_name.as_str();
    if UNCHECKED_CLAUDE.iter().any(|old| name.contains(old)) {
        return false;
    }
    match model.adapter_kind {
        AdapterKind::Anthropic => true,
        // By name: `BedrockSigv4` exists only with a feature of genai
        kind if kind == AdapterKind::Vertex || kind.as_str().starts_with("Bedrock") => {
            name.contains("claude")
        }
        _ => false,
    }
}

/// Messages ready to be sent to a checked model.
pub(super) struct Prepared {
    pub(super) messages: Vec<Message>,
    /// Stamp for the answer to this request.
    pub(super) stamp: ThinkingStamp,
    /// Assistant messages whose thinking is sent.
    pub(super) valid: usize,
    /// Assistant messages whose thinking is left out.
    pub(super) stale: usize,
}

/// Removes the thinking that does not fit this request any more.
///
/// The thinking that is kept is the longest run Anthropic accepts from the first valid one on:
/// the oldest blocks may be missing, but not one between two others.
pub(super) fn prepare(
    system: &str,
    tools: &[Tool],
    extra_body: Option<&Value>,
    messages: Vec<Message>,
) -> Prepared {
    // Fields of `extra_body` replace the ones agentai sends
    let extra = |field: &str| extra_body.and_then(|body| body.get(field)).cloned();
    let mut sent = Sha256::new();
    feed(&mut sent, json!(FORMAT_VERSION));
    feed(&mut sent, extra("system").unwrap_or_else(|| json!(system)));
    feed(
        &mut sent,
        extra("tools").unwrap_or_else(|| tools.iter().map(tool_json).collect()),
    );

    let mut out = Vec::with_capacity(messages.len());
    let mut last_thinking: Option<String> = None;
    let (mut valid, mut stale) = (0, 0);
    for mut message in messages {
        let content = without_thinking(&message);
        if has_thinking(&message) {
            let starts_with_thinking = message.parts.first().is_some_and(is_thinking);
            let is_valid = starts_with_thinking
                && message.thinking_stamp().is_some_and(|stamp| {
                    stamp.prefix == hex(sent.clone())
                        && (last_thinking.is_none() || stamp.previous == last_thinking)
                });
            if is_valid {
                valid += 1;
                message = with_first_thinking(message);
                last_thinking = Some(thinking_hash(&message));
            } else {
                stale += 1;
                message = content.clone();
            }
        }
        if !content.parts.is_empty() {
            feed(&mut sent, json!([content.role, content.parts]));
        }
        if !message.parts.is_empty() {
            out.push(message);
        }
    }
    Prepared {
        messages: out,
        stamp: ThinkingStamp::new(hex(sent), last_thinking),
        valid,
        stale,
    }
}

/// Sets `stamp` on an answer with signed thinking. Other answers do not need it.
pub(super) fn stamped(message: Message, stamp: ThinkingStamp) -> Message {
    let is_signed = message.parts.iter().any(|part| match part {
        Part::Reasoning(_) => false,
        Part::ToolCall(call) => !call.signatures().is_empty(),
        part => is_thinking(part),
    });
    if is_signed {
        message.with_thinking_stamp(Some(stamp))
    } else {
        message
    }
}

/// Whether this is an answer with thinking, signed or not.
pub(super) fn has_thinking(message: &Message) -> bool {
    message.role == Role::Assistant
        && message.parts.iter().any(|part| match part {
            Part::ToolCall(call) => !call.signatures().is_empty(),
            part => is_thinking(part),
        })
}

fn is_thinking(part: &Part) -> bool {
    match part {
        Part::Reasoning(_) | Part::ReasoningSignature(_) => true,
        // Other provider data is content, for example the blocks of a server tool
        Part::ProviderData(data) => matches!(
            data.data.get("type").and_then(Value::as_str),
            Some("thinking" | "redacted_thinking")
        ),
        _ => false,
    }
}

/// The message without its thinking, tool call signatures and stamp.
fn without_thinking(message: &Message) -> Message {
    let parts = message
        .parts
        .iter()
        .filter(|part| !is_thinking(part))
        .cloned()
        .map(|part| match part {
            Part::ToolCall(call) => Part::ToolCall(call.with_signatures(Vec::new())),
            part => part,
        })
        .collect();
    Message::new(message.role, parts)
}

/// The message without the thinking that comes after other content.
fn with_first_thinking(mut message: Message) -> Message {
    let mut is_start = true;
    message.parts.retain(|part| {
        is_start &= is_thinking(part);
        is_start || !is_thinking(part)
    });
    message
}

/// Remembers which thinking of a streamed answer came first: genai puts all of it at the start of
/// the captured answer.
#[derive(Default)]
pub(super) struct StreamOrder {
    /// Signatures received before any other content, joined: one may arrive in several pieces
    first_signatures: String,
    has_content: bool,
}

impl StreamOrder {
    pub(super) fn signature(&mut self, piece: &str) {
        if !self.has_content {
            self.first_signatures.push_str(piece);
        }
    }

    pub(super) fn text(&mut self, piece: &str) {
        self.has_content |= !piece.is_empty();
    }

    pub(super) fn tool_call(&mut self) {
        self.has_content = true;
    }

    /// Moves the thinking that came later behind the first other part.
    pub(super) fn restore(&self, mut message: Message) -> Message {
        let mut first = self.first_signatures.as_str();
        let is_later = |part: &Part| match part {
            Part::ReasoningSignature(signature) => match first.strip_prefix(signature.as_str()) {
                Some(rest) => {
                    first = rest;
                    false
                }
                None => true,
            },
            _ => false,
        };
        let Some(start) = message.parts.iter().position(is_later) else {
            return message;
        };
        let Some(content) = message.parts.iter().position(|part| !is_thinking(part)) else {
            return message;
        };
        if start < content {
            // [first.., later.., content, ..] becomes [first.., content, later.., ..]
            message.parts[start..=content].rotate_right(1);
        }
        message
    }
}

fn thinking_hash(message: &Message) -> String {
    let mut hasher = Sha256::new();
    for part in &message.parts {
        match part {
            Part::ToolCall(call) => feed(&mut hasher, json!(call.signatures())),
            part if is_thinking(part) => feed(&mut hasher, json!(part)),
            _ => {}
        }
    }
    hex(hasher)
}

fn tool_json(tool: &Tool) -> Value {
    json!({
        "name": tool.name,
        "description": tool.description,
        "schema": tool.schema,
        "strict": tool.strict,
    })
}

/// Adds `value` as JSON with sorted keys: Anthropic ignores the order of keys, and a database may
/// change it. The line end separates the values, JSON never contains a raw one.
fn feed(hasher: &mut Sha256, mut value: Value) {
    value.sort_all_objects();
    hasher.update(value.to_string());
    hasher.update(b"\n");
}

fn hex(hasher: Sha256) -> String {
    use std::fmt::Write;
    hasher
        .finalize()
        .iter()
        .fold(String::with_capacity(64), |mut out, byte| {
            let _ = write!(out, "{byte:02x}");
            out
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::ToolCall;
    use genai::ModelIden;
    use genai::adapter::AdapterKind;
    use serde_json::json;

    fn answer(text: &str, signature: &str) -> Message {
        Message::new(
            Role::Assistant,
            vec![
                Part::ReasoningSignature(signature.into()),
                Part::Reasoning("thinking".into()),
                Part::Text(text.into()),
            ],
        )
    }

    /// Three questions, each answer stamped for what was sent before it.
    fn conversation() -> Vec<Message> {
        let mut messages = Vec::new();
        for i in 1..=3 {
            messages.push(Message::user(format!("q{i}")));
            let stamp = prepare("s", &[], None, messages.clone()).stamp;
            messages.push(stamped(
                answer(&format!("a{i}"), &format!("sig-{i}")),
                stamp,
            ));
        }
        messages
    }

    #[test]
    fn the_key_order_of_tool_arguments_does_not_matter() {
        // serde_json keeps insertion order in this build; a jsonb column does not
        let stamp = |arguments: &str| {
            let call = ToolCall::new("1", "echo", serde_json::from_str(arguments).unwrap());
            let message = Message::new(Role::Assistant, vec![Part::ToolCall(call)]);
            prepare("s", &[], None, vec![message]).stamp
        };
        assert_eq!(
            stamp(r#"{"a":1,"b":{"c":2,"d":3}}"#),
            stamp(r#"{"b":{"d":3,"c":2},"a":1}"#)
        );
        assert_ne!(stamp(r#"{"a":1}"#), stamp(r#"{"a":2}"#));
    }

    #[test]
    fn a_gap_in_the_thinking_drops_what_follows_it() {
        let mut messages = conversation();
        messages[3] = messages[3].clone().without_reasoning();

        let out = prepare("s", &[], None, messages);

        assert_eq!((out.valid, out.stale), (1, 1));
        assert!(has_thinking(&out.messages[1]));
        assert_eq!(out.messages[5], Message::assistant("a3"));
    }

    #[test]
    fn leaving_out_the_oldest_thinking_keeps_the_rest() {
        let mut messages = conversation();
        messages[1] = messages[1].clone().without_reasoning();

        let out = prepare("s", &[], None, messages.clone());

        assert_eq!((out.valid, out.stale), (2, 0));
        assert_eq!(out.messages, messages);
    }

    #[test]
    fn tools_and_system_from_extra_body_count() {
        let stamp = |body: Value| prepare("s", &[], Some(&body), vec![]).stamp;
        assert_ne!(stamp(json!({"system": "x"})), stamp(json!({"system": "y"})));
        assert_ne!(stamp(json!({"tools": [1]})), stamp(json!({"tools": [2]})));
        assert_eq!(stamp(json!({"top_k": 1})), stamp(json!({"top_k": 2})));
    }

    #[test]
    fn claude_is_checked_on_every_platform_and_other_models_are_not() {
        let checked = |kind, name: &str| is_checked(&ModelIden::new(kind, name.to_string()));
        assert!(checked(AdapterKind::Anthropic, "m"));
        assert!(checked(AdapterKind::Vertex, "claude-sonnet-5-5"));
        assert!(checked(
            AdapterKind::BedrockApi,
            "us.anthropic.claude-opus-5-5"
        ));
        assert!(!checked(AdapterKind::Vertex, "gemini-3.8-flash"));
        // They accept thinking from any conversation, and some need it in a tool loop
        assert!(!checked(AdapterKind::Anthropic, "claude-haiku-4-5"));
        assert!(!checked(
            AdapterKind::BedrockApi,
            "us.anthropic.claude-sonnet-4-5-20250929-v1:0"
        ));
        assert!(checked(AdapterKind::Anthropic, "claude-haiku-5-5"));
        assert!(!checked(
            AdapterKind::OpenRouter,
            "anthropic/claude-opus-5.5"
        ));
    }
}
