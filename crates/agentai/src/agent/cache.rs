use genai::chat::{CacheControl, ChatMessage, ChatRequest, ChatRole, ContentPart, MessageContent};

/// Prompt caching for the prompt prefix of every model call.
///
/// The agent places up to four cache breakpoints on every model call it makes, so the
/// provider can reuse the unchanged prefix of the prompt (tools, system prompt and the
/// growing history) across the iterations of the tool loop and across runs, at a fraction
/// of the price and latency. The markers are added only to the request built for a call;
/// your [`Message`](crate::Message) history and [`AgentResult::new_messages`](crate::AgentResult::new_messages)
/// ([`AgentResult`](crate::AgentResult)) stay free of them.
///
/// Caching is off unless you set a [`PromptCache`] on the agent or on a run with
/// `Agent::with_prompt_cache`; the library never places a marker on its own. Providers
/// other than Anthropic (and OpenAI models that require explicit caching, gpt-5.6 and
/// newer, where the TTL is fixed at 30m) ignore the markers, so setting it is harmless
/// there.
///
/// Anthropic caches a prompt only above a minimum size, 512 to 4096 tokens depending on
/// the model, and silently skips caching below it; a breakpoint is a hint, not a
/// guarantee.
///
/// Do not set `cache_control` yourself through
/// [`ChatOptions::with_extra_body`](crate::ChatOptions::with_extra_body): the combination
/// exceeds Anthropic's four-breakpoint limit and the request fails.
///
/// ```
/// use agentai::{CacheTtl, PromptCache};
///
/// let cache = PromptCache::default();
/// assert_eq!(cache.ttl, CacheTtl::FiveMinutes);
/// ```
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub struct PromptCache {
    /// The cache time-to-live of every breakpoint. Defaults to [`CacheTtl::FiveMinutes`].
    pub ttl: CacheTtl,
}

impl PromptCache {
    /// Sets the cache time-to-live of every breakpoint.
    pub fn with_ttl(mut self, ttl: CacheTtl) -> Self {
        self.ttl = ttl;
        self
    }
}

/// The cache time-to-live of a [`PromptCache`].
///
/// On Anthropic, a [`FiveMinutes`](CacheTtl::FiveMinutes) entry is refreshed for free on
/// every cache hit; writing a [`OneHour`](CacheTtl::OneHour) entry costs twice the base
/// input token price, against 1.25x for five minutes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum CacheTtl {
    /// Five minutes, refreshed on every hit. The default.
    #[default]
    FiveMinutes,
    /// One hour, for prompts reused less often. Costs more to write.
    OneHour,
}

/// Anthropic rejects a request with more than four breakpoints.
const MAX_BREAKPOINTS: usize = 4;

pub(super) fn to_genai_cache_control(ttl: CacheTtl) -> CacheControl {
    match ttl {
        CacheTtl::FiveMinutes => CacheControl::Ephemeral,
        CacheTtl::OneHour => CacheControl::Ephemeral1h,
    }
}

/// Places up to [`MAX_BREAKPOINTS`] cache breakpoints on a genai request built for one
/// model call, all with the TTL of `cache`:
///
/// 1. the static prefix: the system prompt, as a marked system-role message for Anthropic
///    (`ChatRequest::with_system` cannot carry a marker in genai 0.7.7), or, without a
///    system prompt, the last tool;
/// 2. and 3. the last two finished-turn boundaries (an assistant message without tool
///    calls);
/// 4. the last message, which moves forward with every iteration of the tool loop.
///
/// Breakpoints that fall on the same message are merged, and a message whose last part
/// cannot carry a marker (reasoning, thought signature, empty text) is skipped in favour
/// of the nearest earlier message that can. The caller's messages are never changed: the
/// marked copies go only into this request.
pub(super) fn apply_cache_breakpoints(
    chat_req: &mut ChatRequest,
    system: &str,
    cache: &PromptCache,
    is_anthropic: bool,
) {
    // `CacheControl` is not `Copy`, so build it fresh at every placement
    let cache_control = || to_genai_cache_control(cache.ttl);
    let mut placed = 0;

    // 1. Static prefix. Anthropic orders tools, system, messages: the marker on the
    // system prompt covers both. Without a system prompt it goes on the last tool. For
    // other adapters the system prompt stays on the request itself and is not marked;
    // they ignore tool markers when a system prompt exists anyway.
    if is_anthropic && !system.is_empty() {
        let system_message =
            ChatMessage::system(MessageContent::from_parts(vec![ContentPart::Text(
                system.to_string(),
            )]))
            .with_options(cache_control());
        chat_req.messages.insert(0, system_message);
        placed += 1;
    } else if !system.is_empty() {
        // Same as `ChatRequest::with_system`, which takes `self` by value
        chat_req.system = Some(system.to_string());
    } else if let Some(tools) = chat_req.tools.as_mut().filter(|tools| !tools.is_empty()) {
        let last = tools.len() - 1;
        let tool = tools[last].clone();
        tools[last] = tool.with_cache_control(cache_control());
        placed += 1;
    }

    // 2-4. Message markers: the last message, the last boundary, the second-to-last
    // boundary. A candidate whose last part cannot carry a marker falls back to the
    // nearest earlier message that can; duplicates are merged.
    if placed >= MAX_BREAKPOINTS || chat_req.messages.is_empty() {
        return;
    }

    let boundaries: Vec<usize> = chat_req
        .messages
        .iter()
        .enumerate()
        .filter(|(_, message)| is_boundary(message))
        .map(|(index, _)| index)
        .collect();
    // The inserted system message may also be picked as the last-message candidate;
    // re-marking it with the same TTL is idempotent, the `placed` counter is conservative.
    let candidates = [
        Some(chat_req.messages.len() - 1),
        boundaries.last().copied(),
        boundaries.iter().rev().nth(1).copied(),
    ];

    let mut marked: Vec<usize> = Vec::new();
    for desired in candidates.into_iter().flatten() {
        // The first message that can carry a marker, unless it is marked already
        if let Some(index) = (0..=desired)
            .rev()
            .find(|&index| can_carry(&chat_req.messages[index]))
            .filter(|index| !marked.contains(index))
        {
            marked.push(index);
        }
    }

    // Never mark the same message twice and never exceed the breakpoint limit.
    for index in marked {
        if placed >= MAX_BREAKPOINTS {
            break;
        }
        let message = chat_req.messages[index].clone();
        chat_req.messages[index] = message.with_options(cache_control());
        placed += 1;
    }
}

/// A finished-turn boundary: an assistant message without tool calls, the definition
/// [`HistoryPruning`](crate::HistoryPruning) uses for a finished turn.
fn is_boundary(message: &ChatMessage) -> bool {
    message.role == ChatRole::Assistant && !message.content.contains_tool_call()
}

/// True when the last content part of the message can carry a marker: genai puts the
/// marker on the last part, and Anthropic rejects `cache_control` on thinking blocks,
/// thought signatures and empty text blocks. Tool results can carry it, so the marker
/// moves forward with every iteration of the tool loop.
fn can_carry(message: &ChatMessage) -> bool {
    match message.content.parts().last() {
        Some(ContentPart::Text(text)) => !text.is_empty(),
        Some(ContentPart::Binary(_)) => true,
        Some(ContentPart::ToolResponse(_)) => true,
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use genai::chat::{
        CacheControl, ChatMessage, ChatRequest, ChatRole, ContentPart, MessageContent, Tool,
        ToolCall,
    };
    use serde_json::json;

    use super::{CacheTtl, PromptCache, apply_cache_breakpoints, to_genai_cache_control};

    /// The indexes of the messages that carry a cache marker.
    fn marked(chat_req: &ChatRequest) -> Vec<usize> {
        chat_req
            .messages
            .iter()
            .enumerate()
            .filter(|(_, message)| {
                message
                    .options
                    .as_ref()
                    .and_then(|options| options.cache_control.as_ref())
                    .is_some()
            })
            .map(|(index, _)| index)
            .collect()
    }

    /// An assistant message with a tool call, so not a finished-turn boundary.
    fn assistant_with_tool_call() -> ChatMessage {
        ChatMessage::assistant(MessageContent::from_parts(vec![ContentPart::ToolCall(
            ToolCall {
                call_id: "id1".to_string(),
                fn_name: "tool".to_string(),
                fn_arguments: json!({}),
                thought_signatures: None,
            },
        )]))
    }

    #[test]
    fn static_prefix_marks_the_system_message_when_anthropic() {
        let mut chat_req = ChatRequest::new(Vec::new());
        chat_req.tools = Some(vec![Tool::new("a")]);

        apply_cache_breakpoints(
            &mut chat_req,
            "You are helpful",
            &PromptCache::default(),
            true,
        );

        // The system prompt moves into a marked system-role message, not into `with_system`
        assert_eq!(chat_req.system, None);
        assert_eq!(chat_req.messages.len(), 1);
        let system_message = &chat_req.messages[0];
        assert_eq!(system_message.role, ChatRole::System);
        assert_eq!(system_message.content.first_text(), Some("You are helpful"));
        assert_eq!(
            system_message
                .options
                .as_ref()
                .and_then(|options| options.cache_control.as_ref()),
            Some(&CacheControl::Ephemeral)
        );
        // The tool is not marked when the system prompt exists
        assert_eq!(chat_req.tools.as_ref().unwrap()[0].cache_control, None);
        assert_eq!(marked(&chat_req), vec![0]);
    }

    #[test]
    fn static_prefix_marks_the_last_tool_without_a_system_prompt() {
        let mut chat_req = ChatRequest::new(Vec::new());
        chat_req.tools = Some(vec![Tool::new("a"), Tool::new("b")]);

        apply_cache_breakpoints(&mut chat_req, "", &PromptCache::default(), true);

        assert!(chat_req.messages.is_empty());
        assert_eq!(chat_req.system, None);
        let tools = chat_req.tools.as_ref().unwrap();
        assert_eq!(tools[0].cache_control, None);
        assert_eq!(tools[1].cache_control, Some(CacheControl::Ephemeral));
    }

    #[test]
    fn static_prefix_is_untouched_for_other_adapters() {
        let mut chat_req = ChatRequest::new(Vec::new());
        chat_req.tools = Some(vec![Tool::new("a")]);

        apply_cache_breakpoints(&mut chat_req, "S", &PromptCache::default(), false);

        // The system prompt stays on the request itself, unmarked
        assert_eq!(chat_req.system.as_deref(), Some("S"));
        assert_eq!(chat_req.tools.as_ref().unwrap()[0].cache_control, None);
        assert!(chat_req.messages.is_empty());
    }

    #[test]
    fn breakpoints_land_on_the_last_three_boundaries_and_the_last_message() {
        // Boundaries: A (0) and C (4); B has a tool call, U2 a tool response
        let mut chat_req = ChatRequest::new(vec![
            ChatMessage::assistant("A"),
            ChatMessage::user("U1"),
            assistant_with_tool_call(),
            ChatMessage::tool("U2"),
            ChatMessage::assistant("C"),
            ChatMessage::user("U3"),
        ]);

        apply_cache_breakpoints(&mut chat_req, "", &PromptCache::default(), true);

        // The last two boundaries (A and C) plus the last message (U3) are marked;
        // the tool-call message B and the tool response are not
        assert_eq!(marked(&chat_req), vec![0, 4, 5]);
    }

    #[test]
    fn breakpoints_merge_when_the_last_message_is_a_boundary() {
        let mut chat_req = ChatRequest::new(vec![ChatMessage::assistant("done")]);

        apply_cache_breakpoints(&mut chat_req, "", &PromptCache::default(), true);

        // The single message is the last boundary and the last message at once: one marker
        assert_eq!(marked(&chat_req), vec![0]);
    }

    #[test]
    fn breakpoints_skip_messages_ending_in_reasoning() {
        let mut chat_req = ChatRequest::new(vec![
            ChatMessage::assistant("answer"),
            ChatMessage::assistant(MessageContent::from_parts(vec![
                ContentPart::Text("thinking done".to_string()),
                ContentPart::ReasoningContent("r".to_string()),
            ])),
        ]);

        apply_cache_breakpoints(&mut chat_req, "", &PromptCache::default(), true);

        // Anthropic rejects `cache_control` on a thinking block: the reasoning-ending
        // message is skipped in favour of the earlier boundary
        assert_eq!(marked(&chat_req), vec![0]);
    }

    #[test]
    fn at_most_four_breakpoints() {
        // Six finished turns plus a final user message, with a system prompt
        let mut messages = Vec::new();
        for turn in 1..=6 {
            messages.push(ChatMessage::assistant(format!("answer {turn}")));
            messages.push(ChatMessage::user(format!("question {turn}")));
        }
        let mut chat_req = ChatRequest::new(messages);

        apply_cache_breakpoints(&mut chat_req, "system", &PromptCache::default(), true);

        // System message (0) + the last two boundaries (9, 11) + the last message (12):
        // Anthropic answers 400 when a request exceeds four breakpoints
        assert_eq!(marked(&chat_req), vec![0, 9, 11, 12]);
        assert_eq!(marked(&chat_req).len(), 4);
    }

    #[test]
    fn no_history_no_tools_places_no_markers() {
        let mut chat_req = ChatRequest::new(Vec::new());

        apply_cache_breakpoints(&mut chat_req, "", &PromptCache::default(), true);

        assert!(chat_req.messages.is_empty());
        assert_eq!(chat_req.system, None);
        assert!(chat_req.tools.is_none());
    }

    #[test]
    fn pruning_keeps_the_previous_request_prefix_sent_unchanged() {
        use crate::convert::messages_into_genai;
        use crate::history::HistoryPruning;
        use crate::message::{Media, Message, Part, Role};

        // A finished first turn whose user message carries an image, then an unfinished turn
        let image = Media::from_base64("image/png", "aGk=").with_name("cat.png");
        let messages = vec![
            Message::new(
                Role::User,
                vec![Part::Text("look".into()), Part::Media(image)],
            ),
            Message::assistant("It's a cat."),
            Message::user("and now?"),
        ];

        // The genai request the agent would send for these messages, with the markers
        let request = |messages: &[Message]| {
            let mut chat_req =
                ChatRequest::from_messages(messages_into_genai(messages.iter().cloned()));
            apply_cache_breakpoints(&mut chat_req, "", &PromptCache::default(), true);
            chat_req
        };

        let unpruned = request(&messages);
        let pruned_messages = HistoryPruning::default().with_media(true).prune(&messages);
        // Pruning replaces the image with a placeholder, the turn's text stays
        assert_eq!(
            pruned_messages[0].parts,
            vec![
                Part::Text("look".into()),
                Part::Text("[omitted image/png: cat.png]".into()),
            ]
        );
        let pruned = request(&pruned_messages);

        // The text of the marked boundary message: the finished turn is a breakpoint in
        // both requests and pruning left it untouched, so the prefix written by the earlier
        // run is read back byte-identically
        let boundary = |chat_req: &ChatRequest| {
            chat_req
                .messages
                .iter()
                .filter(|message| {
                    message.role == ChatRole::Assistant
                        && message
                            .options
                            .as_ref()
                            .and_then(|options| options.cache_control.as_ref())
                            .is_some()
                })
                .map(|message| message.content.first_text().map(str::to_string))
                .collect::<Vec<_>>()
        };
        assert_eq!(boundary(&unpruned), vec![Some("It's a cat.".to_string())]);
        assert_eq!(boundary(&unpruned), boundary(&pruned));
    }

    #[test]
    fn to_genai_cache_control_maps_the_ttls() {
        assert_eq!(
            to_genai_cache_control(CacheTtl::FiveMinutes),
            CacheControl::Ephemeral
        );
        assert_eq!(
            to_genai_cache_control(CacheTtl::OneHour),
            CacheControl::Ephemeral1h
        );
    }
}
