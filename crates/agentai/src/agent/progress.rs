//! The messages of a run while it is running: [`RunProgress`].

use super::Usage;
use crate::message::{Message, Role, ToolResponse};
use crate::prompt::Prompt;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

/// What a streamed run has produced so far, from
/// [`AgentStream::progress`](super::AgentStream::progress).
///
/// It is shared with the run and outlives the stream, so it still has the messages after you
/// dropped the stream or the run failed. Keep them with
/// [`Conversation::append_interrupted`](crate::Conversation::append_interrupted). Cloning it is
/// cheap and gives a handle to the same run.
#[derive(Debug, Clone)]
pub struct RunProgress(Arc<Mutex<State>>);

/// The run keeps its messages only here.
#[derive(Debug)]
pub(super) struct State {
    /// Your prompt and the finished steps
    pub(super) messages: Vec<Message>,
    /// Text of the answer being streamed, not in `messages` yet
    pub(super) text: String,
    /// The first tool call without a response has started
    pub(super) tool_running: bool,
    /// Tokens used by the finished model calls
    pub(super) usage: Usage,
}

impl RunProgress {
    pub(super) fn new(prompt: Prompt) -> Self {
        let messages = if prompt.is_empty() {
            Vec::new()
        } else {
            vec![Message::from(prompt)]
        };
        Self(Arc::new(Mutex::new(State {
            messages,
            text: String::new(),
            tool_running: false,
            usage: Usage::default(),
        })))
    }

    /// Never hold the guard across an `.await` or a `yield`.
    pub(super) fn lock(&self) -> MutexGuard<'_, State> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// The messages of the run so far, in a form you can send again: your prompt, the finished
    /// steps, and what there is of the unfinished one.
    ///
    /// Of an answer the model was still writing only the text is there, as an assistant message:
    /// thinking that was cut off cannot be sent back, and neither can a text of only white space. A tool call without a result gets one that
    /// says it was interrupted or not executed, because providers reject a call without a
    /// result. For a finished run these are the messages of
    /// [`AgentResult::new_messages`](super::AgentResult::new_messages).
    pub fn new_messages(&self) -> Vec<Message> {
        let state = self.lock();
        let mut messages = state.messages.clone();
        let missing = missing_tool_responses(&state);
        if !missing.is_empty() {
            messages.extend(missing);
        } else if !state.text.trim().is_empty() {
            messages.push(Message::assistant(state.text.as_str()));
        }
        messages
    }

    /// Tokens used by the finished model calls of the run. An interrupted call is not counted:
    /// providers report its usage only at the end.
    pub fn usage(&self) -> Usage {
        self.lock().usage
    }
}

/// Responses for the tool calls of the last step that have none. They are answered in order.
fn missing_tool_responses(state: &State) -> Vec<Message> {
    let Some(step) = state
        .messages
        .iter()
        .rposition(|message| message.role == Role::Assistant)
    else {
        return Vec::new();
    };
    let answered = state.messages[step + 1..]
        .iter()
        .filter(|message| message.role == Role::Tool)
        .count();
    state.messages[step]
        .tool_calls()
        .into_iter()
        .skip(answered)
        .enumerate()
        .map(|(index, call)| {
            let text = if index == 0 && state.tool_running {
                "Tool call was interrupted before it finished. It may already have had effects."
            } else {
                "Tool was not executed because the run was stopped"
            };
            Message::tool_response(ToolResponse::new(call, text))
        })
        .collect()
}
