//! A conversation to store and continue: [`Conversation`].

use crate::agent::{AgentResult, RunProgress, Usage};
use crate::message::Message;
use serde::{Deserialize, Serialize};

/// The messages and the token usage of a conversation, in one value you can store.
///
/// Pass it to a run with [`with_conversation`](crate::AgentRequest::with_conversation) and add the
/// result with [`append`](Conversation::append). It implements `Serialize` and `Deserialize`.
///
/// It always keeps the whole history. Claude models accept their earlier thinking only while the
/// system prompt, the tools and the earlier messages stay the same, so the agent leaves thinking
/// that does not fit any more out of the request, and only there. After you change the agent,
/// stored conversations go on working, and [`Agent::check_conversation`](crate::Agent::check_conversation)
/// tells what is lost. A system prompt that changes on every turn, for example with the time,
/// loses the thinking on every turn: put such values in the user message.
///
/// ```no_run
/// use agentai::{Agent, AgentResult, Conversation};
///
/// # async fn example(agent: Agent) -> Result<(), Box<dyn std::error::Error>> {
/// let mut conversation = Conversation::default();
///
/// let result: AgentResult<String> = agent
///     .run("Why is the sky blue?")
///     .with_conversation(&conversation)
///     .await?;
/// conversation.append(&result);
///
/// // Store it, and continue later
/// let json = serde_json::to_string(&conversation)?;
/// let conversation: Conversation = serde_json::from_str(&json)?;
/// # Ok(())
/// # }
/// ```
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[non_exhaustive]
pub struct Conversation {
    /// The whole history. You can change it like any history; thinking after a changed message
    /// is not sent to Claude models again.
    pub messages: Vec<Message>,
    /// Tokens used by all runs added to the conversation together.
    #[serde(default)]
    pub usage: Usage,
}

impl Conversation {
    /// Adds the messages and the usage of a finished run.
    pub fn append<D>(&mut self, result: &AgentResult<D>) {
        self.messages.extend_from_slice(&result.new_messages);
        self.usage += result.usage;
    }

    /// Adds what a streamed run produced before you stopped it or it failed, instead of
    /// [`append`](Conversation::append). See [`AgentStream::progress`](crate::AgentStream::progress)
    /// for an example and [`RunProgress::new_messages`] for what is kept. Without this call the
    /// conversation stays as it was before the run.
    pub fn append_interrupted(&mut self, progress: &RunProgress) {
        self.messages.extend(progress.new_messages());
        self.usage += progress.usage();
    }
}

/// Continues a history you kept as messages. The usage starts at zero.
impl From<Vec<Message>> for Conversation {
    fn from(messages: Vec<Message>) -> Self {
        Self {
            messages,
            usage: Usage::default(),
        }
    }
}

/// What an agent would send of the thinking in a conversation, see
/// [`Agent::check_conversation`](crate::Agent::check_conversation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct ConversationCheck {
    /// Answers whose thinking is sent.
    pub valid: usize,
    /// Answers whose thinking is left out, because the system prompt, the tools or the messages
    /// before them changed, because they were stored without a
    /// [`ThinkingStamp`](crate::ThinkingStamp), or because the model wrote all of it after other
    /// content of the answer.
    pub stale: usize,
}

impl ConversationCheck {
    pub(crate) fn new(valid: usize, stale: usize) -> Self {
        Self { valid, stale }
    }

    /// Returns `true` when no thinking is left out.
    pub fn is_clean(&self) -> bool {
        self.stale == 0
    }
}
