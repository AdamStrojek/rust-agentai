//! The agent loop shared by every way of running an agent.

use super::progress::RunProgress;
use super::thinking;
use super::{AgentError, AgentEvent, AgentResult, ChatOptions, LlmError, StopReason, Usage};
use crate::convert::{FromGenai, messages_into_genai};
use crate::history::HistoryProcessor;
use crate::message::{Message, Part, Role, ToolCall, ToolResponse};
use crate::tool::{DeferredTask, DeferredTaskHandle, Tool, ToolBox, ToolOutput, ToolReturn};
use async_stream::try_stream;
use futures_util::{Stream, StreamExt, pin_mut};
use genai::Client;
use genai::chat::{ChatMessage, ChatRequest, ChatStreamEvent, JsonSpec, MessageContent, StreamEnd};
use log::{debug, trace, warn};
use schemars::{JsonSchema, schema_for};
use serde::de::DeserializeOwned;
use serde_json::{Value, from_str, json};
use std::sync::Arc;

/// Agent configuration with the overrides of one run applied.
pub(super) struct ResolvedRun {
    pub(super) client: Client,
    pub(super) system: String,
    pub(super) model: String,
    pub(super) toolbox: Option<Arc<dyn ToolBox>>,
    pub(super) max_iterations: usize,
    pub(super) chat_options: ChatOptions,
    pub(super) prompt_cache: Option<super::cache::PromptCache>,
    pub(super) history_processors: Vec<Arc<dyn HistoryProcessor>>,
    /// JSON schema of the answer for structured output, `None` for a text answer
    pub(super) response_format: Option<JsonSpec>,
    pub(super) deferred_tasks: Vec<DeferredTaskHandle>,
    /// Budget every model call is charged to
    #[cfg(feature = "budget")]
    pub(super) budget: Option<super::budget::RunBudget>,
}

/// One model call, reduced to what the loop needs.
struct Step {
    tool_calls: Vec<ToolCall>,
    /// The assistant message to store, with text, reasoning (signed thinking blocks included),
    /// provider continuation data and tool calls in the order genai gives them.
    message: Message,
    /// Text parts of the answer, empty when the model asked for tools.
    texts: Vec<String>,
    usage: Usage,
    stop_reason: Option<StopReason>,
    reasoning_content: Option<String>,
}

/// Runs the agent loop. The history is only read; the messages of this run are returned in
/// [`AgentResult::new_messages`]. With `streaming`, the model answers are streamed and text and
/// reasoning deltas are sent as events. `progress` starts with the prompt and holds the messages
/// and usage of the run, so that they survive a stream dropped halfway.
pub(super) fn run_loop<D>(
    mut run: ResolvedRun,
    history: Vec<Message>,
    progress: RunProgress,
    streaming: bool,
) -> impl Stream<Item = Result<AgentEvent<D>, AgentError>> + Send + 'static
where
    D: DeserializeOwned + JsonSchema + Send + 'static,
{
    try_stream! {
        let mut deferred_tasks = std::mem::take(&mut run.deferred_tasks);
        if let Some(prompt) = progress.lock().messages.first() {
            let media = prompt.parts.iter().filter(|part| matches!(part, Part::Media(_))).count();
            debug!("Agent Question: {} ({media} media)", prompt.text().unwrap_or_default());
        }
        #[cfg(feature = "budget")]
        let mut cost_usd = run.budget.as_ref().map(|_| 0.0);

        // Agent options, plus the response format for structured output
        let mut chat_opts = run.chat_options.to_genai();
        let is_answer_string = run.response_format.is_none();
        if let Some(format) = run.response_format.clone() {
            chat_opts = chat_opts.with_response_format(format);
        }
        if streaming {
            // Without captures the end of the stream holds no tool calls, usage or reasoning
            chat_opts = chat_opts
                .with_capture_usage(true)
                .with_capture_content(true)
                .with_capture_tool_calls(true)
                .with_capture_reasoning_content(true);
        }

        let is_checked = is_checked_model(&run.client, &run.model).await?;
        let mut has_warned = false;
        // Without processors the history does not change during the run: convert it once
        let processors = std::mem::take(&mut run.history_processors);
        let genai_history = if processors.is_empty() && !is_checked {
            messages_into_genai(history.iter().cloned())
        } else {
            Vec::new()
        };

        // Resolve the adapter once, so the cache markers follow the API the client actually
        // speaks, even when a custom resolver routes a `claude-*` model elsewhere. Without
        // caching no marker depends on the adapter, so the resolver is not called.
        let is_anthropic = if run.prompt_cache.is_some() {
            run.client
                .resolve_service_target(run.model.clone())
                .await
                .map(|target| target.model.adapter_kind == genai::adapter::AdapterKind::Anthropic)
                // On failure the system prompt stays unmarked; other adapters would
                // ignore the markers anyway
                .unwrap_or(false)
        } else {
            false
        };

        for iteration in 0..run.max_iterations {
            debug!("Agent iteration: {iteration}");
            let new_messages = {
                let mut state = progress.lock();
                state.text.clear();
                append_deferred_task_notifications(&mut deferred_tasks, &mut state.messages);
                state.messages.clone()
            };
            if iteration == 0 && new_messages.is_empty() {
                Err(AgentError::EmptyPrompt)?;
            }

            #[cfg(feature = "budget")]
            if let Some(budget) = &run.budget {
                budget.check()?;
            }
            let tools = tool_definitions(run.toolbox.as_ref())?;
            let mut stamp = None;
            let messages = if processors.is_empty() && !is_checked {
                genai_history
                    .iter()
                    .cloned()
                    .chain(messages_into_genai(new_messages))
                    .collect()
            } else {
                let messages = history.iter().cloned().chain(new_messages).collect();
                let mut messages = process_history(&processors, messages).await?;
                if is_checked {
                    let prepared = thinking::prepare(
                        &run.system,
                        tools.as_deref().unwrap_or_default(),
                        run.chat_options.extra_body.as_ref(),
                        messages,
                    );
                    if prepared.stale > 0 && !has_warned {
                        has_warned = true;
                        warn!(
                            "Thinking of {} answers is not sent: the system prompt, tools or \
                             earlier messages changed, it has no stamp, or it came after text",
                            prepared.stale
                        );
                    }
                    stamp = Some(prepared.stamp);
                    messages = prepared.messages;
                }
                messages_into_genai(messages)
            };
            let mut chat_req = ChatRequest::from_messages(messages);
            if let Some(tools) = tools {
                chat_req = chat_req.with_tools(tools.into_iter().map(Tool::into_genai));
            }
            // The tools are set first so the cache markers can land on the last tool
            match &run.prompt_cache {
                Some(cache) => {
                    super::cache::apply_cache_breakpoints(&mut chat_req, &run.system, cache, is_anthropic)
                }
                None => {
                    if !run.system.is_empty() {
                        chat_req = chat_req.with_system(run.system.clone());
                    }
                }
            }

            let mut step = if streaming {
                let mut stream = run
                    .client
                    .exec_chat_stream(&run.model, chat_req, Some(&chat_opts))
                    .await
                    .map_err(|err| AgentError::Llm(LlmError::from_genai(err)))?
                    .stream;
                let mut end = None;
                let mut order = thinking::StreamOrder::default();
                while let Some(event) = stream.next().await {
                    match event.map_err(|err| AgentError::Llm(LlmError::from_genai(err)))? {
                        ChatStreamEvent::Chunk(chunk) => {
                            order.text(&chunk.content);
                            progress.lock().text.push_str(&chunk.content);
                            yield AgentEvent::TextDelta(chunk.content)
                        }
                        ChatStreamEvent::ReasoningChunk(chunk) => {
                            yield AgentEvent::ReasoningDelta(chunk.content)
                        }
                        ChatStreamEvent::ThoughtSignatureChunk(chunk) => {
                            order.signature(&chunk.content)
                        }
                        ChatStreamEvent::ToolCallChunk(_) => order.tool_call(),
                        ChatStreamEvent::End(stream_end) => end = Some(stream_end),
                        _ => {}
                    }
                }
                // The connection was closed: what has arrived is not the whole answer
                let end = end.ok_or_else(|| AgentError::Llm(LlmError::incomplete_stream()))?;
                let mut step = step_from_stream_end(end);
                if is_checked {
                    step.message = order.restore(step.message);
                }
                step
            } else {
                exec_step(&run, chat_req, &chat_opts).await?
            };
            if let Some(stamp) = stamp {
                step.message = thinking::stamped(step.message, stamp);
            }
            #[cfg(feature = "budget")]
            if let (Some(budget), Some(cost)) = (&run.budget, cost_usd.as_mut()) {
                *cost += budget.charge(&step.usage);
            }
            progress.lock().usage += step.usage;

            // A cut-off answer is incomplete: tool arguments may be truncated JSON, and a
            // reasoning-only answer would only use up iterations
            if step.stop_reason.as_ref().is_some_and(StopReason::is_max_tokens) {
                Err(AgentError::MaxTokens { raw: step.texts.join("") })?;
            }

            // Some models return text (e.g. "Let me check...") together with tool calls; the
            // tool calls win.
            if !step.tool_calls.is_empty() {
                push_step(&progress, step.message);
                let mut fatal: Option<AgentError> = None;
                for tool_call in step.tool_calls {
                    if fatal.is_some() {
                        // The run is stopping. Every tool call still needs a response, or the
                        // provider would reject the conversation.
                        progress.lock().messages.push(Message::tool_response(ToolResponse::new(
                            &tool_call,
                            "Tool was not executed because an earlier tool call failed",
                        )));
                        continue;
                    }
                    yield AgentEvent::ToolCall(tool_call.clone());
                    progress.lock().tool_running = true;
                    let outcome = call_tool(run.toolbox.as_deref(), &tool_call).await;
                    let ToolOutcome {
                        content,
                        is_error,
                        fatal: outcome_fatal,
                        deferred,
                    } = outcome;
                    fatal = outcome_fatal;
                    {
                        let response = ToolResponse::new(&tool_call, content.clone());
                        let mut state = progress.lock();
                        state.messages.push(Message::tool_response(response));
                        state.tool_running = false;
                    }
                    yield AgentEvent::ToolResult {
                        call_id: tool_call.id,
                        tool: tool_call.name,
                        content,
                        is_error,
                    };
                    if let Some((task, handle)) = deferred {
                        deferred_tasks.push(handle);
                        yield AgentEvent::DeferredTask(task);
                    }
                }
                if let Some(err) = fatal {
                    Err(err)?;
                }
                continue;
            }

            if step.texts.is_empty() {
                if step.stop_reason == Some(StopReason::ContentFilter) {
                    Err(AgentError::ContentFilter)?;
                }
                // Nothing usable in this response (for example only reasoning), ask again
                debug!("Agent iteration {iteration}: response has no text and no tool calls");
                continue;
            }
            // Structured output may be split across several text parts
            let raw = step.texts.join("");
            debug!("Agent Answer: {raw}");
            push_step(&progress, step.message);
            let answer = parse_answer::<D>(raw, is_answer_string)?;
            let (new_messages, usage) = {
                let mut state = progress.lock();
                let messages = if streaming {
                    // A `RunProgress` the user holds keeps its copy
                    state.messages.clone()
                } else {
                    std::mem::take(&mut state.messages)
                };
                (messages, state.usage)
            };
            yield AgentEvent::Finished(AgentResult {
                answer,
                new_messages,
                usage,
                stop_reason: step.stop_reason,
                reasoning_content: step.reasoning_content,
                iterations: iteration + 1,
                deferred_tasks,
                unstarted_deferred_tasks: Vec::new(),
                #[cfg(feature = "budget")]
                cost_usd,
            });
            return;
        }

        Err(AgentError::MaxIterationsReached(run.max_iterations))?;
    }
}

/// Adds the finished answer of the model; its text is no longer an unfinished one.
fn push_step(progress: &RunProgress, message: Message) {
    let mut state = progress.lock();
    state.messages.push(message);
    state.text.clear();
}

/// Whether stale thinking has to be left out for `model`, see [`thinking`].
pub(super) async fn is_checked_model(client: &Client, model: &str) -> Result<bool, AgentError> {
    let target = client
        .resolve_service_target(model)
        .await
        .map_err(|err| AgentError::Llm(LlmError::from_genai(err)))?;
    Ok(thinking::is_checked(&target.model))
}

/// Definitions of the tools to send, `None` without a toolbox.
pub(super) fn tool_definitions(
    toolbox: Option<&Arc<dyn ToolBox>>,
) -> Result<Option<Vec<Tool>>, AgentError> {
    toolbox
        .map(|toolbox| toolbox.tools_definitions())
        .transpose()
        .map_err(|source| AgentError::Tool {
            tool: String::new(),
            source,
        })
}

/// Runs the history processors in order.
pub(super) async fn process_history(
    processors: &[Arc<dyn HistoryProcessor>],
    mut messages: Vec<Message>,
) -> Result<Vec<Message>, AgentError> {
    for processor in processors {
        messages = processor
            .process(messages)
            .await
            .map_err(AgentError::History)?;
    }
    Ok(messages)
}

/// Removes terminal deferred task handles and appends one user message with their notifications.
fn append_deferred_task_notifications(
    deferred_tasks: &mut Vec<DeferredTaskHandle>,
    new_messages: &mut Vec<Message>,
) {
    let mut notifications = Vec::new();
    deferred_tasks.retain(|handle| {
        if handle.is_consumed() {
            false
        } else if handle.is_cancelled() {
            debug!(
                "Deferred task cancelled, notifying model: {} ({})",
                handle.id, handle.tool
            );
            notifications.push(format!(
                "Deferred task {} ({}) was cancelled before completing.",
                handle.id, handle.tool
            ));
            false
        } else if handle.is_finished() {
            debug!(
                "Deferred task finished, notifying model: {} ({})",
                handle.id, handle.tool
            );
            notifications.push(format!(
                "Deferred task {} ({}) has finished.",
                handle.id, handle.tool
            ));
            false
        } else {
            true
        }
    });
    if let Some(message) = Message::deferred_task_notifications(notifications) {
        new_messages.push(message);
    }
}

/// Drives a run to the end and returns its result.
pub(super) async fn finish<D>(
    events: impl Stream<Item = Result<AgentEvent<D>, AgentError>>,
) -> Result<AgentResult<D>, AgentError> {
    pin_mut!(events);
    let mut unstarted_deferred_tasks = Vec::new();
    while let Some(event) = events.next().await {
        match event? {
            AgentEvent::DeferredTask(task) => unstarted_deferred_tasks.push(task),
            AgentEvent::Finished(mut result) => {
                result.unstarted_deferred_tasks = unstarted_deferred_tasks;
                return Ok(result);
            }
            _ => {}
        }
    }
    unreachable!("the agent loop ends with a result or an error")
}

/// Sends one request to the model.
async fn exec_step(
    run: &ResolvedRun,
    chat_req: ChatRequest,
    chat_opts: &genai::chat::ChatOptions,
) -> Result<Step, AgentError> {
    let resp = run
        .client
        .exec_chat(&run.model, chat_req, Some(chat_opts))
        .await
        .map_err(|err| AgentError::Llm(LlmError::from_genai(err)))?;
    let tool_calls: Vec<ToolCall> = resp
        .tool_calls()
        .into_iter()
        .cloned()
        .map(ToolCall::from_genai)
        .collect();
    let usage = Usage::from_genai(&resp.usage);
    let stop_reason = resp.stop_reason.clone().map(StopReason::from_genai);
    let reasoning_content = resp.reasoning_content.clone();
    let (message, texts) =
        assistant_message(Some(resp.content), reasoning_content.clone(), &tool_calls);
    Ok(Step {
        tool_calls,
        message,
        texts,
        usage,
        stop_reason,
        reasoning_content,
    })
}

/// The assistant message of one model answer and, for an answer without tool calls, its text
/// parts. The message keeps every part genai captured (signed thinking blocks, provider data,
/// text, tool calls) in its order, as `into_assistant_message_for_tool_use` does for tool calls,
/// so that a final answer can be sent back with its thinking. Without captured content, the tool
/// calls alone keep the conversation valid.
fn assistant_message(
    content: Option<MessageContent>,
    reasoning_content: Option<String>,
    tool_calls: &[ToolCall],
) -> (Message, Vec<String>) {
    let Some(content) = content else {
        let parts = tool_calls.iter().cloned().map(Part::ToolCall).collect();
        return (Message::new(Role::Assistant, parts), Vec::new());
    };
    let texts = if tool_calls.is_empty() {
        content.texts().into_iter().map(str::to_string).collect()
    } else {
        Vec::new()
    };
    let contains_reasoning = content.contains_reasoning_content();
    let mut message = ChatMessage::assistant(content);
    if !contains_reasoning {
        message = message.with_reasoning_content(reasoning_content);
    }
    (Message::from_genai(message), texts)
}

/// Builds a step from the end of a streamed answer.
fn step_from_stream_end(end: StreamEnd) -> Step {
    let tool_calls: Vec<ToolCall> = end
        .captured_tool_calls()
        .map(|calls| {
            calls
                .into_iter()
                .cloned()
                .map(ToolCall::from_genai)
                .collect()
        })
        .unwrap_or_default();
    let usage = end
        .captured_usage
        .as_ref()
        .map(Usage::from_genai)
        .unwrap_or_default();
    let stop_reason = end.captured_stop_reason.clone().map(StopReason::from_genai);
    let reasoning_content = end.captured_reasoning_content.clone();
    let (message, texts) =
        assistant_message(end.captured_content, reasoning_content.clone(), &tool_calls);
    Step {
        tool_calls,
        message,
        texts,
        usage,
        stop_reason,
        reasoning_content,
    }
}

/// What a tool call produced.
struct ToolOutcome {
    /// Sent to the model as the tool result.
    content: ToolOutput,
    is_error: bool,
    /// Set for a fatal error: the run stops once every tool call has a response.
    fatal: Option<AgentError>,
    /// Set when the tool returned [`ToolReturn::Deferred`].
    deferred: Option<(DeferredTask, DeferredTaskHandle)>,
}

impl ToolOutcome {
    fn recoverable(content: String) -> Self {
        Self {
            content: content.into(),
            is_error: true,
            fatal: None,
            deferred: None,
        }
    }
}

async fn call_tool(toolbox: Option<&dyn ToolBox>, tool_call: &ToolCall) -> ToolOutcome {
    trace!(
        "Tool request: {} with arguments: {}",
        tool_call.name, tool_call.arguments
    );
    let Some(toolbox) = toolbox else {
        debug!(
            "Model requested tool '{}' but no toolbox was provided",
            tool_call.name
        );
        return ToolOutcome::recoverable(format!(
            "Tool '{}' is not available: no tools were provided",
            tool_call.name
        ));
    };
    match toolbox.call_tool(tool_call).await {
        Ok(ToolReturn::Done(result)) => {
            trace!(
                "Tool result: {} ({} media)",
                result.text().unwrap_or_default(),
                result.media().len()
            );
            ToolOutcome {
                content: result,
                is_error: false,
                fatal: None,
                deferred: None,
            }
        }
        Ok(ToolReturn::Deferred { message, task }) => {
            trace!("Tool deferred: {message}");
            let (deferred, handle) = DeferredTask::new(tool_call, task);
            ToolOutcome {
                content: format!("{message}\nDeferred task ID: {}", deferred.id).into(),
                is_error: false,
                fatal: None,
                deferred: Some((deferred, handle)),
            }
        }
        Err(err) if err.is_recoverable() => {
            // Recoverable errors go back to the model, so it can react to them. Some MCP
            // servers return important information as errors.
            trace!("Tool error: {err}");
            ToolOutcome::recoverable(err.to_string())
        }
        Err(source) => {
            // Retrying cannot help, so the run stops
            debug!("Fatal error in tool '{}': {source}", tool_call.name);
            ToolOutcome {
                content: format!("Tool failed: {source}").into(),
                is_error: true,
                fatal: Some(AgentError::Tool {
                    tool: tool_call.name.clone(),
                    source,
                }),
                deferred: None,
            }
        }
    }
}

/// JSON schema of `D` as a response format.
pub(super) fn response_format<D: JsonSchema>() -> Result<JsonSpec, AgentError> {
    let mut response_schema =
        serde_json::to_value(schema_for!(D)).map_err(|err| AgentError::Schema(err.to_string()))?;
    let obj = response_schema.as_object_mut().ok_or_else(|| {
        AgentError::Schema("JSON schema of the answer type is not an object".to_string())
    })?;
    // Schemars attaches additional fields and not every LLM accepts them (Gemini)
    obj.remove("$schema");
    obj.remove("title");
    Ok(JsonSpec::new("ResponseFormat", json!(obj)))
}

fn parse_answer<D: DeserializeOwned>(raw: String, is_answer_string: bool) -> Result<D, AgentError> {
    let resp = if is_answer_string {
        // `D: DeserializeOwned` cannot be returned as a `String` directly, so the text is
        // quoted as a JSON string and deserialized back.
        Value::String(raw.clone()).to_string()
    } else {
        raw.clone()
    };
    from_str(&resp).map_err(|source| AgentError::InvalidAnswer { raw, source })
}
