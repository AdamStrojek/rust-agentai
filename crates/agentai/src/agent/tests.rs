use super::*;
use crate::Conversation;
use crate::listener::{EventListener, ListenerError, Printer, RunEvent};
use crate::message::{Message, Part, Role, ToolCall};
use crate::tool::{Tool, ToolOutput, ToolResult, ToolReturn};
use async_trait::async_trait;
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Minimal OpenAI-compatible server that replays canned responses and records requests.
struct MockLlm {
    base_url: String,
    /// Bodies of the requests
    requests: Arc<Mutex<Vec<String>>>,
    responses: Arc<Mutex<VecDeque<(u16, String)>>>,
    /// Request line and headers of the requests
    heads: Arc<Mutex<Vec<String>>>,
}

impl MockLlm {
    async fn start(responses: Vec<(u16, String)>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base_url = format!("http://{}/v1/", listener.local_addr().unwrap());
        let responses = Arc::new(Mutex::new(VecDeque::from(responses)));
        let requests = Arc::new(Mutex::new(Vec::new()));
        let recorded = requests.clone();
        let queue = responses.clone();
        let heads = Arc::new(Mutex::new(Vec::new()));
        let recorded_heads = heads.clone();
        tokio::spawn(async move {
            loop {
                let (mut socket, _) = listener.accept().await.unwrap();
                let queue = queue.clone();
                let recorded = recorded.clone();
                let recorded_heads = recorded_heads.clone();
                tokio::spawn(async move {
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 4096];
                    let (head, body) = loop {
                        let n = socket.read(&mut chunk).await.unwrap();
                        if n == 0 {
                            return;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        let text = String::from_utf8_lossy(&buf).to_string();
                        if let Some((head, body)) = text.split_once("\r\n\r\n") {
                            let len = head
                                .lines()
                                .find_map(|l| {
                                    l.to_ascii_lowercase()
                                        .strip_prefix("content-length:")
                                        .map(|v| v.trim().parse::<usize>().unwrap())
                                })
                                .unwrap_or(0);
                            if body.len() >= len {
                                break (head.to_string(), body.to_string());
                            }
                        }
                    };
                    recorded_heads.lock().unwrap().push(head);
                    recorded.lock().unwrap().push(body);
                    let (status, payload) = queue
                        .lock()
                        .unwrap()
                        .pop_front()
                        .expect("mock LLM has no more responses");
                    let content_type =
                        if payload.starts_with("data:") || payload.starts_with("event:") {
                            "text/event-stream"
                        } else {
                            "application/json"
                        };
                    let response = format!(
                        "HTTP/1.1 {status} Mock\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{payload}",
                        payload.len()
                    );
                    socket.write_all(response.as_bytes()).await.unwrap();
                    let _ = socket.shutdown().await;
                });
            }
        });
        Self {
            base_url,
            requests,
            responses,
            heads,
        }
    }

    fn agent(&self) -> Agent {
        Agent::from_client(openai_client(&self.base_url), "m", "system")
    }

    /// Agent that speaks the Anthropic Messages API to the mock.
    fn anthropic_agent(&self) -> Agent {
        let client = client_for(genai::adapter::AdapterKind::Anthropic, &self.base_url);
        Agent::from_client(client, "m", "system")
    }

    fn requests(&self) -> Vec<String> {
        self.requests.lock().unwrap().clone()
    }

    fn push_response(&self, response: (u16, String)) {
        self.responses.lock().unwrap().push_back(response);
    }

    /// Request line and headers of the request at `index`, header names in lower case.
    fn head(&self, index: usize) -> String {
        self.heads.lock().unwrap()[index].to_ascii_lowercase()
    }
}

/// Client that sends every model name to `base_url` with the OpenAI Chat Completions API.
fn openai_client(base_url: &str) -> Client {
    client_for(genai::adapter::AdapterKind::OpenAI, base_url)
}

/// Client that sends every model name to `base_url` with the API of `kind`.
fn client_for(kind: genai::adapter::AdapterKind, base_url: &str) -> Client {
    use genai::resolver::{AuthData, Endpoint};
    crate::tls::install_crypto_provider();
    Client::builder()
        .with_adapter_kind(kind)
        .append_provider_config(
            kind,
            (
                Endpoint::from_owned(base_url.to_string()),
                AuthData::from_single("test-key"),
            ),
        )
        .build()
        .unwrap()
}

fn text_reply(text: &str) -> (u16, String) {
    let body = json!({
        "id": "1", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": text },
            "finish_reason": "stop"
        }],
        "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
    });
    (200, body.to_string())
}

fn tool_call_reply() -> (u16, String) {
    let body = json!({
        "id": "1", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "echo", "arguments": "{}" }
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
    });
    (200, body.to_string())
}

/// Anthropic Messages API reply: one text block, no tool calls.
fn anthropic_text_reply(text: &str) -> (u16, String) {
    let body = json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
        "content": [{ "type": "text", "text": text }],
        "stop_reason": "end_turn",
        "usage": { "input_tokens": 1, "output_tokens": 1 }
    });
    (200, body.to_string())
}

/// Anthropic Messages API reply: one `echo` tool call, no text.
fn anthropic_tool_call_reply() -> (u16, String) {
    let body = json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
        "content": [{ "type": "tool_use", "id": "call_1", "name": "echo", "input": {} }],
        "stop_reason": "tool_use",
        "usage": { "input_tokens": 1, "output_tokens": 1 }
    });
    (200, body.to_string())
}

/// Toolbox with one tool, `echo`, that always fails with the error produced by `make_error`.
struct FailingToolBox {
    make_error: fn() -> ToolError,
}

#[async_trait]
impl ToolBox for FailingToolBox {
    fn tools_definitions(&self) -> Result<Vec<Tool>, ToolError> {
        Ok(vec![Tool::new("echo")])
    }

    async fn call_tool(&self, _call: &ToolCall) -> ToolResult<ToolReturn> {
        Err((self.make_error)())
    }
}

#[tokio::test]
async fn recoverable_tool_error_lets_the_model_retry() {
    let llm = MockLlm::start(vec![tool_call_reply(), text_reply("recovered")]).await;
    let toolbox = FailingToolBox {
        make_error: || ToolError::InvalidArguments("timezone is unknown".to_string()),
    };

    let result: AgentResult<String> = llm
        .agent()
        .with_toolbox(toolbox)
        .run("question")
        .await
        .unwrap();

    assert_eq!(result.answer, "recovered");
    assert_eq!(result.iterations, 2);
    let requests = llm.requests();
    assert_eq!(requests.len(), 2);
    // The second request carries the tool error as the tool result
    assert!(requests[1].contains("invalid arguments: timezone is unknown"));
}

/// Tool call reply with these raw arguments, exactly as the model sends them on the wire.
fn raw_tool_call_reply(raw_arguments: &str) -> (u16, String) {
    let body = json!({
        "id": "1", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "echo", "arguments": raw_arguments }
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
    });
    (200, body.to_string())
}

/// The same as [`raw_tool_call_reply`], streamed.
fn streamed_raw_tool_call_reply(raw_arguments: &str) -> (u16, String) {
    sse(vec![
        sse_chunk(
            json!({ "role": "assistant", "tool_calls": [{
                "index": 0, "id": "call_1", "type": "function",
                "function": { "name": "echo", "arguments": raw_arguments }
            }]}),
            None,
        ),
        sse_chunk(json!({}), Some("tool_calls")),
        sse_usage(),
    ])
}

/// The arguments of the tool calls the request at `index` sends, as the provider reads them:
/// OpenAI-compatible APIs carry them as a JSON string that must parse into a JSON object.
/// `None` is what a provider rejecting the request sees.
fn sent_tool_call_arguments(llm: &MockLlm, index: usize) -> Vec<Option<Value>> {
    request_json(llm, index)["messages"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|m| m["role"] == json!("assistant"))
        .flat_map(|m| m["tool_calls"].as_array().into_iter().flatten())
        .map(|call| {
            call["function"]["arguments"]
                .as_str()
                .and_then(|text| serde_json::from_str(text).ok())
        })
        .collect()
}

/// The model sends arguments that are not JSON at all. genai keeps them as a string, and
/// providers reject the whole request when they go back as one; the request must carry an
/// object, while the run's messages keep what the model sent.
#[tokio::test]
async fn streamed_invalid_tool_call_arguments_are_sent_as_an_object() {
    let llm = MockLlm::start(vec![
        streamed_raw_tool_call_reply(r#"{"item": Infinity, "start": 18.7}"#),
        streamed_text_reply(&["done"]),
    ])
    .await;
    let toolbox = FailingToolBox {
        make_error: || ToolError::Failed("bad arguments".to_string()),
    };

    let result: AgentResult<String> = llm
        .agent()
        .with_toolbox(toolbox)
        .run_stream::<String>("question")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();

    assert_eq!(result.answer, "done");
    assert_eq!(result.iterations, 2);
    assert_eq!(sent_tool_call_arguments(&llm, 1), [Some(json!({}))]);
    let call = result
        .new_messages
        .iter()
        .flat_map(|m| &m.parts)
        .find_map(|part| match part {
            Part::ToolCall(call) => Some(call),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        call.arguments,
        json!(r#"{"item": Infinity, "start": 18.7}"#)
    );
}

/// The same in the non-streaming mode. genai's non-streaming parser fails the whole reply
/// when the arguments do not parse as JSON, so the closest case that reaches us is one
/// that parses but is not an object.
#[tokio::test]
async fn non_object_tool_call_arguments_are_sent_as_an_object() {
    let llm = MockLlm::start(vec![raw_tool_call_reply("[1, 2]"), text_reply("done")]).await;
    let toolbox = FailingToolBox {
        make_error: || ToolError::Failed("bad arguments".to_string()),
    };

    let result: AgentResult<String> = llm
        .agent()
        .with_toolbox(toolbox)
        .run("question")
        .await
        .unwrap();

    assert_eq!(result.answer, "done");
    assert_eq!(result.iterations, 2);
    assert_eq!(sent_tool_call_arguments(&llm, 1), [Some(json!({}))]);
    let call = result
        .new_messages
        .iter()
        .flat_map(|m| &m.parts)
        .find_map(|part| match part {
            Part::ToolCall(call) => Some(call),
            _ => None,
        })
        .unwrap();
    assert_eq!(call.arguments, json!([1, 2]));
}

#[tokio::test]
async fn tool_calls_from_a_stored_conversation_are_sent_as_objects() {
    // A conversation stored earlier keeps the arguments the model sent; a string among them
    // must not poison the next request
    let llm = MockLlm::start(vec![text_reply("done")]).await;
    let history = vec![Message::new(
        Role::Assistant,
        vec![Part::ToolCall(ToolCall::new(
            "call_1",
            "echo",
            json!(r#"{"item": Infinity}"#),
        ))],
    )];

    let result: AgentResult<String> = llm
        .agent()
        .with_toolbox(EchoToolBox)
        .run("question")
        .with_history(&history)
        .await
        .unwrap();

    assert_eq!(result.answer, "done");
    assert_eq!(sent_tool_call_arguments(&llm, 0), [Some(json!({}))]);
}

#[tokio::test]
async fn fatal_tool_error_ends_the_run() {
    let llm = MockLlm::start(vec![tool_call_reply()]).await;
    let toolbox = FailingToolBox {
        make_error: || ToolError::Configuration("missing API key".to_string()),
    };

    let err = llm
        .agent()
        .with_toolbox(toolbox)
        .run::<String>("question")
        .await
        .unwrap_err();

    match err {
        AgentError::Tool { tool, source } => {
            assert_eq!(tool, "echo");
            assert!(matches!(source, ToolError::Configuration(_)));
            assert!(!source.is_recoverable());
        }
        other => panic!("expected AgentError::Tool, got {other:?}"),
    }
    // The run stopped: the model was not asked again
    assert_eq!(llm.requests().len(), 1);
}

#[tokio::test]
async fn invalid_answer_keeps_the_raw_text() {
    #[derive(Deserialize, JsonSchema, Debug)]
    struct Answer {
        #[allow(dead_code)]
        number: u32,
    }
    let llm = MockLlm::start(vec![text_reply("not json at all")]).await;

    let err = llm.agent().run::<Answer>("question").await.unwrap_err();

    match err {
        AgentError::InvalidAnswer { raw, .. } => assert_eq!(raw, "not json at all"),
        other => panic!("expected AgentError::InvalidAnswer, got {other:?}"),
    }
}

#[tokio::test]
async fn running_out_of_iterations_is_reported() {
    let llm = MockLlm::start(vec![tool_call_reply(); 5]).await;
    let toolbox = FailingToolBox {
        make_error: || ToolError::Failed("still broken".to_string()),
    };

    let err = llm
        .agent()
        .with_toolbox(toolbox)
        .run::<String>("question")
        .await
        .unwrap_err();

    assert!(matches!(err, AgentError::MaxIterationsReached(5)));
}

#[tokio::test]
async fn provider_errors_know_if_they_are_transient() {
    let llm = MockLlm::start(vec![
        (502, r#"{"error":"bad gateway"}"#.to_string()),
        (401, r#"{"error":"unauthorized"}"#.to_string()),
    ])
    .await;

    let err = llm.agent().run::<String>("q").await.unwrap_err();
    assert!(matches!(err, AgentError::Llm(_)));
    assert!(err.is_transient());

    let err = llm.agent().run::<String>("q").await.unwrap_err();
    assert!(matches!(err, AgentError::Llm(_)));
    assert!(!err.is_transient());
}

#[test]
fn recoverable_and_fatal_tool_errors() {
    assert!(ToolError::NotFound("x".into()).is_recoverable());
    assert!(ToolError::InvalidArguments("x".into()).is_recoverable());
    assert!(ToolError::Failed("x".into()).is_recoverable());
    assert!(!ToolError::Configuration("x".into()).is_recoverable());
    assert!(!ToolError::fatal("x").is_recoverable());
}

fn request_json(llm: &MockLlm, index: usize) -> Value {
    serde_json::from_str(&llm.requests()[index]).unwrap()
}

#[tokio::test]
async fn max_iterations_can_be_configured() {
    let llm = MockLlm::start(vec![tool_call_reply(); 2]).await;
    let toolbox = FailingToolBox {
        make_error: || ToolError::Failed("still broken".to_string()),
    };

    let err = llm
        .agent()
        .with_max_iterations(2)
        .with_toolbox(toolbox)
        .run::<String>("question")
        .await
        .unwrap_err();

    assert!(matches!(err, AgentError::MaxIterationsReached(2)));
    assert_eq!(llm.requests().len(), 2);
}

#[tokio::test]
async fn zero_iterations_do_not_call_the_model() {
    let llm = MockLlm::start(vec![]).await;

    let err = llm
        .agent()
        .with_max_iterations(0)
        .run::<String>("question")
        .await
        .unwrap_err();

    assert!(matches!(err, AgentError::MaxIterationsReached(0)));
    assert!(llm.requests().is_empty());
}

#[tokio::test]
async fn chat_options_are_sent_with_every_request() {
    let llm = MockLlm::start(vec![text_reply("hi")]).await;
    let options = ChatOptions::default()
        .with_temperature(0.7)
        .with_max_tokens(123)
        .with_tool_choice(ToolChoice::Required);

    let _: AgentResult<String> = llm
        .agent()
        .with_chat_options(options)
        .run("question")
        .await
        .unwrap();

    let request = request_json(&llm, 0);
    assert_eq!(request["temperature"], json!(0.7));
    let max_tokens = request
        .get("max_tokens")
        .or_else(|| request.get("max_completion_tokens"));
    assert_eq!(max_tokens, Some(&json!(123)));
    assert_eq!(request["tool_choice"], json!("required"));
}

#[tokio::test]
async fn structured_output_keeps_custom_options() {
    #[derive(Deserialize, JsonSchema)]
    #[allow(dead_code)]
    struct Answer {
        value: u32,
    }

    let llm = MockLlm::start(vec![text_reply(r#"{"value": 7}"#)]).await;

    let result: AgentResult<Answer> = llm
        .agent()
        .with_chat_options(ChatOptions::default().with_temperature(0.0))
        .run("question")
        .await
        .unwrap();

    assert_eq!(result.answer.value, 7);
    let request = request_json(&llm, 0);
    assert_eq!(request["temperature"], json!(0.0));
    assert!(request.get("response_format").is_some());
}

struct StrictTools;

#[crate::tool::toolbox]
impl StrictTools {
    /// Strict echo.
    #[tool(strict)]
    fn strict_echo(
        &self,
        /// Text to echo
        text: String,
    ) -> ToolResult {
        Ok(text)
    }

    /// Plain echo.
    #[tool]
    fn plain_echo(
        &self,
        /// Text to echo
        text: String,
    ) -> ToolResult {
        Ok(text)
    }
}

#[tokio::test]
async fn strict_tools_are_sent_as_strict() {
    let llm = MockLlm::start(vec![text_reply("hi")]).await;

    let _: AgentResult<String> = llm
        .agent()
        .with_toolbox(StrictTools)
        .run("question")
        .await
        .unwrap();

    let request = request_json(&llm, 0);
    let tools = request["tools"].as_array().unwrap();
    let function = |name: &str| {
        tools
            .iter()
            .map(|t| &t["function"])
            .find(|f| f["name"] == json!(name))
            .unwrap()
            .clone()
    };

    let strict = function("strict_echo");
    assert_eq!(strict["strict"], json!(true));
    assert_eq!(strict["parameters"]["additionalProperties"], json!(false));
    assert_eq!(strict["parameters"]["required"], json!(["text"]));
    assert_eq!(function("plain_echo")["strict"], json!(false));
}

/// Toolbox with one tool, `echo`, that returns "echoed".
struct EchoToolBox;

#[async_trait]
impl ToolBox for EchoToolBox {
    fn tools_definitions(&self) -> Result<Vec<Tool>, ToolError> {
        Ok(vec![Tool::new("echo")])
    }

    async fn call_tool(&self, _call: &ToolCall) -> ToolResult<ToolReturn> {
        Ok("echoed".into())
    }
}

/// Toolbox with one tool, `echo`, that returns text and an image.
struct ImageToolBox;

#[async_trait]
impl ToolBox for ImageToolBox {
    fn tools_definitions(&self) -> Result<Vec<Tool>, ToolError> {
        Ok(vec![Tool::new("echo")])
    }

    async fn call_tool(&self, _call: &ToolCall) -> ToolResult<ToolReturn> {
        Ok(ToolOutput::from_text("image-1.png")
            .with_media(crate::Media::from_base64("image/png", "aGk="))
            .into())
    }
}

#[tokio::test]
async fn tool_images_reach_openai_compatible_models_as_user_attachments() {
    let llm = MockLlm::start(vec![tool_call_reply(), text_reply("done")]).await;

    let result: AgentResult<String> = llm
        .agent()
        .with_toolbox(ImageToolBox)
        .run("question")
        .await
        .unwrap();

    // The OpenAI chat API takes no images in tool results: the text goes in the tool message
    // and the image in a user message right after it
    let messages = request_json(&llm, 1)["messages"]
        .as_array()
        .unwrap()
        .clone();
    let tool_index = messages
        .iter()
        .position(|m| m["role"] == json!("tool"))
        .unwrap();
    assert_eq!(messages[tool_index]["content"], json!("image-1.png"));
    let attachment = &messages[tool_index + 1];
    assert_eq!(attachment["role"], json!("user"));
    let image_urls: Vec<&Value> = attachment["content"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|part| part["type"] == json!("image_url"))
        .map(|part| &part["image_url"]["url"])
        .collect();
    assert_eq!(image_urls, [&json!("data:image/png;base64,aGk=")]);
    // The run's messages keep the image, for providers that accept it and for the caller
    let response = result
        .new_messages
        .iter()
        .flat_map(|m| &m.parts)
        .find_map(|part| match part {
            crate::Part::ToolResponse(response) => Some(response),
            _ => None,
        })
        .unwrap();
    assert_eq!(
        response.content,
        ToolOutput::from_text("image-1.png")
            .with_media(crate::Media::from_base64("image/png", "aGk="))
            .parts
    );
}

fn sse(chunks: Vec<Value>) -> (u16, String) {
    let mut body = String::new();
    for chunk in chunks {
        body.push_str(&format!("data: {chunk}\n\n"));
    }
    body.push_str("data: [DONE]\n\n");
    (200, body)
}

fn sse_chunk(delta: Value, finish_reason: Option<&str>) -> Value {
    json!({
        "id": "1", "object": "chat.completion.chunk", "created": 0, "model": "m",
        "choices": [{ "index": 0, "delta": delta, "finish_reason": finish_reason }]
    })
}

fn sse_usage() -> Value {
    json!({
        "id": "1", "object": "chat.completion.chunk", "created": 0, "model": "m",
        "choices": [],
        "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
    })
}

fn streamed_text_reply(parts: &[&str]) -> (u16, String) {
    let mut chunks: Vec<Value> = parts
        .iter()
        .map(|part| sse_chunk(json!({ "role": "assistant", "content": part }), None))
        .collect();
    chunks.push(sse_chunk(json!({}), Some("stop")));
    chunks.push(sse_usage());
    sse(chunks)
}

fn streamed_tool_call_reply() -> (u16, String) {
    sse(vec![
        sse_chunk(
            json!({ "role": "assistant", "tool_calls": [{
                "index": 0, "id": "call_1", "type": "function",
                "function": { "name": "echo", "arguments": "" }
            }]}),
            None,
        ),
        sse_chunk(
            json!({ "tool_calls": [{ "index": 0, "function": { "arguments": "{}" } }]}),
            None,
        ),
        sse_chunk(json!({}), Some("tool_calls")),
        sse_usage(),
    ])
}

fn truncated_reply(text: &str) -> (u16, String) {
    let body = json!({
        "id": "1", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": text },
            "finish_reason": "length"
        }],
        "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
    });
    (200, body.to_string())
}

/// Messages as JSON, to compare them.
fn messages_json(messages: &[Message]) -> Value {
    serde_json::to_value(messages).unwrap()
}

#[tokio::test]
async fn run_returns_only_the_new_messages() {
    let llm = MockLlm::start(vec![tool_call_reply(), text_reply("done")]).await;
    let history = vec![
        Message::user("earlier question"),
        Message::assistant("earlier answer"),
    ];

    let result: AgentResult<String> = llm
        .agent()
        .with_toolbox(EchoToolBox)
        .run("question")
        .with_history(&history)
        .await
        .unwrap();

    assert_eq!(result.answer, "done");
    // prompt, assistant tool call, tool response, final answer
    assert_eq!(result.new_messages.len(), 4);
    let new = messages_json(&result.new_messages);
    assert!(!new.to_string().contains("earlier"));
    assert!(!new.to_string().contains("\"system\""));
    assert_eq!(result.usage.total_tokens, 4);
    assert_eq!(result.iterations, 2);
    assert!(matches!(result.stop_reason, Some(StopReason::Completed)));

    // The request carries the system prompt and the history before the prompt
    let messages = request_json(&llm, 0)["messages"].clone();
    assert_eq!(messages[0]["role"], json!("system"));
    assert_eq!(messages[0]["content"], json!("system"));
    assert_eq!(messages[1]["content"], json!("earlier question"));
    assert_eq!(messages[2]["content"], json!("earlier answer"));
    assert_eq!(messages[3]["content"], json!("question"));
}

#[tokio::test]
async fn appended_messages_continue_the_conversation() {
    let llm = MockLlm::start(vec![text_reply("first"), text_reply("second")]).await;
    let agent = llm.agent();
    let mut history = Vec::new();

    let result: AgentResult<String> = agent.run("one").with_history(&history).await.unwrap();
    history.extend(result.new_messages);
    let result: AgentResult<String> = agent.run("two").with_history(&history).await.unwrap();
    history.extend(result.new_messages);

    assert_eq!(history.len(), 4);
    let contents: Vec<Value> = request_json(&llm, 1)["messages"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| m["content"].clone())
        .collect();
    assert_eq!(
        contents,
        vec![json!("system"), json!("one"), json!("first"), json!("two")]
    );
}

#[tokio::test]
async fn run_options_replace_the_agent_settings() {
    let llm = MockLlm::start(vec![tool_call_reply(), text_reply("unused")]).await;
    let toolbox = FailingToolBox {
        make_error: || ToolError::Failed("still broken".to_string()),
    };

    let err = llm
        .agent()
        .run::<String>("question")
        .with_options(
            RunOptions::default()
                .with_model("other-model")
                .with_max_iterations(1)
                .with_toolbox(toolbox),
        )
        .await
        .unwrap_err();

    assert!(matches!(err, AgentError::MaxIterationsReached(1)));
    let request = request_json(&llm, 0);
    assert_eq!(request["model"], json!("other-model"));
    assert_eq!(request["tools"][0]["function"]["name"], json!("echo"));
}

#[tokio::test]
async fn a_run_without_a_model_fails_before_calling_the_model() {
    let agent = Agent::default();

    let err = agent.run::<String>("question").await.unwrap_err();
    assert!(matches!(err, AgentError::MissingModel));
    let err = agent.run_stream::<String>("question").await.err().unwrap();
    assert!(matches!(err, AgentError::MissingModel));
}

#[tokio::test]
async fn truncated_answer_is_reported() {
    let llm = MockLlm::start(vec![truncated_reply(r#"{"value":"#)]).await;

    let err = llm.agent().run::<String>("question").await.unwrap_err();

    match err {
        AgentError::MaxTokens { raw } => assert_eq!(raw, r#"{"value":"#),
        other => panic!("expected AgentError::MaxTokens, got {other:?}"),
    }
}

#[tokio::test]
async fn stream_sends_deltas_tool_events_and_the_result() {
    use futures_util::StreamExt;

    let llm = MockLlm::start(vec![
        streamed_tool_call_reply(),
        streamed_text_reply(&["Hel", "lo"]),
    ])
    .await;

    let mut stream = llm
        .agent()
        .with_toolbox(EchoToolBox)
        .run_stream::<String>("question")
        .await
        .unwrap();
    let mut events = Vec::new();
    let mut result = None;
    while let Some(event) = stream.next().await {
        match event.unwrap() {
            AgentEvent::TextDelta(text) => events.push(format!("text:{text}")),
            AgentEvent::ToolCall(call) => events.push(format!("call:{}", call.name)),
            AgentEvent::ToolResult {
                tool,
                content,
                is_error,
                ..
            } => events.push(format!("result:{tool}:{content}:{is_error}")),
            AgentEvent::Finished(res) => result = Some(res),
            other => panic!("unexpected event {other:?}"),
        }
    }

    assert_eq!(
        events,
        vec![
            "call:echo",
            "result:echo:echoed:false",
            "text:Hel",
            "text:lo"
        ]
    );
    let result = result.expect("the stream ends with Finished");
    assert_eq!(result.answer, "Hello");
    assert_eq!(result.new_messages.len(), 4);
    assert_eq!(result.usage.total_tokens, 4);
    assert_eq!(request_json(&llm, 0)["stream"], json!(true));
}

/// Anthropic SSE reply: one signed thinking block, then the text answer, no tool calls.
fn anthropic_streamed_thinking_reply(
    thinking_text: &str,
    signature: &str,
    text: &str,
) -> (u16, String) {
    anthropic_stream(
        &[
            thinking(thinking_text, signature),
            json!({ "type": "text", "text": text }),
        ],
        "end_turn",
    )
}

/// Anthropic SSE reply with these content blocks, each sent in one delta per field.
fn anthropic_stream(blocks: &[Value], stop_reason: &str) -> (u16, String) {
    let mut events = vec![json!({ "type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "model": "m", "content": [],
        "usage": { "input_tokens": 1, "output_tokens": 1 }
    }})];
    for (index, block) in blocks.iter().enumerate() {
        let (start, deltas) = match block["type"].as_str().unwrap() {
            "thinking" => (
                json!({ "type": "thinking", "thinking": "", "signature": "" }),
                vec![
                    json!({ "type": "thinking_delta", "thinking": block["thinking"] }),
                    json!({ "type": "signature_delta", "signature": block["signature"] }),
                ],
            ),
            "text" => (
                json!({ "type": "text", "text": "" }),
                vec![json!({ "type": "text_delta", "text": block["text"] })],
            ),
            "tool_use" => (
                json!({ "type": "tool_use", "id": block["id"], "name": block["name"], "input": {} }),
                vec![
                    json!({ "type": "input_json_delta", "partial_json": block["input"].to_string() }),
                ],
            ),
            other => panic!("unexpected block {other}"),
        };
        events
            .push(json!({ "type": "content_block_start", "index": index, "content_block": start }));
        events.extend(
            deltas.into_iter().map(
                |delta| json!({ "type": "content_block_delta", "index": index, "delta": delta }),
            ),
        );
        events.push(json!({ "type": "content_block_stop", "index": index }));
    }
    events.push(
        json!({ "type": "message_delta", "delta": { "stop_reason": stop_reason },
        "usage": { "output_tokens": 2 } }),
    );
    events.push(json!({ "type": "message_stop" }));
    let body = events
        .iter()
        .map(|event| {
            format!(
                "event: {}\ndata: {event}\n\n",
                event["type"].as_str().unwrap()
            )
        })
        .collect();
    (200, body)
}

/// Anthropic SSE body from typed events, the shape the Anthropic API streams.
fn anthropic_sse(events: Vec<(&str, Value)>) -> (u16, String) {
    let mut body = String::new();
    for (event, data) in events {
        body.push_str(&format!("event: {event}\ndata: {data}\n\n"));
    }
    (200, body)
}

fn anthropic_sse_message_start() -> (&'static str, Value) {
    (
        "message_start",
        json!({ "type": "message_start", "message": {
            "id": "msg_1", "type": "message", "role": "assistant", "model": "m", "content": [],
            "usage": { "input_tokens": 1, "output_tokens": 1 }
        }}),
    )
}

/// Anthropic SSE reply: one `echo` tool call, streamed as Anthropic streams tools.
fn anthropic_streamed_tool_call_reply() -> (u16, String) {
    anthropic_sse(vec![
        anthropic_sse_message_start(),
        (
            "content_block_start",
            json!({ "type": "content_block_start", "index": 0,
                "content_block": { "type": "tool_use", "id": "call_1", "name": "echo", "input": {} } }),
        ),
        (
            "content_block_delta",
            json!({ "type": "content_block_delta", "index": 0,
                "delta": { "type": "input_json_delta", "partial_json": "{}" } }),
        ),
        (
            "content_block_stop",
            json!({ "type": "content_block_stop", "index": 0 }),
        ),
        (
            "message_delta",
            json!({ "type": "message_delta", "delta": { "stop_reason": "tool_use" },
                "usage": { "output_tokens": 1 } }),
        ),
        ("message_stop", json!({ "type": "message_stop" })),
    ])
}

/// Anthropic SSE reply: one text block, no tool calls.
fn anthropic_streamed_text_reply(text: &str) -> (u16, String) {
    anthropic_sse(vec![
        anthropic_sse_message_start(),
        (
            "content_block_start",
            json!({ "type": "content_block_start", "index": 0,
                "content_block": { "type": "text", "text": "" } }),
        ),
        (
            "content_block_delta",
            json!({ "type": "content_block_delta", "index": 0,
                "delta": { "type": "text_delta", "text": text } }),
        ),
        (
            "content_block_stop",
            json!({ "type": "content_block_stop", "index": 0 }),
        ),
        (
            "message_delta",
            json!({ "type": "message_delta", "delta": { "stop_reason": "end_turn" },
                "usage": { "output_tokens": 1 } }),
        ),
        ("message_stop", json!({ "type": "message_stop" })),
    ])
}

#[tokio::test]
async fn streamed_final_answer_keeps_its_signed_thinking() {
    let llm = MockLlm::start(vec![
        anthropic_streamed_thinking_reply("Let me think.", "sig-1", "Hello"),
        anthropic_streamed_thinking_reply("Again.", "sig-2", "Bye"),
    ])
    .await;
    let agent = llm.anthropic_agent();

    let first = agent
        .run_stream::<String>("question")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    assert_eq!(first.answer, "Hello");
    assert_eq!(
        first.new_messages.last().unwrap().parts,
        vec![
            Part::ReasoningSignature("sig-1".into()),
            Part::Reasoning("Let me think.".into()),
            Part::Text("Hello".into()),
        ]
    );

    // The next run sends the final answer back with its signed thinking block
    let mut history = vec![Message::user("question")];
    history.extend(first.new_messages.iter().skip(1).cloned());
    agent
        .run_stream::<String>("next")
        .with_history(&history)
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    let request = request_json(&llm, 1);
    assert_eq!(
        request["messages"][1]["content"],
        json!([
            { "type": "thinking", "thinking": "Let me think.", "signature": "sig-1" },
            { "type": "text", "text": "Hello" }
        ])
    );
}

#[tokio::test]
async fn streamed_and_awaited_runs_produce_the_same_messages() {
    let awaited_llm = MockLlm::start(vec![tool_call_reply(), text_reply("Hello")]).await;
    let awaited: AgentResult<String> = awaited_llm
        .agent()
        .with_toolbox(EchoToolBox)
        .run("question")
        .await
        .unwrap();

    let streamed_llm = MockLlm::start(vec![
        streamed_tool_call_reply(),
        streamed_text_reply(&["Hel", "lo"]),
    ])
    .await;
    let streamed = streamed_llm
        .agent()
        .with_toolbox(EchoToolBox)
        .run_stream::<String>("question")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();

    assert_eq!(
        messages_json(&streamed.new_messages),
        messages_json(&awaited.new_messages)
    );
    // Both send the same conversation to the model in the second call
    assert_eq!(
        request_json(&streamed_llm, 1)["messages"],
        request_json(&awaited_llm, 1)["messages"]
    );
}

#[tokio::test]
async fn streamed_structured_output_is_parsed_at_the_end() {
    #[derive(Deserialize, JsonSchema, Debug)]
    struct Answer {
        value: u32,
    }
    let llm = MockLlm::start(vec![streamed_text_reply(&[r#"{"val"#, r#"ue": 7}"#])]).await;

    let result = llm
        .agent()
        .run_stream::<Answer>("question")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();

    assert_eq!(result.answer.value, 7);
}

#[tokio::test]
async fn fatal_tool_error_ends_the_stream() {
    use futures_util::StreamExt;

    let llm = MockLlm::start(vec![streamed_tool_call_reply()]).await;
    let toolbox = FailingToolBox {
        make_error: || ToolError::Configuration("missing API key".to_string()),
    };

    let mut stream = llm
        .agent()
        .with_toolbox(toolbox)
        .run_stream::<String>("q")
        .await
        .unwrap();
    assert!(matches!(
        stream.next().await,
        Some(Ok(AgentEvent::ToolCall(_)))
    ));
    assert!(matches!(
        stream.next().await,
        Some(Ok(AgentEvent::ToolResult { is_error: true, .. }))
    ));
    assert!(matches!(
        stream.next().await,
        Some(Err(AgentError::Tool { .. }))
    ));
    assert!(stream.next().await.is_none());
}

#[test]
fn runs_and_streams_can_be_moved_to_other_tasks() {
    fn assert_send_static<T: Send + 'static>(_: &T) {}
    fn assert_send_static_type<T: Send + 'static>() {}
    let agent = Agent::from_client(openai_client("http://localhost/"), "m", "system");
    let history = vec![Message::user("hi")];
    let future =
        std::future::IntoFuture::into_future(agent.run::<String>("q").with_history(&history));
    assert_send_static(&future);
    let future = std::future::IntoFuture::into_future(
        agent.run_stream::<String>("q").with_history(&history),
    );
    assert_send_static(&future);
    assert_send_static_type::<AgentStream<String>>();
    fn assert_send_sync_clone<T: Send + Sync + Clone>() {}
    assert_send_sync_clone::<Agent>();
}

/// Toolbox that keeps the calls it gets.
struct RecordingToolBox(Arc<Mutex<Vec<ToolCall>>>);

#[async_trait]
impl ToolBox for RecordingToolBox {
    fn tools_definitions(&self) -> Result<Vec<Tool>, ToolError> {
        Ok(vec![Tool::new("echo")])
    }

    async fn call_tool(&self, call: &ToolCall) -> ToolResult<ToolReturn> {
        self.0.lock().unwrap().push(call.clone());
        Ok("echoed".into())
    }
}

#[tokio::test]
async fn the_toolbox_gets_the_call_with_the_id_from_the_model() {
    let reply = json!({
        "id": "1", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {"id": "call_a", "type": "function",
                     "function": {"name": "echo", "arguments": "{\"text\":\"hi\"}"}},
                    {"id": "call_b", "type": "function",
                     "function": {"name": "echo", "arguments": "{\"text\":\"hi\"}"}},
                ]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
    });
    let llm = MockLlm::start(vec![(200, reply.to_string()), text_reply("done")]).await;
    let calls = Arc::new(Mutex::new(Vec::new()));

    llm.agent()
        .with_toolbox(RecordingToolBox(calls.clone()))
        .run::<String>("question")
        .await
        .unwrap();

    // Two calls with the same arguments differ only by their ids
    let calls = calls.lock().unwrap();
    let calls: Vec<(&str, &str, &Value)> = calls
        .iter()
        .map(|c| (c.id.as_str(), c.name.as_str(), &c.arguments))
        .collect();
    let args = json!({"text": "hi"});
    assert_eq!(
        calls,
        [("call_a", "echo", &args), ("call_b", "echo", &args)]
    );
}

fn truncated_tool_call_reply() -> (u16, String) {
    let body = json!({
        "id": "1", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": { "name": "echo", "arguments": "{}" }
                }]
            },
            "finish_reason": "length"
        }],
        "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
    });
    (200, body.to_string())
}

#[tokio::test]
async fn truncated_tool_calls_are_not_run() {
    let llm = MockLlm::start(vec![truncated_tool_call_reply()]).await;
    let calls = Arc::new(Mutex::new(Vec::new()));

    let err = llm
        .agent()
        .with_toolbox(RecordingToolBox(calls.clone()))
        .run::<String>("question")
        .await
        .unwrap_err();

    match err {
        AgentError::MaxTokens { raw } => assert_eq!(raw, ""),
        other => panic!("expected AgentError::MaxTokens, got {other:?}"),
    }
    assert!(calls.lock().unwrap().is_empty());
    assert_eq!(llm.requests().len(), 1);
}

#[tokio::test]
async fn truncated_answer_without_text_does_not_use_up_iterations() {
    let body = json!({
        "id": "1", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "" },
            "finish_reason": "length"
        }],
        "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
    });
    let llm = MockLlm::start(vec![(200, body.to_string())]).await;

    let err = llm.agent().run::<String>("question").await.unwrap_err();

    assert!(matches!(err, AgentError::MaxTokens { .. }));
    assert_eq!(llm.requests().len(), 1);
}

#[tokio::test]
async fn print_to_writes_text_and_tool_calls() {
    let llm = MockLlm::start(vec![
        sse(vec![
            sse_chunk(
                json!({ "role": "assistant", "content": "Let me check." }),
                None,
            ),
            sse_chunk(
                json!({ "tool_calls": [{
                    "index": 0, "id": "call_1", "type": "function",
                    "function": { "name": "echo", "arguments": "{}" }
                }]}),
                None,
            ),
            sse_chunk(json!({}), Some("tool_calls")),
            sse_usage(),
        ]),
        streamed_text_reply(&["Hel", "lo"]),
    ])
    .await;
    let mut out = Vec::new();

    let result = llm
        .agent()
        .with_toolbox(EchoToolBox)
        .run_stream::<String>("question")
        .await
        .unwrap()
        .print_to(&mut out)
        .await
        .unwrap();

    assert_eq!(result.answer, "Hello");
    assert_eq!(
        String::from_utf8(out).unwrap(),
        "Let me check.\n[tool call] echo({})\nHello\n"
    );
}

#[tokio::test]
async fn printer_options_choose_what_is_written() {
    let llm = MockLlm::start(vec![
        streamed_tool_call_reply(),
        streamed_text_reply(&["done"]),
    ])
    .await;
    let mut out = Vec::new();

    llm.agent()
        .with_toolbox(EchoToolBox)
        .run_stream::<String>("question")
        .await
        .unwrap()
        .listen(
            Printer::new(&mut out)
                .with_tool_calls(false)
                .with_tool_results(true),
        )
        .await
        .unwrap();

    assert_eq!(
        String::from_utf8(out).unwrap(),
        "[tool result] echo: echoed\ndone\n"
    );
}

/// Writer that always fails.
struct BrokenWriter;

impl std::io::Write for BrokenWriter {
    fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
        Err(std::io::Error::other("disk full"))
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[tokio::test]
async fn print_to_reports_write_errors() {
    let llm = MockLlm::start(vec![streamed_text_reply(&["Hello"])]).await;

    let err = llm
        .agent()
        .run_stream::<String>("question")
        .await
        .unwrap()
        .print_to(BrokenWriter)
        .await
        .unwrap_err();

    assert!(matches!(err, AgentError::Listener(_)));
}

#[tokio::test]
async fn print_to_async_writes_to_a_futures_writer() {
    let llm = MockLlm::start(vec![
        streamed_tool_call_reply(),
        streamed_text_reply(&["Hel", "lo"]),
    ])
    .await;
    let mut out = futures_util::io::Cursor::new(Vec::new());

    let result = llm
        .agent()
        .with_toolbox(EchoToolBox)
        .run_stream::<String>("question")
        .await
        .unwrap()
        .print_to_async(&mut out)
        .await
        .unwrap();

    assert_eq!(result.answer, "Hello");
    assert_eq!(
        String::from_utf8(out.into_inner()).unwrap(),
        "[tool call] echo({})\nHello\n"
    );
}

#[cfg(feature = "tokio")]
#[tokio::test]
async fn print_to_tokio_writes_to_a_tokio_writer() {
    let llm = MockLlm::start(vec![
        streamed_tool_call_reply(),
        streamed_text_reply(&["Hel", "lo"]),
    ])
    .await;
    let mut out: Vec<u8> = Vec::new();

    let result = llm
        .agent()
        .with_toolbox(EchoToolBox)
        .run_stream::<String>("question")
        .await
        .unwrap()
        .print_to_tokio(&mut out)
        .await
        .unwrap();

    assert_eq!(result.answer, "Hello");
    assert_eq!(
        String::from_utf8(out).unwrap(),
        "[tool call] echo({})\nHello\n"
    );
}

/// Listener that records what it sees, like a GUI would.
#[derive(Default)]
struct Recorder {
    events: Vec<String>,
}

impl EventListener for Recorder {
    fn on_event(&mut self, event: &RunEvent<'_>) -> Result<(), ListenerError> {
        self.events.push(match event {
            RunEvent::TextDelta(text) => format!("text:{text}"),
            RunEvent::ToolCall(call) => format!("call:{}", call.name),
            RunEvent::ToolResult { tool, content, .. } => format!("result:{tool}:{content}"),
            RunEvent::Finished {
                new_messages,
                iterations,
                ..
            } => format!("finished:{}:{iterations}", new_messages.len()),
            _ => "other".to_string(),
        });
        Ok(())
    }
}

#[tokio::test]
async fn listen_passes_every_event_to_the_listener() {
    let llm = MockLlm::start(vec![
        streamed_tool_call_reply(),
        streamed_text_reply(&["Hel", "lo"]),
    ])
    .await;
    let mut recorder = Recorder::default();

    let result = llm
        .agent()
        .with_toolbox(EchoToolBox)
        .run_stream::<String>("question")
        .await
        .unwrap()
        .listen(&mut recorder)
        .await
        .unwrap();

    assert_eq!(result.answer, "Hello");
    assert_eq!(
        recorder.events,
        vec![
            "call:echo",
            "result:echo:echoed",
            "text:Hel",
            "text:lo",
            "finished:4:2"
        ]
    );
}

/// Listener that fails on the first text.
struct FailingListener;

impl EventListener for FailingListener {
    fn on_event(&mut self, event: &RunEvent<'_>) -> Result<(), ListenerError> {
        match event {
            RunEvent::TextDelta(_) => Err("window closed".into()),
            _ => Ok(()),
        }
    }
}

#[tokio::test]
async fn a_listener_error_stops_the_run() {
    let llm = MockLlm::start(vec![streamed_text_reply(&["Hello"])]).await;

    let err = llm
        .agent()
        .run_stream::<String>("question")
        .await
        .unwrap()
        .listen(FailingListener)
        .await
        .unwrap_err();

    match err {
        AgentError::Listener(source) => assert_eq!(source.to_string(), "window closed"),
        other => panic!("expected AgentError::Listener, got {other:?}"),
    }
}

#[tokio::test]
async fn images_in_the_prompt_are_sent_and_kept_in_the_messages() {
    let llm = MockLlm::start(vec![
        text_reply("a logo"),
        streamed_text_reply(&["a ", "logo"]),
    ])
    .await;
    let agent = llm.agent();
    let prompt = crate::Prompt::text("What is this?")
        .with_image_url("https://example.com/logo.png")
        .with_image_bytes("image/png", b"hi");

    let result: AgentResult<String> = agent.run(prompt.clone()).await.unwrap();
    let stream = agent.run_stream::<String>(prompt.clone()).await.unwrap();
    let streamed = stream.finish().await.unwrap();

    let expected = json!([
        {"type": "text", "text": "What is this?"},
        {"type": "image_url", "image_url": {"url": "https://example.com/logo.png"}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,aGk="}},
    ]);
    for (index, new_messages) in [result.new_messages, streamed.new_messages]
        .iter()
        .enumerate()
    {
        let user = &request_json(&llm, index)["messages"][1];
        assert_eq!(user["role"], json!("user"));
        assert_eq!(user["content"], expected);
        assert_eq!(new_messages[0].parts, prompt.parts());
    }
}

fn named_tool_call_reply(id: &str, name: &str, arguments: Value) -> (u16, String) {
    let body = json!({
        "id": "1", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": id,
                    "type": "function",
                    "function": { "name": name, "arguments": arguments.to_string() }
                }]
            },
            "finish_reason": "tool_calls"
        }],
        "usage": { "prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2 }
    });
    (200, body.to_string())
}

fn streamed_named_tool_call_reply(id: &str, name: &str, arguments: Value) -> (u16, String) {
    sse(vec![
        sse_chunk(
            json!({ "role": "assistant", "tool_calls": [{
                "index": 0, "id": id, "type": "function",
                "function": { "name": name, "arguments": arguments.to_string() }
            }]}),
            None,
        ),
        sse_chunk(json!({}), Some("tool_calls")),
        sse_usage(),
    ])
}

/// Toolbox with one tool, `slow_job`, that returns a deferred task waiting on `gate`.
struct GatedDeferredToolBox {
    gate: Arc<tokio::sync::Notify>,
}

#[crate::tool::toolbox]
impl GatedDeferredToolBox {
    /// Starts a background job that finishes once `gate` is notified.
    #[tool]
    fn slow_job(&self) -> ToolResult<ToolReturn> {
        let gate = self.gate.clone();
        Ok(ToolReturn::deferred("job started", async move {
            gate.notified().await;
            Ok(ToolOutput::from_text("job finished"))
        }))
    }
}

#[cfg(feature = "tokio")]
#[tokio::test]
async fn deferred_task_can_be_awaited_during_a_streamed_run() {
    use crate::tool::{TokioDeferredTaskToolBox, ToolBoxSet};
    use futures_util::StreamExt;
    use std::time::Duration;

    let gate = Arc::new(tokio::sync::Notify::new());
    let deferred = TokioDeferredTaskToolBox::new().with_default_timeout(Duration::from_millis(10));
    let mut tools = ToolBoxSet::new();
    tools.add_tool(GatedDeferredToolBox { gate: gate.clone() });
    tools.add_tool(deferred.clone());

    let llm = MockLlm::start(vec![streamed_named_tool_call_reply(
        "call_1",
        "slow_job",
        json!({}),
    )])
    .await;

    let mut stream = llm
        .agent()
        .with_toolbox(tools)
        .run_stream::<String>("run job")
        .await
        .unwrap();

    let mut final_result = None;
    let mut wait_results = 0;
    let mut deferred_id = None;
    while let Some(event) = stream.next().await {
        match event.unwrap() {
            AgentEvent::DeferredTask(task) => {
                let task_id = task.id.clone();
                deferred_id = Some(task_id.clone());
                deferred.spawn(task);
                llm.push_response(streamed_named_tool_call_reply(
                    "call_2",
                    "wait_deferred_task",
                    json!({"task_id": task_id}),
                ));
            }
            AgentEvent::ToolResult { tool, content, .. } if tool == "wait_deferred_task" => {
                wait_results += 1;
                if wait_results == 1 {
                    let task_id = deferred_id.as_ref().unwrap();
                    assert_eq!(
                        content.text().unwrap(),
                        format!("Task '{task_id}' is still running.")
                    );
                    // Unblock the background task before the second wait_deferred_task call
                    gate.notify_one();
                    llm.push_response(streamed_named_tool_call_reply(
                        "call_3",
                        "wait_deferred_task",
                        json!({"task_id": task_id}),
                    ));
                } else {
                    assert_eq!(content.text().as_deref(), Some("job finished"));
                    llm.push_response(streamed_text_reply(&["All done"]));
                }
            }
            AgentEvent::Finished(result) => final_result = Some(result),
            _ => {}
        }
    }

    let result = final_result.unwrap();
    assert_eq!(result.answer, "All done");
    assert!(result.deferred_tasks.is_empty());
    assert!(result.unstarted_deferred_tasks.is_empty());
}

#[cfg(feature = "tokio")]
#[tokio::test]
async fn deferred_task_outlives_run_and_notifies_next_run_without_prompt() {
    use crate::tool::{TokioDeferredTaskToolBox, ToolBoxSet};
    use futures_util::StreamExt;

    let gate = Arc::new(tokio::sync::Notify::new());
    let deferred = TokioDeferredTaskToolBox::new();
    let mut tools = ToolBoxSet::new();
    tools.add_tool(GatedDeferredToolBox { gate: gate.clone() });
    tools.add_tool(deferred.clone());

    let llm = MockLlm::start(vec![
        // Run 1: starts the deferred task and answers while it is still running
        streamed_named_tool_call_reply("call_1", "slow_job", json!({})),
        streamed_text_reply(&["Working in the background"]),
    ])
    .await;

    let agent = llm.agent().with_toolbox(tools);
    let mut history = Vec::new();

    // Run 1
    let mut stream = agent.run_stream::<String>("start it").await.unwrap();
    let mut run1_result = None;
    while let Some(event) = stream.next().await {
        match event.unwrap() {
            AgentEvent::DeferredTask(task) => deferred.spawn(task),
            AgentEvent::Finished(result) => run1_result = Some(result),
            _ => {}
        }
    }
    let run1 = run1_result.unwrap();
    assert_eq!(run1.answer, "Working in the background");
    assert_eq!(run1.deferred_tasks.len(), 1);
    assert!(!run1.deferred_tasks[0].is_finished());
    let task_id = run1.deferred_tasks[0].id.clone();
    assert!(request_json(&llm, 1).to_string().contains(&task_id));
    history.extend(run1.new_messages);

    // Task completes between runs
    gate.notify_one();
    while !run1.deferred_tasks[0].is_finished() {
        tokio::task::yield_now().await;
    }

    // Run 2 starts with an empty prompt and the deferred task handles from Run 1
    llm.push_response(named_tool_call_reply(
        "call_2",
        "get_deferred_task",
        json!({"task_id": task_id}),
    ));
    llm.push_response(text_reply("Background result: job finished"));
    let run2: AgentResult<String> = agent
        .run(crate::Prompt::new())
        .with_history(&history)
        .with_deferred_tasks(run1.deferred_tasks)
        .await
        .unwrap();

    assert_eq!(run2.answer, "Background result: job finished");
    assert!(run2.deferred_tasks.is_empty());
    // The first new message of Run 2 is the user notification for the unique task ID.
    assert_eq!(
        run2.new_messages[0],
        Message::user(format!("Deferred task {task_id} (slow_job) has finished."))
    );
    // And the tool result of get_deferred_task was sent to the model in request #3
    let last_request = request_json(&llm, 3);
    assert!(last_request.to_string().contains("job finished"));
}

#[tokio::test]
async fn multiple_deferred_task_notifications_share_one_message() {
    use crate::tool::DeferredTask;

    let (completed_task_1, completed_handle_1) = DeferredTask::new(
        &ToolCall::new("call_1", "first_job", json!({})),
        Box::pin(async { Ok(ToolOutput::from_text("first result")) }),
    );
    let completed_id_1 = completed_task_1.id.clone();
    completed_task_1.run().await;

    let (cancelled_task, cancelled_handle) = DeferredTask::new(
        &ToolCall::new("call_2", "cancelled_job", json!({})),
        Box::pin(async { Ok(ToolOutput::from_text("unused")) }),
    );
    let cancelled_id = cancelled_task.id.clone();
    drop(cancelled_task);

    let (completed_task_3, completed_handle_3) = DeferredTask::new(
        &ToolCall::new("call_3", "third_job", json!({})),
        Box::pin(async { Ok(ToolOutput::from_text("third result")) }),
    );
    let completed_id_3 = completed_task_3.id.clone();
    completed_task_3.run().await;

    let llm = MockLlm::start(vec![text_reply("Acknowledged notifications")]).await;
    let result: AgentResult<String> = llm
        .agent()
        .run(crate::Prompt::new())
        .with_deferred_tasks(vec![
            completed_handle_1,
            cancelled_handle,
            completed_handle_3,
        ])
        .await
        .unwrap();

    assert_eq!(
        result.new_messages[0],
        Message::user(format!(
            "Deferred task {completed_id_1} (first_job) has finished.\n\
             Deferred task {cancelled_id} (cancelled_job) was cancelled before completing.\n\
             Deferred task {completed_id_3} (third_job) has finished."
        ))
    );
    assert_eq!(result.new_messages.len(), 2);
}

#[tokio::test]
async fn non_streaming_run_returns_unstarted_deferred_tasks() {
    let gate = Arc::new(tokio::sync::Notify::new());
    let llm = MockLlm::start(vec![
        named_tool_call_reply("call_1", "slow_job", json!({})),
        text_reply("started"),
    ])
    .await;

    let mut result: AgentResult<String> = llm
        .agent()
        .with_toolbox(GatedDeferredToolBox { gate: gate.clone() })
        .run("start")
        .await
        .unwrap();

    assert_eq!(result.answer, "started");
    assert_eq!(result.unstarted_deferred_tasks.len(), 1);
    assert_eq!(result.deferred_tasks.len(), 1);
    assert!(!result.deferred_tasks[0].is_finished());

    let task = result.unstarted_deferred_tasks.pop().unwrap();
    assert!(task.id.starts_with("call_1-deferred-"));
    assert_eq!(result.deferred_tasks[0].id, task.id);
    assert_eq!(task.tool, "slow_job");

    let run_fut = tokio::spawn(task.run());
    gate.notify_one();
    run_fut.await.unwrap();
    assert!(result.deferred_tasks[0].is_finished());
    let output = result.deferred_tasks[0].take_result().unwrap().unwrap();
    assert_eq!(output.text().as_deref(), Some("job finished"));
    assert!(result.deferred_tasks[0].is_consumed());
}

#[tokio::test]
async fn empty_prompt_without_finished_deferred_tasks_returns_error() {
    let llm = MockLlm::start(vec![]).await;
    let agent = llm.agent();

    // 1. Empty prompt with no deferred tasks
    let err = agent.run::<String>(crate::Prompt::new()).await.unwrap_err();
    assert!(matches!(err, AgentError::EmptyPrompt));

    // 2. Empty string prompt with no deferred tasks
    let err = agent.run::<String>("").await.unwrap_err();
    assert!(matches!(err, AgentError::EmptyPrompt));

    // 3. Whitespace-only prompt with no deferred tasks
    let err = agent.run::<String>("   ").await.unwrap_err();
    assert!(matches!(err, AgentError::EmptyPrompt));

    // 4. Empty prompt with an unfinished deferred task
    let (_task, handle) = crate::tool::DeferredTask::new(
        &ToolCall::new("c1", "slow_job", json!({})),
        Box::pin(async { Ok(ToolOutput::from_text("done")) }),
    );
    let err = agent
        .run::<String>(crate::Prompt::new())
        .with_deferred_tasks(vec![handle])
        .await
        .unwrap_err();
    assert!(matches!(err, AgentError::EmptyPrompt));

    // 5. Streamed empty prompt also yields EmptyPrompt error
    use futures_util::StreamExt;
    let mut stream = agent
        .run_stream::<String>(crate::Prompt::new())
        .await
        .unwrap();
    let stream_err = stream.next().await.unwrap().unwrap_err();
    assert!(matches!(stream_err, AgentError::EmptyPrompt));

    // Ensure the model was never called
    assert!(llm.requests().is_empty());
}

#[cfg(feature = "tokio")]
#[tokio::test]
async fn failed_deferred_tasks_always_reach_the_model_as_recoverable_errors() {
    use crate::tool::{TokioDeferredTaskToolBox, ToolBox};
    use std::time::Duration;

    let errors = [
        ToolError::NotFound("x".into()),
        ToolError::InvalidArguments("bad".into()),
        ToolError::Failed("boom".into()),
        ToolError::Configuration("no key".into()),
        ToolError::fatal(std::io::Error::other("io")),
    ];

    let deferred = TokioDeferredTaskToolBox::new();
    for (index, error) in errors.into_iter().enumerate() {
        let id = format!("call_{index}");
        let (task, _handle) = crate::tool::DeferredTask::new(
            &ToolCall::new(&id, "slow_job", json!({})),
            Box::pin(async move { Err(error) }),
        );
        let task_id = task.id.clone();
        deferred.spawn(task);

        let call = ToolCall::new(
            "fetch",
            "wait_deferred_task",
            json!({"task_id": task_id, "timeout_seconds": 5}),
        );
        let err = tokio::time::timeout(Duration::from_secs(10), deferred.call_tool(&call))
            .await
            .unwrap()
            .unwrap_err();
        assert!(
            matches!(err, ToolError::Failed(_)),
            "task {id} failed with {err:?}, expected a recoverable ToolError::Failed"
        );
        assert!(err.is_recoverable());
    }
}

#[tokio::test]
async fn dropped_deferred_task_marks_handle_cancelled_and_notifies_model() {
    let llm = MockLlm::start(vec![text_reply("Acknowledged cancellation")]).await;
    let agent = llm.agent();

    let (task, handle) = crate::tool::DeferredTask::new(
        &ToolCall::new("c1", "slow_job", json!({})),
        Box::pin(async { Ok(ToolOutput::from_text("done")) }),
    );
    let task_id = handle.id.clone();
    assert!(!handle.is_finished());
    assert!(!handle.is_cancelled());

    // Dropping the task without running it marks the shared state as cancelled
    drop(task);
    assert!(handle.is_finished());
    assert!(handle.is_cancelled());
    assert!(handle.take_result().is_none());

    // A run with an empty prompt and a cancelled handle sends a cancellation notification
    let result: AgentResult<String> = agent
        .run(crate::Prompt::new())
        .with_deferred_tasks(vec![handle])
        .await
        .unwrap();

    assert_eq!(result.answer, "Acknowledged cancellation");
    assert!(result.deferred_tasks.is_empty());
    assert_eq!(
        result.new_messages[0],
        Message::user(format!(
            "Deferred task {task_id} (slow_job) was cancelled before completing."
        ))
    );
}

#[cfg(feature = "tokio")]
#[tokio::test]
async fn panicking_deferred_task_cancels_handle_and_wakes_waiters_with_recoverable_error() {
    use crate::tool::{TokioDeferredTaskToolBox, ToolBox};
    use std::time::Duration;

    let deferred = TokioDeferredTaskToolBox::new();
    let (task, handle) = crate::tool::DeferredTask::new(
        &ToolCall::new("panic_1", "slow_job", json!({})),
        Box::pin(async {
            panic!("boom inside background task");
        }),
    );
    let task_id = task.id.clone();
    deferred.spawn(task);

    let call = ToolCall::new(
        "fetch",
        "wait_deferred_task",
        json!({"task_id": task_id, "timeout_seconds": 5}),
    );
    let err = tokio::time::timeout(Duration::from_secs(2), deferred.call_tool(&call))
        .await
        .expect("wait_deferred_task should be woken when task panics, not time out")
        .unwrap_err();
    assert!(matches!(err, ToolError::Failed(_)));
    assert!(err.is_recoverable());
    assert!(handle.is_cancelled());
}

#[cfg(feature = "tokio")]
#[tokio::test]
async fn repeated_call_ids_produce_distinct_deferred_task_ids() {
    use crate::tool::{TokioDeferredTaskToolBox, ToolBox};
    use std::time::Duration;

    let deferred = TokioDeferredTaskToolBox::new();
    let (task1, handle1) = crate::tool::DeferredTask::new(
        &ToolCall::new("dup_id", "slow_job", json!({})),
        Box::pin(async { Ok(ToolOutput::from_text("first result")) }),
    );
    let (task2, handle2) = crate::tool::DeferredTask::new(
        &ToolCall::new("dup_id", "slow_job", json!({})),
        Box::pin(async { Ok(ToolOutput::from_text("second result")) }),
    );
    let task_id1 = task1.id.clone();
    let task_id2 = task2.id.clone();
    assert_ne!(task_id1, task_id2);
    assert_eq!(handle1.id, task_id1);
    assert_eq!(handle2.id, task_id2);

    deferred.spawn(task1);
    deferred.spawn(task2);

    for (task_id, expected) in [(task_id1, "first result"), (task_id2, "second result")] {
        let call = ToolCall::new(
            "fetch",
            "wait_deferred_task",
            json!({"task_id": task_id, "timeout_seconds": 5}),
        );
        let ret = tokio::time::timeout(Duration::from_secs(2), deferred.call_tool(&call))
            .await
            .unwrap()
            .unwrap();
        let output = match ret {
            ToolReturn::Done(output) => output,
            ToolReturn::Deferred { .. } => unreachable!("expected ToolReturn::Done"),
        };
        assert_eq!(output.text().as_deref(), Some(expected));
    }

    assert!(handle1.is_consumed());
    assert!(handle2.is_consumed());
}

#[tokio::test]
async fn history_processors_change_every_request_but_keep_the_current_tool_loop() {
    let llm = MockLlm::start(vec![tool_call_reply(), text_reply("done")]).await;
    let agent = llm
        .agent()
        .with_toolbox(ImageToolBox)
        .with_history_processor(crate::HistoryPruning::default().with_media(true));
    let image = crate::Media::from_base64("image/png", "aGk=").with_name("cat.png");
    let history = vec![
        Message::new(
            crate::Role::User,
            vec![crate::Part::Text("Look".into()), crate::Part::Media(image)],
        ),
        Message::assistant("A cat"),
    ];

    agent
        .run::<String>("draw")
        .with_history(&history)
        .await
        .unwrap();

    for index in 0..2 {
        assert_eq!(
            request_json(&llm, index)["messages"][1]["content"],
            json!("Look\n\n[omitted image/png: cat.png]")
        );
    }
    // The image returned by the tool in this run is still sent
    let attachment = request_json(&llm, 1)["messages"]
        .as_array()
        .unwrap()
        .last()
        .unwrap()
        .clone();
    assert_eq!(attachment["role"], json!("user"));
    assert!(
        attachment
            .to_string()
            .contains("data:image/png;base64,aGk=")
    );
}

#[tokio::test]
async fn a_failing_history_processor_stops_the_run_before_the_model_call() {
    struct Failing;

    #[async_trait]
    impl crate::HistoryProcessor for Failing {
        async fn process(
            &self,
            _messages: Vec<Message>,
        ) -> Result<Vec<Message>, crate::history::HistoryError> {
            Err("summary failed".into())
        }
    }

    let llm = MockLlm::start(vec![text_reply("ok")]).await;
    let error = llm
        .agent()
        .with_history_processor(Failing)
        .run::<String>("q")
        .await
        .unwrap_err();

    assert!(matches!(error, AgentError::History(_)), "{error:?}");
    assert!(llm.requests().is_empty());
}

#[tokio::test]
async fn extra_headers_and_body_fields_are_sent() {
    let llm = MockLlm::start(vec![text_reply("hi")]).await;
    let options = ChatOptions::default()
        .with_extra_header("x-test", "yes")
        .with_extra_body(json!({"x_test": {"nested": 1}}));

    let _: AgentResult<String> = llm
        .agent()
        .with_chat_options(options)
        .run("question")
        .await
        .unwrap();

    assert_eq!(request_json(&llm, 0)["x_test"], json!({"nested": 1}));
    assert!(llm.head(0).contains("\r\nx-test: yes"), "{}", llm.head(0));
}

/// Budget with a `limit_usd` cap and an agent that charges it, pricing the mock model `m` at
/// $1 per input token and $2 per output token, so every mock reply costs $3.
#[cfg(feature = "budget")]
fn budget_agent(llm: &MockLlm, limit_usd: f64) -> (Agent, Arc<llm_budget::AgentBudget>) {
    let budget = Arc::new(
        llm_budget::AgentBudget::builder("test", limit_usd)
            .build()
            .unwrap(),
    );
    let mut prices = llm_budget::PriceTable::new();
    prices.insert(llm_budget::ModelPrice::new(
        "m",
        "openai",
        1_000_000.0,
        2_000_000.0,
    ));
    let agent = llm
        .agent()
        .with_budget(budget.clone())
        .with_price_table(prices);
    (agent, budget)
}

#[cfg(feature = "budget")]
#[tokio::test]
async fn budget_is_charged_for_every_model_call() {
    let llm = MockLlm::start(vec![
        tool_call_reply(),
        text_reply("done"),
        streamed_tool_call_reply(),
        streamed_text_reply(&["done"]),
    ])
    .await;
    let (agent, budget) = budget_agent(&llm, 100.0);
    let toolbox = Arc::new(FailingToolBox {
        make_error: || ToolError::Failed("still broken".to_string()),
    });

    let result: AgentResult<String> = agent
        .run("question")
        .with_toolbox_arc(toolbox.clone())
        .await
        .unwrap();
    assert_eq!(result.cost_usd, Some(6.0));

    // Streamed runs are charged too, and genai's `provider::` prefix finds the price of `m`
    let streamed = agent
        .run_stream::<String>("question")
        .with_model("openai::m")
        .with_toolbox_arc(toolbox)
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    assert_eq!(streamed.cost_usd, Some(6.0));
    assert_eq!(budget.spent_usd(), 12.0);
    // The check before each call (`reserve(0.0)`) leaves nothing reserved behind
    assert_eq!(budget.reserved_usd(), 0.0);
}

#[cfg(feature = "budget")]
#[tokio::test]
async fn cached_tokens_without_a_cache_price_are_charged_as_input() {
    let body = json!({
        "id": "1", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "done" },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6,
            "prompt_tokens_details": { "cached_tokens": 4 }
        }
    });
    let llm = MockLlm::start(vec![(200, body.to_string())]).await;
    let (agent, budget) = budget_agent(&llm, 100.0);

    let result: AgentResult<String> = agent.run("question").await.unwrap();

    assert_eq!(result.usage.cached_input_tokens, 4);
    assert_eq!(result.cost_usd, Some(7.0));
    assert_eq!(budget.spent_usd(), 7.0);
}

#[cfg(feature = "budget")]
#[tokio::test]
async fn kill_switch_stops_the_run_before_the_first_call() {
    let llm = MockLlm::start(vec![text_reply("done")]).await;
    let (agent, budget) = budget_agent(&llm, 100.0);
    budget.kill("stopped by the operator");

    let err = agent.run::<String>("question").await.unwrap_err();

    assert!(matches!(err, AgentError::Budget(_)), "{err:?}");
    assert!(llm.requests().is_empty());
    assert_eq!(budget.spent_usd(), 0.0);
    assert_eq!(budget.reserved_usd(), 0.0);
}

#[cfg(feature = "budget")]
#[tokio::test]
async fn crossed_budget_stops_the_run_before_the_next_call() {
    let llm = MockLlm::start(vec![tool_call_reply()]).await;
    let (agent, budget) = budget_agent(&llm, 2.0);
    let toolbox = FailingToolBox {
        make_error: || ToolError::Failed("still broken".to_string()),
    };

    let err = agent
        .with_toolbox(toolbox)
        .run::<String>("question")
        .await
        .unwrap_err();

    assert!(
        matches!(
            err,
            AgentError::Budget(llm_budget::BudgetError::AgentExhausted { .. })
        ),
        "{err:?}"
    );
    // The call that crossed the limit was made, so it is booked
    assert_eq!(budget.spent_usd(), 3.0);
    assert_eq!(llm.requests().len(), 1);
}

#[cfg(feature = "budget")]
#[tokio::test]
async fn a_model_without_a_price_fails_before_calling_the_model() {
    let llm = MockLlm::start(vec![]).await;
    let budget = Arc::new(
        llm_budget::AgentBudget::builder("test", 1.0)
            .build()
            .unwrap(),
    );

    let err = llm
        .agent()
        .with_budget(budget)
        .run::<String>("question")
        .await
        .unwrap_err();

    assert!(
        matches!(
            err,
            AgentError::Budget(llm_budget::BudgetError::UnknownModel(ref model)) if model == "m"
        ),
        "{err:?}"
    );
    assert!(llm.requests().is_empty());
}

/// Anthropic Messages API reply.
fn anthropic_reply(content: Value, stop_reason: &str) -> (u16, String) {
    let body = json!({
        "id": "msg_1", "type": "message", "role": "assistant", "model": "m",
        "content": content, "stop_reason": stop_reason,
        "usage": { "input_tokens": 1, "output_tokens": 1 }
    });
    (200, body.to_string())
}

/// Anthropic answer with one signed thinking block.
fn thinking_answer(signature: &str, text: &str) -> (u16, String) {
    anthropic_reply(
        json!([thinking("Let me think.", signature), { "type": "text", "text": text }]),
        "end_turn",
    )
}

fn thinking(text: &str, signature: &str) -> Value {
    json!({ "type": "thinking", "thinking": text, "signature": signature })
}

/// Content blocks of type `kind` in all messages of the request at `index`.
fn sent_blocks(llm: &MockLlm, index: usize, kind: &str) -> Vec<Value> {
    request_json(llm, index)["messages"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|message| message["content"].as_array().cloned().unwrap_or_default())
        .filter(|block| block["type"] == kind)
        .collect()
}

/// Signatures of the thinking blocks in the request at `index`.
fn sent_signatures(llm: &MockLlm, index: usize) -> Vec<String> {
    sent_blocks(llm, index, "thinking")
        .iter()
        .map(|block| block["signature"].as_str().unwrap().to_string())
        .collect()
}

/// Runs `prompt` and adds the messages of the run to `history`.
async fn ask(agent: &Agent, history: &mut Vec<Message>, prompt: &str) {
    let result: AgentResult<String> = agent.run(prompt).with_history(history).await.unwrap();
    history.extend(result.new_messages);
}

#[tokio::test]
async fn unchanged_agent_sends_the_thinking_back() {
    let llm = MockLlm::start(vec![
        thinking_answer("sig-1", "Hello"),
        thinking_answer("sig-2", "Bye"),
    ])
    .await;
    let mut history = Vec::new();

    ask(&llm.anthropic_agent(), &mut history, "one").await;
    let saved = serde_json::to_string(&history).unwrap();
    let mut history = serde_json::from_str(&saved).unwrap();
    ask(&llm.anthropic_agent(), &mut history, "two").await;

    assert_eq!(sent_signatures(&llm, 1), ["sig-1"]);
}

#[tokio::test]
async fn a_new_system_prompt_drops_only_the_older_thinking() {
    let llm = MockLlm::start(vec![
        thinking_answer("sig-1", "Hello"),
        thinking_answer("sig-2", "Bye"),
        thinking_answer("sig-3", "End"),
    ])
    .await;
    let mut history = Vec::new();

    ask(&llm.anthropic_agent(), &mut history, "one").await;
    let agent = llm.anthropic_agent().with_system("new");
    ask(&agent, &mut history, "two").await;
    ask(&agent, &mut history, "three").await;

    assert!(sent_signatures(&llm, 1).is_empty());
    assert!(
        request_json(&llm, 1)["messages"][1]
            .to_string()
            .contains("Hello")
    );
    assert_eq!(sent_signatures(&llm, 2), ["sig-2"]);
}

#[tokio::test]
async fn going_back_to_the_first_prompt_sends_its_thinking_again() {
    let llm = MockLlm::start(vec![
        thinking_answer("sig-1", "Hello"),
        thinking_answer("sig-2", "Bye"),
        thinking_answer("sig-3", "End"),
    ])
    .await;
    let mut history = Vec::new();

    ask(&llm.anthropic_agent(), &mut history, "one").await;
    let other = llm.anthropic_agent().with_system("new");
    ask(&other, &mut history, "two").await;
    ask(&llm.anthropic_agent(), &mut history, "three").await;

    assert_eq!(sent_signatures(&llm, 2), ["sig-1"]);
}

/// Anthropic reply that thinks and calls `echo` once per id.
fn thinking_tool_call(signature: &str, ids: &[&str]) -> (u16, String) {
    let mut content = vec![thinking("I need a tool.", signature)];
    content.extend(
        ids.iter()
            .map(|id| json!({ "type": "tool_use", "id": id, "name": "echo", "input": {} })),
    );
    anthropic_reply(Value::Array(content), "tool_use")
}

/// Toolbox with the tool `echo` and a description of your choice.
struct DescribedToolBox(&'static str);

#[async_trait]
impl ToolBox for DescribedToolBox {
    fn tools_definitions(&self) -> Result<Vec<Tool>, ToolError> {
        Ok(vec![Tool::new("echo").with_description(self.0)])
    }

    async fn call_tool(&self, _call: &ToolCall) -> ToolResult<ToolReturn> {
        Ok("echoed".into())
    }
}

#[tokio::test]
async fn new_tools_drop_the_thinking_but_not_the_tool_calls() {
    let llm = MockLlm::start(vec![
        thinking_tool_call("sig-1", &["call_1"]),
        thinking_answer("sig-2", "Hello"),
        thinking_answer("sig-3", "Bye"),
    ])
    .await;
    let mut history = Vec::new();

    let agent = llm
        .anthropic_agent()
        .with_toolbox(DescribedToolBox("Echoes"));
    ask(&agent, &mut history, "one").await;
    // The thinking of the tool loop still running is sent back
    assert_eq!(sent_signatures(&llm, 1), ["sig-1"]);

    let agent = agent.with_toolbox(DescribedToolBox("Echoes the text"));
    ask(&agent, &mut history, "two").await;
    assert!(sent_signatures(&llm, 2).is_empty());
    assert_eq!(sent_blocks(&llm, 2, "tool_use").len(), 1);
    assert_eq!(sent_blocks(&llm, 2, "tool_result").len(), 1);
}

#[tokio::test]
async fn a_processor_that_edits_an_old_message_drops_the_thinking_after_it() {
    let llm = MockLlm::start(vec![
        thinking_answer("sig-1", "a1"),
        thinking_answer("sig-2", "a2"),
        thinking_answer("sig-3", "a3"),
    ])
    .await;
    let mut history = Vec::new();

    ask(&llm.anthropic_agent(), &mut history, "one").await;
    ask(&llm.anthropic_agent(), &mut history, "two").await;
    let agent = llm
        .anthropic_agent()
        .with_history_processor(|mut messages: Vec<Message>| {
            messages[2] = Message::user("shortened");
            messages
        });
    ask(&agent, &mut history, "three").await;

    assert_eq!(sent_signatures(&llm, 2), ["sig-1"]);
}

#[tokio::test]
async fn thinking_without_a_stamp_is_not_sent_to_claude() {
    let llm = MockLlm::start(vec![thinking_answer("sig-1", "ok")]).await;
    let mut history = vec![
        Message::user("one"),
        // From an OpenAI-compatible model
        Message::new(
            Role::Assistant,
            vec![Part::Reasoning("hm".into()), Part::Text("unsigned".into())],
        ),
        Message::user("two"),
        // Stored before stamps existed
        Message::new(
            Role::Assistant,
            vec![
                Part::ReasoningSignature("old".into()),
                Part::Reasoning("hm".into()),
                Part::Text("unstamped".into()),
            ],
        ),
    ];

    ask(&llm.anthropic_agent(), &mut history, "three").await;

    assert!(sent_signatures(&llm, 0).is_empty());
    let messages = request_json(&llm, 0)["messages"].to_string();
    assert!(messages.contains("unsigned") && messages.contains("unstamped"));
}

#[tokio::test]
async fn other_models_get_the_same_request_as_before() {
    let llm = MockLlm::start(vec![text_reply("ok"), text_reply("ok")]).await;
    let plain = Message::new(
        Role::Assistant,
        vec![
            Part::ReasoningSignature("sig".into()),
            Part::Reasoning("hm".into()),
            Part::Text("answer".into()),
        ],
    );
    let stale = plain
        .clone()
        .with_thinking_stamp(Some(crate::ThinkingStamp::new("other", None)));

    for message in [plain, stale] {
        let history = [Message::user("one"), message];
        let result: AgentResult<String> =
            llm.agent().run("two").with_history(&history).await.unwrap();
        assert!(
            result
                .new_messages
                .iter()
                .all(|m| m.thinking_stamp().is_none())
        );
    }

    let first = request_json(&llm, 0)["messages"].clone();
    assert!(first.to_string().contains("hm"));
    assert_eq!(first, request_json(&llm, 1)["messages"]);
}

#[tokio::test]
async fn a_conversation_continues_after_being_saved() {
    let llm = MockLlm::start(vec![
        thinking_answer("sig-1", "Hello"),
        thinking_answer("sig-2", "Bye"),
    ])
    .await;
    let agent = llm.anthropic_agent();
    let mut conversation = Conversation::default();

    let first: AgentResult<String> = agent
        .run("one")
        .with_conversation(&conversation)
        .await
        .unwrap();
    conversation.append(&first);
    let saved = serde_json::to_string(&conversation).unwrap();
    let mut conversation: Conversation = serde_json::from_str(&saved).unwrap();
    let second: AgentResult<String> = agent
        .run("two")
        .with_conversation(&conversation)
        .await
        .unwrap();
    conversation.append(&second);

    assert_eq!(sent_signatures(&llm, 1), ["sig-1"]);
    assert_eq!(conversation.messages.len(), 4);
    assert_eq!(conversation.usage.input_tokens, 2);
    assert_eq!(conversation.usage.output_tokens, 2);
}

#[tokio::test]
async fn check_conversation_agrees_with_the_request() {
    let llm = MockLlm::start(vec![
        thinking_answer("sig-1", "Hello"),
        thinking_answer("sig-2", "Bye"),
    ])
    .await;
    let agent = llm.anthropic_agent();
    let mut conversation = Conversation::default();
    let result: AgentResult<String> = agent.run("one").await.unwrap();
    conversation.append(&result);
    let unchanged = RunOptions::default();
    let new_tools = RunOptions::default().with_toolbox(EchoToolBox);

    let check = agent
        .check_conversation(&conversation, &unchanged)
        .await
        .unwrap();
    assert_eq!((check.valid, check.stale), (1, 0));
    assert!(check.is_clean());
    let check = agent
        .clone()
        .with_system("new")
        .check_conversation(&conversation, &unchanged)
        .await
        .unwrap();
    assert_eq!((check.valid, check.stale), (0, 1));
    assert!(!check.is_clean());
    let check = agent
        .check_conversation(&conversation, &new_tools)
        .await
        .unwrap();
    assert_eq!((check.valid, check.stale), (0, 1));
    // Checking does not call the model
    assert_eq!(llm.requests().len(), 1);

    let _: AgentResult<String> = agent
        .run("two")
        .with_conversation(&conversation)
        .with_options(new_tools)
        .await
        .unwrap();
    assert!(sent_signatures(&llm, 1).is_empty());
}

#[tokio::test]
async fn check_conversation_is_clean_for_other_models() {
    let llm = MockLlm::start(vec![thinking_answer("sig-1", "Hello")]).await;
    let result: AgentResult<String> = llm.anthropic_agent().run("one").await.unwrap();
    let conversation = Conversation::from(result.new_messages);

    let check = llm
        .agent()
        .with_system("new")
        .check_conversation(&conversation, &RunOptions::default())
        .await
        .unwrap();

    assert_eq!((check.valid, check.stale), (1, 0));
}

/// Reads the stream up to the first event `stop` accepts, as if the user pressed stop there.
async fn read_until(stream: &mut AgentStream<String>, stop: impl Fn(&AgentEvent<String>) -> bool) {
    use futures_util::StreamExt;
    while !stop(&stream.next().await.expect("an event to stop at").unwrap()) {}
}

/// Asks `agent` to go on after a stopped run.
async fn go_on(agent: &Agent, progress: &RunProgress) -> Conversation {
    let mut conversation = Conversation::default();
    conversation.append_interrupted(progress);
    let _: AgentResult<String> = agent
        .run("go on")
        .with_conversation(&conversation)
        .await
        .unwrap();
    conversation
}

#[tokio::test]
async fn stopped_before_the_first_event() {
    let llm = MockLlm::start(vec![]).await;
    let stream = llm
        .anthropic_agent()
        .run_stream::<String>("question")
        .await
        .unwrap();
    let progress = stream.progress();
    drop(stream);

    assert_eq!(progress.new_messages(), [Message::user("question")]);
}

#[tokio::test]
async fn stopped_while_thinking() {
    let llm = MockLlm::start(vec![
        anthropic_streamed_thinking_reply("Let me think.", "sig-1", "Hello"),
        thinking_answer("sig-2", "ok"),
    ])
    .await;
    let agent = llm.anthropic_agent();
    let mut stream = agent.run_stream("question").await.unwrap();
    let progress = stream.progress();
    read_until(&mut stream, |e| matches!(e, AgentEvent::ReasoningDelta(_))).await;
    drop(stream);

    let conversation = go_on(&agent, &progress).await;

    assert_eq!(conversation.messages, [Message::user("question")]);
    let request = request_json(&llm, 1);
    let messages = request["messages"].as_array().unwrap();
    assert!(messages.iter().all(|m| m["role"] == "user"), "{messages:?}");
}

#[tokio::test]
async fn stopped_in_the_text() {
    let llm = MockLlm::start(vec![
        anthropic_stream(
            &[
                thinking("Let me think.", "sig-1"),
                json!({ "type": "text", "text": "Hel" }),
                json!({ "type": "text", "text": "lo" }),
            ],
            "end_turn",
        ),
        thinking_answer("sig-2", "ok"),
    ])
    .await;
    let agent = llm.anthropic_agent();
    let mut stream = agent.run_stream("question").await.unwrap();
    let progress = stream.progress();
    read_until(&mut stream, |e| matches!(e, AgentEvent::TextDelta(_))).await;
    drop(stream);

    let conversation = go_on(&agent, &progress).await;

    assert_eq!(
        conversation.messages,
        [Message::user("question"), Message::assistant("Hel")]
    );
    assert!(sent_signatures(&llm, 1).is_empty());
    let request = request_json(&llm, 1);
    let last = request["messages"].as_array().unwrap().last().unwrap();
    assert_eq!(last["role"], "user");
    assert!(last.to_string().contains("go on"));
}

#[tokio::test]
async fn stopped_while_the_first_of_two_tools_runs() {
    use futures_util::StreamExt;

    /// `echo` that never finishes.
    struct HangingToolBox;

    #[async_trait]
    impl ToolBox for HangingToolBox {
        fn tools_definitions(&self) -> Result<Vec<Tool>, ToolError> {
            Ok(vec![Tool::new("echo")])
        }

        async fn call_tool(&self, _call: &ToolCall) -> ToolResult<ToolReturn> {
            std::future::pending().await
        }
    }

    let tool_use = |id| json!({ "type": "tool_use", "id": id, "name": "echo", "input": {} });
    let llm = MockLlm::start(vec![
        anthropic_stream(
            &[
                thinking("I need tools.", "sig-1"),
                tool_use("call_1"),
                tool_use("call_2"),
            ],
            "tool_use",
        ),
        thinking_answer("sig-2", "ok"),
    ])
    .await;
    let agent = llm.anthropic_agent().with_toolbox(HangingToolBox);
    let mut stream = agent.run_stream("question").await.unwrap();
    let progress = stream.progress();
    read_until(&mut stream, |e| matches!(e, AgentEvent::ToolCall(_))).await;
    let running = std::time::Duration::from_millis(50);
    assert!(tokio::time::timeout(running, stream.next()).await.is_err());
    drop(stream);

    go_on(&agent, &progress).await;

    assert_eq!(sent_signatures(&llm, 1), ["sig-1"]);
    assert_eq!(sent_blocks(&llm, 1, "tool_use").len(), 2);
    let results: Vec<(Value, Value)> = sent_blocks(&llm, 1, "tool_result")
        .into_iter()
        .map(|block| (block["tool_use_id"].clone(), block["content"].clone()))
        .collect();
    assert_eq!(
        results,
        [
            (
                json!("call_1"),
                json!(
                    "Tool call was interrupted before it finished. It may already have had effects."
                )
            ),
            (
                json!("call_2"),
                json!("Tool was not executed because the run was stopped")
            ),
        ]
    );
    assert_eq!(progress.usage().input_tokens, 1);
}

#[tokio::test]
async fn a_cut_off_answer_can_be_kept() {
    let llm = MockLlm::start(vec![anthropic_stream(
        &[
            thinking("Let me think.", "sig-1"),
            json!({ "type": "text", "text": "Hel" }),
        ],
        "max_tokens",
    )])
    .await;
    let stream = llm
        .anthropic_agent()
        .run_stream::<String>("question")
        .await
        .unwrap();
    let progress = stream.progress();

    let error = stream.finish().await.unwrap_err();

    assert!(matches!(error, AgentError::MaxTokens { .. }), "{error:?}");
    assert_eq!(
        progress.new_messages(),
        [Message::user("question"), Message::assistant("Hel")]
    );
}

#[tokio::test]
async fn progress_of_a_finished_run_matches_its_result() {
    let llm = MockLlm::start(vec![
        streamed_tool_call_reply(),
        streamed_text_reply(&["Hel", "lo"]),
    ])
    .await;
    let stream = llm
        .agent()
        .with_toolbox(EchoToolBox)
        .run_stream::<String>("question")
        .await
        .unwrap();
    let progress = stream.progress();

    let result = stream.finish().await.unwrap();

    assert_eq!(progress.new_messages(), result.new_messages);
    assert_eq!(progress.usage(), result.usage);
}

#[tokio::test]
async fn thinking_after_other_content_is_not_sent() {
    // genai sends all thinking before the text, where the second block would not be valid
    let blocks = [
        thinking("Let me think.", "sig-1"),
        json!({ "type": "text", "text": "Looking it up." }),
        thinking("Calling the tool.", "sig-2"),
        json!({ "type": "tool_use", "id": "call_1", "name": "echo", "input": {} }),
    ];
    let llm = MockLlm::start(vec![
        anthropic_reply(json!(blocks), "tool_use"),
        thinking_answer("sig-3", "ok"),
        anthropic_stream(&blocks, "tool_use"),
        anthropic_streamed_thinking_reply("Done.", "sig-3", "ok"),
        thinking_answer("sig-4", "ok"),
    ])
    .await;
    let agent = llm.anthropic_agent().with_toolbox(EchoToolBox);

    let awaited: AgentResult<String> = agent.run("question").await.unwrap();
    let stream = agent.run_stream::<String>("question").await.unwrap();
    let streamed = stream.finish().await.unwrap();

    assert_eq!(sent_signatures(&llm, 1), ["sig-1"]);
    assert_eq!(sent_signatures(&llm, 3), ["sig-1"]);
    assert_eq!(sent_blocks(&llm, 3, "tool_use").len(), 1);
    // The history keeps all of it, in the order the model wrote it
    assert_eq!(
        streamed.new_messages[1].parts,
        awaited.new_messages[1].parts
    );

    // The thinking created after it is valid
    let mut history = streamed.new_messages;
    ask(&agent, &mut history, "next").await;
    assert_eq!(sent_signatures(&llm, 4), ["sig-1", "sig-3"]);
}

#[tokio::test]
async fn stopped_after_only_white_space() {
    let llm = MockLlm::start(vec![anthropic_stream(
        &[
            json!({ "type": "text", "text": "\n\n" }),
            json!({ "type": "text", "text": "Hello" }),
        ],
        "end_turn",
    )])
    .await;
    let mut stream = llm.anthropic_agent().run_stream("question").await.unwrap();
    let progress = stream.progress();
    read_until(&mut stream, |e| matches!(e, AgentEvent::TextDelta(_))).await;
    drop(stream);

    // Anthropic rejects a text block without visible text
    assert_eq!(progress.new_messages(), [Message::user("question")]);
}

#[tokio::test]
async fn an_answer_that_ends_too_early_is_an_error_and_can_be_kept() {
    let (status, body) = anthropic_streamed_thinking_reply("Let me think.", "sig-1", "Hel");
    let cut = body.rfind("event: content_block_stop").unwrap();
    let llm = MockLlm::start(vec![(status, body[..cut].to_string())]).await;
    let stream = llm
        .anthropic_agent()
        .run_stream::<String>("question")
        .await
        .unwrap();
    let progress = stream.progress();

    let error = stream.finish().await.unwrap_err();

    assert!(matches!(error, AgentError::Llm(_)), "{error:?}");
    assert!(error.is_transient());
    assert_eq!(llm.requests().len(), 1);
    assert_eq!(
        progress.new_messages(),
        [Message::user("question"), Message::assistant("Hel")]
    );
}

#[tokio::test]
async fn a_refusal_without_an_answer_is_an_error_and_not_asked_again() {
    // Anthropic bills some refusals, so asking again costs money and gives the same answer
    let llm = MockLlm::start(vec![
        anthropic_reply(json!([]), "refusal"),
        anthropic_stream(&[], "refusal"),
    ])
    .await;
    let agent = llm.anthropic_agent();

    let error = agent.run::<String>("question").await.unwrap_err();
    assert!(matches!(error, AgentError::ContentFilter), "{error:?}");
    let stream = agent.run_stream::<String>("question").await.unwrap();
    let error = stream.finish().await.unwrap_err();
    assert!(matches!(error, AgentError::ContentFilter), "{error:?}");

    assert!(!error.is_transient());
    assert_eq!(llm.requests().len(), 2);
}
#[tokio::test]
async fn prompt_cache_marks_the_system_and_the_last_message_for_anthropic() {
    let llm = MockLlm::start(vec![anthropic_text_reply("ok")]).await;

    let result: AgentResult<String> = llm
        .anthropic_agent()
        .with_prompt_cache(PromptCache::default())
        .run("hi")
        .await
        .unwrap();
    assert_eq!(result.answer, "ok");

    let body = request_json(&llm, 0);
    // The system prompt is a marked system-role message, not a plain string
    assert_eq!(
        body["system"][0]["cache_control"],
        json!({ "type": "ephemeral" }),
        "system: {}",
        body["system"]
    );
    // The last content block of the last message carries the marker
    let last_message = body["messages"].as_array().unwrap().last().unwrap();
    let last_block = last_message["content"].as_array().unwrap().last().unwrap();
    assert_eq!(last_block["cache_control"], json!({ "type": "ephemeral" }));
    // The default TTL is serialized without an explicit ttl
    assert!(!llm.requests()[0].contains("ttl"));
}

#[tokio::test]
async fn one_hour_ttl_sets_the_one_hour_breakpoint() {
    let llm = MockLlm::start(vec![anthropic_text_reply("ok")]).await;

    let _: AgentResult<String> = llm
        .anthropic_agent()
        .with_prompt_cache(PromptCache::default().with_ttl(CacheTtl::OneHour))
        .run("hi")
        .await
        .unwrap();

    let body = request_json(&llm, 0);
    assert_eq!(
        body["system"][0]["cache_control"],
        json!({ "type": "ephemeral", "ttl": "1h" }),
        "system: {}",
        body["system"]
    );
}

#[tokio::test]
async fn no_prompt_cache_sends_no_cache_control() {
    let llm = MockLlm::start(vec![anthropic_text_reply("ok")]).await;

    let _: AgentResult<String> = llm.anthropic_agent().run("hi").await.unwrap();

    let body = request_json(&llm, 0);
    assert!(!llm.requests()[0].contains("cache_control"));
    // Without caching the system prompt is a plain string, not a message array
    assert_eq!(body["system"], json!("system"));
}

#[tokio::test]
async fn prompt_cache_does_not_change_openai_requests() {
    let llm = MockLlm::start(vec![text_reply("ok")]).await;

    let result: AgentResult<String> = llm
        .agent()
        .with_prompt_cache(PromptCache::default())
        .run("hi")
        .await
        .unwrap();
    assert_eq!(result.answer, "ok");

    // The OpenAI adapter ignores the markers; nothing extra goes over the wire
    assert!(!llm.requests()[0].contains("cache_control"));
    assert!(!llm.requests()[0].contains("prompt_cache_options"));
}

#[tokio::test]
async fn prompt_cache_marks_every_iteration_of_a_tool_loop() {
    let llm = MockLlm::start(vec![
        anthropic_tool_call_reply(),
        anthropic_text_reply("done"),
    ])
    .await;

    let result: AgentResult<String> = llm
        .anthropic_agent()
        .with_toolbox(EchoToolBox)
        .with_prompt_cache(PromptCache::default())
        .run("question")
        .await
        .unwrap();
    assert_eq!(result.answer, "done");

    let bodies = llm.requests();
    assert_eq!(bodies.len(), 2);
    for (index, recorded) in bodies.iter().enumerate() {
        let body: Value = serde_json::from_str(recorded).unwrap();
        // The static prefix marker is on the system message of every request
        assert_eq!(
            body["system"][0]["cache_control"],
            json!({ "type": "ephemeral" }),
            "request {index}: {}",
            body["system"]
        );
        // The marker of the last message is present in every request and moves forward:
        // onto the user prompt of iteration 1, onto the tool result of iteration 2
        let messages = body["messages"].as_array().unwrap();
        let last_block = messages.last().unwrap()["content"]
            .as_array()
            .unwrap()
            .last()
            .unwrap();
        assert_eq!(
            last_block["cache_control"],
            json!({ "type": "ephemeral" }),
            "request {index}"
        );
        // Anthropic answers 400 when a request exceeds four breakpoints
        assert!(body.to_string().matches("\"cache_control\"").count() <= 4);
    }
}

#[tokio::test]
async fn per_run_prompt_cache_overrides_the_agent_and_survives_chat_options() {
    let llm = MockLlm::start(vec![anthropic_text_reply("ok")]).await;

    let result: AgentResult<String> = llm
        .anthropic_agent()
        .run("hi")
        .with_prompt_cache(PromptCache::default())
        .with_chat_options(ChatOptions::default().with_temperature(0.5))
        .await
        .unwrap();
    assert_eq!(result.answer, "ok");

    let body = request_json(&llm, 0);
    // The per-run cache setting applies although the agent has none
    assert_eq!(
        body["system"][0]["cache_control"],
        json!({ "type": "ephemeral" }),
        "system: {}",
        body["system"]
    );
    // Caching is a separate setting from ChatOptions: the temperature still goes out
    assert_eq!(body["temperature"], json!(0.5));
}

#[tokio::test]
async fn streamed_run_marks_every_call() {
    let llm = MockLlm::start(vec![
        anthropic_streamed_tool_call_reply(),
        anthropic_streamed_text_reply("done"),
    ])
    .await;

    let result: AgentResult<String> = llm
        .anthropic_agent()
        .with_toolbox(EchoToolBox)
        .with_prompt_cache(PromptCache::default())
        .run_stream::<String>("question")
        .await
        .unwrap()
        .finish()
        .await
        .unwrap();
    assert_eq!(result.answer, "done");

    // The streamed tool loop makes both calls, and both carry the markers like the
    // non-streaming run does
    let bodies = llm.requests();
    assert_eq!(bodies.len(), 2);
    for (index, recorded) in bodies.iter().enumerate() {
        let body: Value = serde_json::from_str(recorded).unwrap();
        assert_eq!(
            body["system"][0]["cache_control"],
            json!({ "type": "ephemeral" }),
            "request {index}: {}",
            body["system"]
        );
        let messages = body["messages"].as_array().unwrap();
        let last_block = messages.last().unwrap()["content"]
            .as_array()
            .unwrap()
            .last()
            .unwrap();
        assert_eq!(
            last_block["cache_control"],
            json!({ "type": "ephemeral" }),
            "request {index}"
        );
        assert!(body.to_string().matches("\"cache_control\"").count() <= 4);
    }
}
