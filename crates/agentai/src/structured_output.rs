// This module contains no code: it only adds a page to the documentation.
//! # Structured Output
//!
//! An answer can be any Rust type instead of text. Derive `serde::Deserialize` and
//! `schemars::JsonSchema` for it and name it as the type of the result: the agent sends its JSON
//! schema to the model and parses the answer.
//!
//! ```no_run
//! use agentai::{Agent, AgentResult};
//! use schemars::JsonSchema;
//! use serde::Deserialize;
//!
//! #[derive(Deserialize, JsonSchema)]
//! struct City {
//!     name: String,
//!     /// The river it lies on, if any
//!     river: Option<String>,
//!     /// The three best known sights
//!     sights: Vec<String>,
//! }
//!
//! # async fn example(agent: Agent) -> Result<(), agentai::AgentError> {
//! let result: AgentResult<City> = agent.run("Tell me about the capital of Poland").await?;
//! println!("{} has {} sights", result.answer.name, result.answer.sights.len());
//! # Ok(())
//! # }
//! ```
//!
//! It works with tools and with [`run_stream`](crate::Agent::run_stream) too; the stream then
//! gives pieces of the JSON, and the parsed answer at the end.
//!
//! ## Designing the type
//!
//! - Doc comments on the fields are part of the schema. The model reads them as instructions.
//! - Use enums where only some values make sense, `Option` for what may be unknown, and `Vec` for
//!   lists.
//! - Not every provider supports all of JSON Schema. Plain structs, enums without data, lists and
//!   options work best. Anthropic accepts no maps, no recursive types and no limits on numbers. An
//!   unsigned integer such as `u32` adds such a limit (`minimum: 0`).
//! - Do not add a field for the model's thinking or step-by-step reasoning. Claude models can refuse
//!   such requests, and bill the refusal. Ask for a short explanation of the answer instead.
//!
//! ## Errors
//!
//! - [`AgentError::InvalidAnswer`](crate::AgentError::InvalidAnswer): the answer does not match the
//!   type. It holds the text of the model.
//! - [`AgentError::ContentFilter`](crate::AgentError::ContentFilter): the model refused to answer.
//! - [`AgentError::MaxTokens`](crate::AgentError::MaxTokens): the answer was cut off, so the JSON is
//!   not complete.
//!
//! The example [`struct_output`](crate::examples::struct_output) is a complete program.
