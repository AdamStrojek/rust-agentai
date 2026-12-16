use agentai::tool::{
    ToolBoxSet,
    web::{WebFetchToolBox, WebSearchToolBox},
};
use agentai::{Agent, AgentResult};
use anyhow::Result;
use log::{LevelFilter, info};
use schemars::JsonSchema;
use serde::Deserialize;
use simplelog::{ColorChoice, ConfigBuilder, TermLogger, TerminalMode};

const SYSTEM: &str = "You answer questions with the web search and the content of the pages it \
    finds. Recommend only what you have found there.";

// A structured answer works together with tools
#[derive(Deserialize, JsonSchema, Debug)]
struct Recommendations {
    /// At most five libraries
    libraries: Vec<Library>,
}

#[derive(Deserialize, JsonSchema, Debug)]
struct Library {
    name: String,
    /// Link to the page of the library
    url: String,
    /// What it is good for, in one sentence
    description: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    TermLogger::init(
        LevelFilter::Trace,
        // Show the tool calls `agentai` logs, but not the details of other crates
        ConfigBuilder::new()
            .add_filter_allow_str("agentai")
            .add_filter_allow_str(module_path!())
            .build(),
        TerminalMode::Mixed,
        ColorChoice::Auto,
    )?;

    let api_key = std::env::var("BRAVE_API_KEY")?;
    let mut toolbox = ToolBoxSet::new();
    toolbox.add_tool(WebSearchToolBox::new(&api_key));
    toolbox.add_tool(WebFetchToolBox::new());

    // The provider comes from the model name, for example `claude-haiku-5-5` or
    // `omlx::Qwen3.8-27B-4bit`; its API key and endpoint come from the provider's environment
    // variables, for example `ANTHROPIC_API_KEY` or `OMLX_ENDPOINT`.
    let model = std::env::var("AGENTAI_MODEL").unwrap_or("claude-haiku-5-5".to_string());
    // Every search and page takes a model call, so leave room for more than the default five
    let agent = Agent::new(&model, SYSTEM)?
        .with_toolbox(toolbox)
        .with_max_iterations(10);

    let question = "Which Rust libraries are good for building terminal user interfaces?";
    info!("Question: {question}");
    let result: AgentResult<Recommendations> = agent.run(question).await?;
    for library in result.answer.libraries {
        info!(
            "{} ({}): {}",
            library.name, library.url, library.description
        );
    }

    Ok(())
}
