use agentai::tool::mcp::McpToolBox;
use agentai::{Agent, AgentResult};
use anyhow::Result;
use log::{LevelFilter, info};
use simplelog::{ColorChoice, ConfigBuilder, TermLogger, TerminalMode};

const SYSTEM: &str = "You are a helpful assistant.";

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

    // The provider comes from the model name, for example `claude-haiku-5-5` or
    // `omlx::Qwen3.8-27B-4bit`; its API key and endpoint come from the provider's environment
    // variables, for example `ANTHROPIC_API_KEY` or `OMLX_ENDPOINT`.
    let model = std::env::var("AGENTAI_MODEL").unwrap_or("claude-haiku-5-5".to_string());
    let agent = Agent::new(&model, SYSTEM)?;

    // Starts the MCP server and talks to it over stdin and stdout. For a server that is already
    // running, use `McpToolBox::new_http`.
    let mcp_tools =
        McpToolBox::new("uvx", ["mcp-server-time", "--local-timezone", "UTC"], None).await?;

    let question = "What is the current time in Poland?";
    info!("Question: {question}");
    // The toolbox can also be set for one run only
    let result: AgentResult<String> = agent.run(question).with_toolbox(mcp_tools).await?;
    info!("Answer: {}", result.answer);

    Ok(())
}
