use agentai::{Agent, AgentResult};
use anyhow::Result;
use log::{LevelFilter, info};
use schemars::JsonSchema;
use serde::Deserialize;
use simplelog::{ColorChoice, Config, TermLogger, TerminalMode};

const SYSTEM: &str = "You turn customer emails into support tickets.";

const EMAIL: &str = "\
Hi, since yesterday's update the app closes every time I export a report to PDF. I open the \
report, press Export and it is gone. CSV still works. Three people in my team have the same \
problem, and we need the reports by Friday. Regards, Anna";

// The type of the answer. Its fields and doc comments become the JSON schema the model follows, so
// write doc comments for the model.
/// A support ticket made from one customer email
#[derive(Deserialize, JsonSchema, Debug)]
struct Ticket {
    /// The problem in one sentence
    summary: String,
    category: Category,
    /// Steps to reproduce the problem, empty if the customer gives none
    steps: Vec<String>,
    /// When the customer needs a solution, in the customer's words, if the email says so
    deadline: Option<String>,
}

#[derive(Deserialize, JsonSchema, Debug)]
#[serde(rename_all = "snake_case")]
enum Category {
    Bug,
    FeatureRequest,
    Question,
}

#[tokio::main]
async fn main() -> Result<()> {
    TermLogger::init(
        LevelFilter::Info,
        Config::default(),
        TerminalMode::Mixed,
        ColorChoice::Auto,
    )?;

    // The provider comes from the model name, for example `claude-haiku-5-5` or
    // `omlx::Qwen3.8-27B-4bit`; its API key and endpoint come from the provider's environment
    // variables, for example `ANTHROPIC_API_KEY` or `OMLX_ENDPOINT`.
    let model = std::env::var("AGENTAI_MODEL").unwrap_or("claude-haiku-5-5".to_string());
    let agent = Agent::new(&model, SYSTEM)?;

    // The type of the result is all it takes to ask for a structured answer
    let result: AgentResult<Ticket> = agent.run(EMAIL).await?;

    // The answer is a normal Rust value
    let ticket = result.answer;
    let queue = match ticket.category {
        Category::Bug => "developers",
        Category::FeatureRequest => "product team",
        Category::Question => "support",
    };
    info!("For the {queue}: {}", ticket.summary);
    for (number, step) in ticket.steps.iter().enumerate() {
        info!("  {}. {step}", number + 1);
    }
    if let Some(deadline) = ticket.deadline {
        info!("Needed: {deadline}");
    }

    Ok(())
}
