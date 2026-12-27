use std::env;
use std::error::Error;
use std::time::Duration;

use hana_api::auto_tune::hardware_json;
use reqwest::{Client, StatusCode, Url};
use serde_json::{json, Value};

const NODE_PROTOCOL_VERSION: u32 = 1;

struct AgentConfig {
    server_url: String,
    node_id: String,
    node_name: String,
    node_token: String,
    api_key: Option<String>,
    interval: Duration,
}

impl AgentConfig {
    fn from_env() -> Result<Self, Box<dyn Error>> {
        let server_url = env::var("HANA_SERVER_URL")?;
        validate_server_url(&server_url)?;
        let node_id = env::var("HANA_NODE_ID")?;
        let node_token = env::var("HANA_NODE_TOKEN")?;
        if node_token.trim().is_empty() {
            return Err("HANA_NODE_TOKEN must not be empty".into());
        }
        if !(3..=64).contains(&node_id.len())
            || !node_id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || b"-_".contains(&byte))
        {
            return Err("HANA_NODE_ID must be 3-64 ASCII letters, digits, '-' or '_'".into());
        }

        let fallback_name = env::var("COMPUTERNAME")
            .or_else(|_| env::var("HOSTNAME"))
            .unwrap_or_else(|_| node_id.clone());
        let node_name = env::var("HANA_NODE_NAME").unwrap_or(fallback_name);
        let interval_seconds = env::var("HANA_AGENT_INTERVAL_SECONDS")
            .ok()
            .and_then(|value| value.parse::<u64>().ok())
            .unwrap_or(10)
            .clamp(5, 25);

        Ok(Self {
            server_url: server_url.trim_end_matches('/').to_string(),
            node_id,
            node_name,
            node_token,
            api_key: env::var("HANA_API_KEY")
                .ok()
                .filter(|value| !value.trim().is_empty()),
            interval: Duration::from_secs(interval_seconds),
        })
    }
}

fn validate_server_url(value: &str) -> Result<Url, Box<dyn Error>> {
    let url = Url::parse(value)?;
    let host = url.host_str().unwrap_or_default();
    let loopback = host.eq_ignore_ascii_case("localhost")
        || host == "127.0.0.1"
        || host == "[::1]"
        || host == "::1";
    if url.scheme() != "https" && !(url.scheme() == "http" && loopback) {
        return Err(
            "HANA_SERVER_URL must use HTTPS; plain HTTP is allowed only for loopback testing"
                .into(),
        );
    }
    if url.host().is_none() {
        return Err("HANA_SERVER_URL must include a host".into());
    }
    Ok(url)
}

fn build_request<'a>(
    client: &'a Client,
    config: &'a AgentConfig,
    path: &str,
    body: &'a Value,
) -> reqwest::RequestBuilder {
    let mut request = client
        .post(format!("{}{path}", config.server_url))
        .header("x-hana-node-token", &config.node_token)
        .json(body);
    if let Some(api_key) = config.api_key.as_deref() {
        request = request.header("x-api-key", api_key);
    }
    request
}

async fn register(client: &Client, config: &AgentConfig) -> Result<(), Box<dyn Error>> {
    let body = json!({
        "node_id": config.node_id,
        "name": config.node_name,
        "agent_version": env!("CARGO_PKG_VERSION"),
        "protocol_version": NODE_PROTOCOL_VERSION,
        "hardware": hardware_json(),
        "status": "idle",
        "current_job_id": null,
    });
    let response = build_request(client, config, "/api/cluster/nodes/register", &body)
        .send()
        .await?;
    if !response.status().is_success() {
        let status = response.status();
        let detail = response.text().await.unwrap_or_default();
        return Err(format!("node registration failed ({status}): {detail}").into());
    }
    println!("Registered node '{}' with Hana server", config.node_id);
    Ok(())
}

async fn heartbeat(client: &Client, config: &AgentConfig) -> Result<(), Box<dyn Error>> {
    let body = json!({
        "status": "idle",
        "current_job_id": null,
        "hardware": hardware_json(),
    });
    let path = format!("/api/cluster/nodes/{}/heartbeat", config.node_id);
    let response = build_request(client, config, &path, &body).send().await?;
    if response.status() == StatusCode::NOT_FOUND {
        return Err("node registration was removed; agent will register again".into());
    }
    if !response.status().is_success() {
        let status = response.status();
        let detail = response.text().await.unwrap_or_default();
        return Err(format!("heartbeat failed ({status}): {detail}").into());
    }
    let result: Value = response.json().await?;
    println!(
        "Heartbeat accepted · node={} · status={}",
        config.node_id,
        result["node"]["status"].as_str().unwrap_or("unknown")
    );
    Ok(())
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn Error>> {
    let config = AgentConfig::from_env()?;
    let client = Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .timeout(Duration::from_secs(12))
        .user_agent(concat!("hana-node-agent/", env!("CARGO_PKG_VERSION")))
        .build()?;

    println!(
        "Hana Node Agent · node={} · interval={}s · server={}",
        config.node_id,
        config.interval.as_secs(),
        config.server_url
    );
    let mut registered = false;
    let mut ticker = tokio::time::interval(config.interval);
    ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
    loop {
        tokio::select! {
            signal = tokio::signal::ctrl_c() => {
                signal?;
                println!("Stopping Hana Node Agent");
                break;
            }
            _ = ticker.tick() => {
                if !registered {
                    match register(&client, &config).await {
                        Ok(()) => registered = true,
                        Err(error) => eprintln!("Node registration retry: {error}"),
                    }
                } else if let Err(error) = heartbeat(&client, &config).await {
                    eprintln!("Node heartbeat retry: {error}");
                    if error.to_string().contains("registration was removed") {
                        registered = false;
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::validate_server_url;

    #[test]
    fn remote_agent_requires_https_but_local_testing_can_use_loopback_http() {
        assert!(validate_server_url("https://hana.example.com").is_ok());
        assert!(validate_server_url("http://127.0.0.1:8000").is_ok());
        assert!(validate_server_url("http://localhost:8000").is_ok());
        assert!(validate_server_url("http://hana.example.com").is_err());
        assert!(validate_server_url("ftp://127.0.0.1").is_err());
    }
}
