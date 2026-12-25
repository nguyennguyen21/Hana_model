use std::env;
use std::net::SocketAddr;

use hana_api::{build_router, AppState};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let state = AppState::from_env();
    if !state.model_loaded() {
        eprintln!(
            "Warning: model checkpoint not loaded: {}",
            state.checkpoint_path.display()
        );
    }
    if state.api_key.is_some() {
        println!("API key authentication is enabled (x-api-key or Authorization: Bearer)");
    }

    let address: SocketAddr = env::var("BIND_ADDR")
        .unwrap_or_else(|_| "0.0.0.0:8000".to_string())
        .parse()?;
    let listener = tokio::net::TcpListener::bind(address).await?;
    println!("Listening on http://{address}");
    println!("Dashboard: http://{address}/");
    axum::serve(listener, build_router(state))
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

async fn shutdown_signal() {
    let _ = tokio::signal::ctrl_c().await;
}
