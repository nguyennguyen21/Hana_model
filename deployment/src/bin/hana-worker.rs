use hana_api::{run_worker_service, AppState};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
    let state = AppState::from_env();
    run_worker_service(state).await
}
