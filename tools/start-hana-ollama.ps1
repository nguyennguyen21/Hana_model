$ErrorActionPreference = 'Stop'

$ProjectRoot = Split-Path -Parent $PSScriptRoot
$Model = if ($env:HANA_OLLAMA_MODEL) { $env:HANA_OLLAMA_MODEL } else { 'qwen3:1.7b' }
$OllamaUrl = 'http://127.0.0.1:11434'
Remove-Item Env:HANA_CHAT_BACKEND -ErrorAction SilentlyContinue

Set-Location $ProjectRoot

$OllamaCommand = Get-Command ollama -ErrorAction SilentlyContinue
if (-not $OllamaCommand) {
    $KnownOllama = Join-Path $env:LOCALAPPDATA 'Programs\Ollama\ollama.exe'
    if (Test-Path -LiteralPath $KnownOllama) {
        $OllamaExe = $KnownOllama
    } else {
        throw 'Ollama was not found. Install Ollama for Windows, open a new PowerShell window, then run this script again.'
    }
} else {
    $OllamaExe = $OllamaCommand.Source
}

$ApiListener = Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue
if ($ApiListener) {
    throw 'Port 8000 is already in use. Stop the existing API manually; this script will not terminate it.'
}

try {
    Invoke-RestMethod -Uri "$OllamaUrl/api/tags" -TimeoutSec 3 | Out-Null
} catch {
    Start-Process -FilePath $OllamaExe -ArgumentList 'serve' -WindowStyle Hidden
    $Ready = $false
    for ($Attempt = 0; $Attempt -lt 30; $Attempt++) {
        Start-Sleep -Seconds 2
        try {
            Invoke-RestMethod -Uri "$OllamaUrl/api/tags" -TimeoutSec 3 | Out-Null
            $Ready = $true
            break
        } catch { }
    }
    if (-not $Ready) { throw 'Ollama did not become ready at 127.0.0.1:11434. Check the Ollama app/logs and retry.' }
}

$Installed = & $OllamaExe list | Out-String
if ($Installed -notmatch [regex]::Escape($Model)) {
    Write-Host "Pulling pretrained model $Model ..." -ForegroundColor Cyan
    & $OllamaExe pull $Model
    if ($LASTEXITCODE -ne 0) { throw "Failed to pull model $Model (exit $LASTEXITCODE)." }
}

function Invoke-HanaModelCheck([object[]]$Messages) {
    $Body = @{
        model = $Model
        messages = $Messages
        stream = $false
        think = $false
        options = @{ temperature = 0.2; num_predict = 96; repeat_penalty = 1.08 }
    } | ConvertTo-Json -Depth 8
    $Result = Invoke-RestMethod -Method Post -Uri "$OllamaUrl/api/chat" -ContentType 'application/json' -Body $Body -TimeoutSec 180
    $Answer = [string]$Result.message.content
    if ([string]::IsNullOrWhiteSpace($Answer) -or $Answer.Trim().Length -lt 12) {
        throw 'Smoke gate failed: the pretrained model returned an empty or extremely short answer.'
    }
    if ($Answer.Contains([char]0xfffd) -or $Answer.Contains([char]0x00c3) -or $Answer.Contains([char]0x00c4) -or $Answer.Contains('<|')) {
        throw 'Smoke gate failed: the pretrained model returned invalid Unicode, mojibake or token artifacts.'
    }
    return $Answer.Trim()
}

$SystemPrompt = 'Bạn là Hana, trợ lý AI nói tiếng Việt tự nhiên, rõ ràng và trung thực. Trả lời trực tiếp, không tự bịa dữ kiện. Nếu thiếu thông tin quan trọng, hãy hỏi lại.'
$IdentityAnswer = Invoke-HanaModelCheck @(
    @{ role = 'system'; content = $SystemPrompt },
    @{ role = 'user'; content = 'Bạn là ai? Hãy giới thiệu ngắn gọn bằng tiếng Việt.' }
)
if ($IdentityAnswer -notmatch '(?i)Hana') { throw 'Smoke gate failed: the identity answer did not identify Hana.' }

$CapabilityAnswer = Invoke-HanaModelCheck @(
    @{ role = 'system'; content = $SystemPrompt },
    @{ role = 'user'; content = 'Bạn có thể giúp tôi những việc gì? Nêu một vài ví dụ cụ thể.' }
)
if ($CapabilityAnswer -notmatch '(?i)(lập trình|giải thích|viết|tìm kiếm|tài liệu|phân tích|học tập)') {
    throw 'Smoke gate failed: the capability answer did not describe useful tasks.'
}

$MathAnswer = Invoke-HanaModelCheck @(
    @{ role = 'system'; content = $SystemPrompt },
    @{ role = 'user'; content = '2 cộng 2 bằng mấy? Chỉ cần trả lời ngắn gọn.' }
)
if (-not ($MathAnswer.Contains('4') -or $MathAnswer.ToLowerInvariant().Contains('bốn'))) {
    throw 'Smoke gate failed: 2 + 2 was not answered correctly.'
}

$FirstTurn = Invoke-HanaModelCheck @(
    @{ role = 'system'; content = $SystemPrompt },
    @{ role = 'user'; content = 'Trong cuộc trò chuyện này, hãy nhớ rằng tôi tên An.' }
)
$SecondTurn = Invoke-HanaModelCheck @(
    @{ role = 'system'; content = $SystemPrompt },
    @{ role = 'user'; content = 'Trong cuộc trò chuyện này, hãy nhớ rằng tôi tên An.' },
    @{ role = 'assistant'; content = $FirstTurn },
    @{ role = 'user'; content = 'Tôi tên gì?' }
)
if ($SecondTurn -notmatch '(?i)\bAn\b') { throw 'Smoke gate failed: the model did not retain the name across two turns.' }

$SmokeDirectory = Join-Path $ProjectRoot 'reports\language\pretrained_smoke'
New-Item -ItemType Directory -Force -Path $SmokeDirectory | Out-Null
$SmokeReport = @{
    model = $Model
    provider = 'ollama_local'
    evaluated_at = (Get-Date).ToUniversalTime().ToString('o')
    smoke_gate = 'passed'
    held_out_quality_approval = $false
    checks = @(
        @{ name = 'vietnamese_identity'; passed = $true; answer = $IdentityAnswer },
        @{ name = 'capabilities'; passed = $true; answer = $CapabilityAnswer },
        @{ name = 'basic_arithmetic'; passed = $true; answer = $MathAnswer },
        @{ name = 'two_turn_context'; passed = $true; answer = $SecondTurn }
    )
}
$SmokePath = Join-Path $SmokeDirectory ("pretrained-smoke-{0}.json" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))
$SmokeReport | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $SmokePath -Encoding UTF8

$env:HANA_CHAT_BACKEND = 'ollama'
$env:HANA_OLLAMA_URL = $OllamaUrl
$env:HANA_OLLAMA_MODEL = $Model
$env:BIND_ADDR = '127.0.0.1:8000'

Write-Host "Hana chat backend: Ollama local / $Model" -ForegroundColor Green
Write-Host "Smoke gate: PASSED (report: $SmokePath)" -ForegroundColor Green
Write-Host 'This smoke gate is not a held-out quality approval or SFT promotion.' -ForegroundColor Yellow
Write-Host 'Production Hana scratch checkpoints remain isolated.' -ForegroundColor Yellow
Write-Host 'Dashboard: http://127.0.0.1:8000' -ForegroundColor Green
cargo run --release -p hana-api
