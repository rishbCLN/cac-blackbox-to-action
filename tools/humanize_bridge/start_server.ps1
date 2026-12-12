param(
  [ValidateSet("api", "llm", "echo")]
  [string]$Backend = "api",
  [int]$Port = 8765,
  [string]$ApiUrl = "",
  [string]$ApiKey = "",
  [string]$LlmUrl = "",
  [string]$LlmModel = "",
  [string]$LlmKey = ""
)

$cmdArgs = @(
  (Join-Path $PSScriptRoot "server.py"),
  "--backend", $Backend,
  "--port", $Port
)

if ($ApiUrl)   { $cmdArgs += @("--api-url", $ApiUrl) }
if ($ApiKey)   { $cmdArgs += @("--api-key", $ApiKey) }
if ($LlmUrl)   { $cmdArgs += @("--llm-url", $LlmUrl) }
if ($LlmModel) { $cmdArgs += @("--llm-model", $LlmModel) }
if ($LlmKey)   { $cmdArgs += @("--llm-key", $LlmKey) }

Write-Host "Starting Headless Humanizer Bridge on http://127.0.0.1:$Port (backend=$Backend)..."
& python @cmdArgs
