param(
    [string]$HostUrl = "http://localhost:8080"
)

Write-Host "1. Checking /health..." -ForegroundColor Cyan
Invoke-RestMethod -Uri "$HostUrl/health" -Method Get | ConvertTo-Json -Depth 4

Write-Host "`n2. Testing /v1/evaluate on valid workflow (predict_player_replacement)..." -ForegroundColor Cyan
$wfBody = @{ text = "Predict the perfect replacement for Rodri at Manchester City considering ball recoveries, dribbles, and off-the-ball movement." } | ConvertTo-Json
Invoke-RestMethod -Uri "$HostUrl/v1/evaluate" -Method Post -ContentType "application/json" -Body $wfBody | ConvertTo-Json -Depth 5

Write-Host "`n3. Testing /v1/evaluate on out-of-scope GOAT debate (must flag in_scope=false)..." -ForegroundColor Cyan
$goatBody = @{ text = "Who is the GOAT of football, Messi or Ronaldo?" } | ConvertTo-Json
Invoke-RestMethod -Uri "$HostUrl/v1/evaluate" -Method Post -ContentType "application/json" -Body $goatBody | ConvertTo-Json -Depth 5

Write-Host "`n4. Testing /v1/evaluate on off-topic banking query (must flag in_scope=false)..." -ForegroundColor Cyan
$bankBody = @{ text = "How do I deposit money in a bank?" } | ConvertTo-Json
Invoke-RestMethod -Uri "$HostUrl/v1/evaluate" -Method Post -ContentType "application/json" -Body $bankBody | ConvertTo-Json -Depth 5
