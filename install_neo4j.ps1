# Neo4j Desktop Installation Script for Windows

# Download Neo4j Desktop
Write-Host "Downloading Neo4j Desktop..."
$downloadUrl = "https://dist.neo4j.org/neo4j-desktop-offline-1.5.5-amd64-setup.exe"
$installerPath = "$env:TEMP\neo4j-desktop-setup.exe"

try {
    Invoke-WebRequest -Uri $downloadUrl -OutFile $installerPath
    Write-Host "Download completed successfully."
} catch {
    Write-Host "Failed to download Neo4j Desktop: $_"
    exit 1
}

# Install Neo4j Desktop
Write-Host "Installing Neo4j Desktop..."
Start-Process -FilePath $installerPath -ArgumentList "/S" -Wait

# Clean up installer
Remove-Item $installerPath -Force

Write-Host "Neo4j Desktop installation completed."
Write-Host "Please launch Neo4j Desktop from your Start Menu to complete setup."