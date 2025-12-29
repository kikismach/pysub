$venvScripts = Join-Path $PSScriptRoot ".venv\Scripts"
$zipUrl = "https://www.gyan.dev/ffmpeg/builds/ffmpeg-release-essentials.zip"
$tempZip = "$venvScripts\ffmpeg_temp.zip"
$tempDir = "$venvScripts\ffmpeg_temp_dir"

Write-Host "1. Checking virtual environment at: $venvScripts"
if (!(Test-Path $venvScripts)) {
    Write-Error "Could not find the Scripts folder of the virtual environment. Make sure you have created the .venv"
    exit 1
}

Write-Host "2. Downloading FFmpeg (this may take a few seconds)..."
Invoke-WebRequest -Uri $zipUrl -OutFile $tempZip

Write-Host "3. Extracting files..."
Expand-Archive -Path $tempZip -DestinationPath $tempDir -Force

# Find where the .exe files are located within the extraction
$binFolder = Get-ChildItem -Path $tempDir -Recurse | Where-Object { $_.Name -eq "bin" -and $_.PSIsContainer } | Select-Object -First 1

if ($binFolder) {
    Write-Host "4. Copying ffmpeg.exe and ffprobe.exe to .venv\Scripts..."
    Copy-Item "$($binFolder.FullName)\ffmpeg.exe" -Destination $venvScripts -Force
    Copy-Item "$($binFolder.FullName)\ffprobe.exe" -Destination $venvScripts -Force
    Write-Host "Success! Files copied."
} else {
    Write-Error "Could not find the 'bin' folder inside the downloaded zip."
}

# Cleanup
Write-Host "5. Cleaning up temporary files..."
Remove-Item $tempZip -Force
Remove-Item $tempDir -Recurse -Force

Write-Host "---"
Write-Host "All done. Now pydub will be able to use FFmpeg within this environment."
