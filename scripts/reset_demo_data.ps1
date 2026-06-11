Remove-Item -Recurse -Force data\uploads -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force data\chroma -ErrorAction SilentlyContinue
Remove-Item -Recurse -Force data\cache -ErrorAction SilentlyContinue

New-Item -ItemType Directory -Force data\uploads | Out-Null
New-Item -ItemType Directory -Force data\chroma | Out-Null
New-Item -ItemType Directory -Force data\cache | Out-Null

Write-Host "Demo data reset complete. .env was not modified."
