# Controls ComfyUI: comfyui.ps1 start|stop|status [-Cpu]
# Listens on 127.0.0.1 only; it has no sign-in, so never put it on the internet. Folders and port come from config.json.
param(
    [ValidateSet('start', 'stop', 'status')][string]$Action = 'status',
    [switch]$Cpu,              # no GPU: only to open the page or convert workflows
    [string[]]$Extra = @()     # extra ComfyUI flags
)
$cfg = Get-Content "$PSScriptRoot\config.example.json" -Raw | ConvertFrom-Json
if (Test-Path "$PSScriptRoot\config.json") {
    foreach ($p in (Get-Content "$PSScriptRoot\config.json" -Raw | ConvertFrom-Json).PSObject.Properties) {
        $cfg | Add-Member -NotePropertyName $p.Name -NotePropertyValue $p.Value -Force
    }
}
$root = if ([IO.Path]::IsPathRooted($cfg.comfy_root)) { $cfg.comfy_root } else { Join-Path $PSScriptRoot $cfg.comfy_root }
$root = [IO.Path]::GetFullPath($root)
$app = "$root\app\ComfyUI_windows_portable"
$port = ([uri]$cfg.comfy_url).Port

function Get-Comfy {
    Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -like "*$app*main.py*" }
}

switch ($Action) {
    'status' {
        $p = Get-Comfy
        if ($p) { "Running: pid $($p.ProcessId -join ', '), http://127.0.0.1:$port" } else { 'Stopped' }
    }
    'stop' {
        Get-Comfy | ForEach-Object { Stop-Process -Id $_.ProcessId -Force }
        'Stopped'
    }
    'start' {
        if (Get-Comfy) { "Already running: http://127.0.0.1:$port"; return }
        foreach ($name in @($cfg.stranger_programs) + @($cfg.engine.card_names)) {      # programs that fill the card
            if ($name -and -not $Cpu -and (Get-Process ($name -replace '\.exe$') -ErrorAction SilentlyContinue)) { "$name is using the card. Stop it first."; exit 1 }
        }
        New-Item -ItemType Directory -Force "$root\logs", "$root\input", "$root\output" | Out-Null
        $paths = "$root\models.yaml"                                    # tells ComfyUI where the models are
        if (-not (Test-Path $paths)) {
            $folders = 'diffusion_models', 'text_encoders', 'vae', 'loras', 'model_patches', 'latent_upscale_models', 'checkpoints'
            [IO.File]::WriteAllText($paths, "h3:`n  base_path: '$root\models'`n" + (($folders | ForEach-Object { "  ${_}: $_`n" }) -join ''))
        }
        $flags = @('-s', "$app\ComfyUI\main.py", '--windows-standalone-build', '--disable-auto-launch', '--listen', '127.0.0.1',
                   '--port', $port, '--disable-api-nodes', '--input-directory', "$root\input", '--output-directory', "$root\output",
                   '--extra-model-paths-config', $paths)
        if ($Cpu) { $flags += '--cpu' }
        $flags = ($flags + $Extra) | ForEach-Object { if ("$_" -match ' ') { "`"$_`"" } else { "$_" } }      # folders with a space in their name
        $log = "$root\logs\comfyui-$(Get-Date -Format 'yyyyMMdd-HHmmss')"
        Start-Process "$app\python_embeded\python.exe" -ArgumentList $flags -WorkingDirectory $app -WindowStyle Hidden `
            -RedirectStandardOutput "$log.out.log" -RedirectStandardError "$log.err.log"
        for ($i = 0; $i -lt 90; $i++) {
            Start-Sleep 1
            try { Invoke-RestMethod "http://127.0.0.1:$port/system_stats" -TimeoutSec 2 | Out-Null; "Ready: http://127.0.0.1:$port (log $log.err.log)"; return } catch {}
            if (-not (Get-Comfy)) { "Failed to start, see $log.err.log"; exit 1 }
        }
        "No answer after 90 s, see $log.err.log"; exit 1
    }
}
