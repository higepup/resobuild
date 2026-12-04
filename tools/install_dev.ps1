# Link this clone's resobuild/ folder into Blender's add-ons folder (Windows), so Blender loads it from here.
#   tools\install_dev.ps1 -BlenderVersion 5.1
param([Parameter(Mandatory = $true)][string]$BlenderVersion)

$source = Join-Path (Split-Path -Parent $PSScriptRoot) "resobuild"
$addons = Join-Path $env:APPDATA "Blender Foundation\Blender\$BlenderVersion\scripts\addons"
$target = Join-Path $addons "resobuild"

New-Item -ItemType Directory -Force -Path $addons | Out-Null
if (Test-Path $target) {
    $item = Get-Item $target -Force
    if ($item.LinkType) { Write-Host "Already linked: $target -> $($item.Target)"; exit 0 }
    Write-Error "$target exists and is not a link; remove it first."; exit 1
}
New-Item -ItemType Junction -Path $target -Target $source | Out-Null
Write-Host "Linked $target -> $source"
Write-Host "Now enable 'ResoBuild' in Blender: Edit > Preferences > Add-ons."
