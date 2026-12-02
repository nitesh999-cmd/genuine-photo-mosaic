# Waits for new completed download(s) in the Downloads folder (compared with the
# snapshot taken before clicking Download), moves them into the working folder and
# unzips each into its own new subfolder.
param(
    [Parameter(Mandatory = $true)][string]$Batch,
    [int]$MaxWaitSec = 540,
    [int]$QuietSec = 25
)
$ErrorActionPreference = 'Stop'
$root = if ($env:MOSAIC_ROOT) { $env:MOSAIC_ROOT } else { Join-Path $env:USERPROFILE 'PhotoMosaic' }
$dl = Join-Path $env:USERPROFILE 'Downloads'
$before = (Import-Clixml (Join-Path $root 'work\downloads_before.xml')).Name
$deadline = (Get-Date).AddSeconds($MaxWaitSec)
$lastChange = Get-Date
$lastSig = ''
$done = $false
while ((Get-Date) -lt $deadline) {
    $new = @(Get-ChildItem $dl -Force | Where-Object { $before -notcontains $_.Name })
    $sig = ($new | ForEach-Object { "$($_.Name):$($_.Length)" }) -join '|'
    if ($sig -ne $lastSig) { $lastSig = $sig; $lastChange = Get-Date }
    $partial = @($new | Where-Object { $_.Extension -in '.crdownload', '.tmp' })
    $zips = @($new | Where-Object { $_.Extension -eq '.zip' })
    if ($zips.Count -gt 0 -and $partial.Count -eq 0 -and ((Get-Date) - $lastChange).TotalSeconds -ge $QuietSec) { $done = $true; break }
    Start-Sleep -Seconds 3
}
$new = @(Get-ChildItem $dl -Force | Where-Object { $before -notcontains $_.Name })
if (-not $done) {
    "TIMEOUT after $MaxWaitSec s. New entries in Downloads:"
    $new | Select-Object Name, Length | Format-Table -AutoSize
    exit 1
}
$other = @($new | Where-Object { $_.Extension -ne '.zip' })
if ($other.Count) { "NOTE: non-zip new files left untouched: " + (($other | ForEach-Object Name) -join ', ') }
$i = 0
foreach ($z in ($new | Where-Object { $_.Extension -eq '.zip' } | Sort-Object Name)) {
    $i++
    $dst = Join-Path $root ("zips\{0}_{1}" -f $Batch, $z.Name)
    Move-Item -LiteralPath $z.FullName -Destination $dst
    $out = Join-Path $root ("raw\{0}_part{1}" -f $Batch, $i)
    if (Test-Path $out) { throw "extract folder already exists: $out" }
    New-Item -ItemType Directory -Path $out | Out-Null
    Expand-Archive -LiteralPath $dst -DestinationPath $out
    $files = @(Get-ChildItem $out -Recurse -File)
    $ext = ($files | Group-Object { $_.Extension.ToLower() } | ForEach-Object { "$($_.Name)=$($_.Count)" }) -join ' '
    "{0}: {1:N0} bytes -> {2} files ({3}); left in Downloads: {4}" -f $z.Name, (Get-Item $dst).Length, $files.Count, $ext, (Test-Path $z.FullName)
}
