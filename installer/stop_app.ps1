param(
    [Parameter(Mandatory = $true)][string]$AppDir,
    [string]$RuntimeDir = ""
)

# Stop only processes that belong to this installation. Do not kill arbitrary
# python.exe processes: the runtime may be shared with other tools, and this
# project is often used from a developer shell.
$ErrorActionPreference = "Continue"
$roots = @()
foreach ($candidate in @($AppDir, $RuntimeDir)) {
    if ([string]::IsNullOrWhiteSpace($candidate)) { continue }
    try {
        $full = [IO.Path]::GetFullPath($candidate).TrimEnd('\')
    } catch {
        continue
    }
    if ($full -and ($roots -notcontains $full)) { $roots += $full }
}
if ($roots.Count -eq 0) { exit 0 }

$self = $PID
$parent = 0
try {
    $parent = [int](Get-CimInstance Win32_Process -Filter "ProcessId=$self" -ErrorAction Stop).ParentProcessId
} catch {
    $parent = 0
}

# The uninstaller itself lives under {app} and must survive. Its process name is
# uninsNNN.exe; the current PowerShell and its parent are excluded as well.
$targets = @()
try {
    $procs = Get-CimInstance Win32_Process -ErrorAction Stop
} catch {
    exit 0
}
foreach ($p in $procs) {
    $procId = [int]$p.ProcessId
    if ($procId -eq $self -or $procId -eq $parent) { continue }
    if ([string]$p.Name -match '^unins\d+\.exe$') { continue }

    $exe = [string]$p.ExecutablePath
    $cmd = [string]$p.CommandLine
    $hit = $false
    foreach ($root in $roots) {
        $prefix = $root.TrimEnd('\') + '\'
        if ($exe -and $exe.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
            $hit = $true
            break
        }
        if ($cmd -and $cmd.IndexOf($prefix, [StringComparison]::OrdinalIgnoreCase) -ge 0) {
            $hit = $true
            break
        }
    }
    if ($hit) { $targets += $p }
}

foreach ($p in $targets) {
    try {
        & taskkill.exe /F /T /PID ([int]$p.ProcessId) 2>$null | Out-Null
    } catch {
        # One stale process must not prevent the rest from being closed.
    }
}
exit 0
