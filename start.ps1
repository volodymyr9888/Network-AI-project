param(
    [ValidateSet('tirex','chronos','bolt-tiny','bolt-small','bolt-base','t5-large','persistence')][string]$Model = 'tirex',
    [ValidateSet('cpu','cuda','auto')][string]$Device = 'cpu',
    [ValidateSet('interference','power','load')][string]$Cause = 'interference',
    [ValidateRange(1024,65535)][int]$Port = 8766,
    [int]$Seed = 0,
    [string]$Distro = 'opp_env',
    [ValidateSet('none','logistic','forest')][string]$Warning = 'forest',
    [switch]$Headless
)
$ErrorActionPreference = 'Stop'
$linuxProject = (& wsl -d $Distro -- wslpath -u $PSScriptRoot).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Cannot resolve project directory in WSL.' }
$liveArguments = @('live','--model',$Model,'--device',$Device,'--cause',$Cause,
    '--port',"$Port",'--seed',"$Seed",'--warning',$Warning)
if ($Headless) { $liveArguments += '--headless' }
& wsl -d $Distro --cd $linuxProject -- bash lab.sh @liveArguments
exit $LASTEXITCODE
