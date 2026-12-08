# SAM 3 fine-tuning experiments, mirroring run_all.ps1. Everything is logged to runs\run_sam3.log.
# Stop it at any time with:  Get-Process python | Stop-Process
Set-Location $PSScriptRoot
$env:HF_HUB_OFFLINE = '1'
$py = 'python'
function Step($label, $cmdArgs) {
    "=== $label  $(Get-Date -Format 'HH:mm:ss')" | Out-File runs\run_sam3.log -Append -Encoding utf8
    & $py @cmdArgs 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -notmatch 'Loading weights' } | Out-File runs\run_sam3.log -Append -Encoding utf8
}
# A': SAM 3 fine-tuned on own data only (no dacl10k)
Step 'SA train' @('src\sam3_ft.py','train','--data','own','--out','runs\sam3_own','--epochs','20','--lr','1e-4','--val_every','2')
Step 'SA test'  @('src\sam3_ft.py','eval','--ckpt','runs\sam3_own\best.pt','--split','test')
# B': SAM 3 fine-tuned on dacl10k, tested without seeing own data
Step 'SB train' @('src\sam3_ft.py','train','--data','dacl','--out','runs\sam3_dacl','--epochs','10','--lr','1e-4','--val_every','2','--val_n','100')
Step 'SB test'  @('src\sam3_ft.py','eval','--ckpt','runs\sam3_dacl\best.pt','--split','test')
# C': dacl10k, then own data
Step 'SC train' @('src\sam3_ft.py','train','--data','own','--init','runs\sam3_dacl\best.pt','--out','runs\sam3_dacl_ft','--epochs','20','--lr','3e-5','--val_every','2')
Step 'SC test'  @('src\sam3_ft.py','eval','--ckpt','runs\sam3_dacl_ft\best.pt','--split','test')
"=== ALL DONE  $(Get-Date -Format 'HH:mm:ss')" | Out-File runs\run_sam3.log -Append -Encoding utf8
