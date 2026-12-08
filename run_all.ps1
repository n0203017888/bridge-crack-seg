# Runs the three experiments back to back. Everything is logged to runs\run_all.log.
# Stop it at any time with:  Get-Process python | Stop-Process
Set-Location $PSScriptRoot
$py = 'python'
function Step($label, $cmdArgs) {
    "=== $label  $(Get-Date -Format 'HH:mm:ss')" | Out-File runs\run_all.log -Append -Encoding utf8
    & $py @cmdArgs 2>&1 | ForEach-Object { "$_" } | Out-File runs\run_all.log -Append -Encoding utf8
}
New-Item -ItemType Directory -Force runs | Out-Null
# A: own data only (ImageNet-initialised encoder)
Step 'A train' @('src\crackseg.py','train','--data','own','--out','runs\own_only','--epochs','40','--lr','3e-4','--val_every','4')
Step 'A test'  @('src\crackseg.py','eval','--ckpt','runs\own_only\best.pt','--split','test')
# B: dacl10k pre-training, tested without fine-tuning
Step 'B train' @('src\crackseg.py','train','--data','dacl','--out','runs\dacl','--epochs','30','--lr','3e-4','--val_every','5')
Step 'B test'  @('src\crackseg.py','eval','--ckpt','runs\dacl\best.pt','--split','test')
# C: dacl10k pre-training, then fine-tuned on own data
Step 'C train' @('src\crackseg.py','train','--data','own','--init','runs\dacl\best.pt','--out','runs\dacl_ft','--epochs','40','--lr','1e-4','--val_every','4')
Step 'C test'  @('src\crackseg.py','eval','--ckpt','runs\dacl_ft\best.pt','--split','test')
"=== ALL DONE  $(Get-Date -Format 'HH:mm:ss')" | Out-File runs\run_all.log -Append -Encoding utf8
