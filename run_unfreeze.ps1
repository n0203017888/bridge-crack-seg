# DINOv3 + M2F on the 70/10/20 dacl10k split: how many of the 24 ViT blocks to unfreeze.
# 0 blocks = runs\dino_m2f_dacl712 (already trained); here the last 6 blocks (lr 1e-5; head lr 1e-4 as before).
# 12 and 24 blocks were planned (both need --grad_ckpt to fit in 24 GB) but dropped on 2026-12-02 at the user's request.
# Same data, crops, epochs (20), val every 2 epochs and checkpoint rule as the frozen run.
# Each model is then scored on the test split with eval_dacl_test.py (h-flip TTA), the frozen one too, so all four use
# the same evaluation code. Progress: runs\run_unfreeze.log; per run: <run dir>\train.log, eval_dacl_test.log.
# Stop it at any time with:  Get-Process python | Stop-Process
Set-Location $PSScriptRoot
$env:HF_HUB_OFFLINE = '1'
$log = 'runs\run_unfreeze.log'
function Step($label, $out, $cmdArgs) {
    "=== $label  $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File $log -Append -Encoding utf8
    & python @cmdArgs 2>&1 | ForEach-Object { "$_" } | Out-File $out -Append -Encoding utf8
    "    exit $LASTEXITCODE  $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File $log -Append -Encoding utf8
}
Step 'eval uf0' 'runs\dino_m2f_dacl712\eval_dacl_test.log' @('src\eval_dacl_test.py', 'dino', 'runs\dino_m2f_dacl712\best.pt')
foreach ($k in @(6)) {
    $out = "runs\dino_m2f_dacl712_uf$k"
    New-Item -ItemType Directory -Force $out | Out-Null
    $tr = @('src\dino_m2f.py', '--vram_gb', '24', 'train', '--head', 'm2f', '--data', 'dacl712', '--out', $out,
            '--unfreeze', "$k", '--bb_lr', '1e-5')
    if ($k -gt 6) { $tr += '--grad_ckpt' }     # 12 and 24 blocks do not fit in 24 GB without it
    Step "train uf$k" "$out\train.log" $tr
    Step "eval uf$k" "$out\eval_dacl_test.log" @('src\eval_dacl_test.py', 'dino', "$out\best.pt")
}
"=== ALL DONE  $(Get-Date -Format 'yyyy-MM-dd HH:mm:ss')" | Out-File $log -Append -Encoding utf8
