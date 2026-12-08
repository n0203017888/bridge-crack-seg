# Save probability maps of the four zero-shot models on all 172 own images (for the false-positive analysis).
$ErrorActionPreference = 'Continue'
Set-Location c:\itri_bridge_crack
$env:HF_HUB_OFFLINE = '1'
$log = 'runs\run_preds.log'
"start $(Get-Date)" | Out-File $log -Encoding utf8
python src\save_preds.py sam3_dacl sam3ft runs\sam3_dacl\best.pt *>> $log
python src\save_preds.py convnext_dacl convnext runs\dacl\best.pt *>> $log
python src\save_preds.py sam3_zs_concrete sam3zs "concrete crack" *>> $log
.venv_nnunet\Scripts\python.exe src\save_preds.py nnunet_dacl nnunet nnunet\results\Dataset501_DaclCrack\nnUNetTrainer_250epochs__nnUNetPlans__2d *>> $log
"done $(Get-Date)" | Out-File $log -Append -Encoding utf8
