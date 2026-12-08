"""Run nnU-Net commands with the same resource limits as the other experiments (low priority, 16 GB VRAM cap, 4 workers).
usage (with .venv_nnunet python):  python src/nnunet_run.py plan | train [trainer] | <any nnunetv2 entry args>
"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NN = os.path.join(ROOT, 'nnunet')
os.environ.update(nnUNet_raw=os.path.join(NN, 'raw'), nnUNet_preprocessed=os.path.join(NN, 'preprocessed'), nnUNet_results=os.path.join(NN, 'results'),
                  nnUNet_n_proc_DA='4', nnUNet_compile='f', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')

if __name__ == '__main__':
    import crackseg as c
    c.be_polite(16)
    cmd = sys.argv[1]
    if cmd == 'plan':
        from nnunetv2.experiment_planning.plan_and_preprocess_entrypoints import plan_and_preprocess_entry
        sys.argv = ['x', '-d', '501', '-c', '2d', '-npfp', '4', '-np', '4']
        plan_and_preprocess_entry()
    elif cmd == 'train':
        from nnunetv2.run.run_training import run_training_entry
        trainer = sys.argv[2] if len(sys.argv) > 2 else 'nnUNetTrainer_250epochs'
        sys.argv = ['x', '501', '2d', '0', '-tr', trainer] + sys.argv[3:]
        run_training_entry()
