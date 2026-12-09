"""Retain the rejected historical model and both loader failure modes.

This replays read-only preflights for a durable record. It never trains.
"""
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent


def main():
    logdir=ROOT/'logs';logdir.mkdir(exist_ok=True)
    prefix="import os; os.environ['TF_CPP_MIN_LOG_LEVEL']='2'\n"
    direct=prefix+"""
import tensorflow as tf
tf.keras.models.load_model('sources/models/gbm_exp_k/NN_phi_final.keras',compile=False)
"""
    quant_only=prefix+"""
import json,zipfile,tensorflow as tf
with zipfile.ZipFile('sources/models/gbm_exp_k/NN_phi_final.keras') as z:
 cfg=json.loads(z.read('config.json'))
 for layer in cfg['config']['layers']:
  c=layer['config']
  if 'quantization_config' in c: assert c.pop('quantization_config') is None
 cfg['compile_config']=None
 tf.keras.models.model_from_json(json.dumps(cfg))
"""
    legacy=prefix+"""
import json,numpy as np
from pathlib import Path
from frozen_models import load_frozen,evaluate
p=Path('sources/git_snapshot/models/runs/synthetic_paper_large_dataset_constant_vol')
model,rec=load_frozen(p/'NN_phi_final.keras')
meta=json.loads((p/'metadata.json').read_text())
K=np.linspace(0,100000,20001);out={'K':K}
trap=getattr(np,'trapezoid',None) or np.trapz
for T in [.5,1.,1.5]:
 C,d,f=evaluate(model,meta,K,T)
 out['f_'+str(T)]=f
 print(json.dumps(dict(T=T,mass=float(trap(f,K)),negative_mass=float(-trap(np.minimum(f,0),K)),mean=float(trap(K*f,K)),forward=float(1000*np.exp(.04*T)),C0=float(C[0]))))
np.savez_compressed('logs/rejected_legacy_model_arrays.npz',**out)
"""
    cases=[('direct_new_model_load',direct,1),('quantization_only_adapter',quant_only,1),
           ('historical_legacy_density',legacy,0)]
    records=[]
    for name,code,expected in cases:
        proc=subprocess.run([sys.executable,'-c',code],cwd=ROOT,capture_output=True,text=True)
        text='Read-only preflight replay\n'+code+'\nEXIT_STATUS='+str(proc.returncode)+'\n\nSTDOUT\n'+proc.stdout+'\nSTDERR\n'+proc.stderr
        (logdir/(name+'.log')).write_text(text)
        assert proc.returncode==expected,(name,proc.returncode)
        records.append(dict(name=name,exit_status=proc.returncode,expected_exit_status=expected,
                            accepted_for_final_figure=False,log=name+'.log'))
    (logdir/'preflight_record.json').write_text(json.dumps(records,indent=2)+'\n')
    print('Preserved two rejected loader attempts and the rejected legacy density; all original weights untouched.')


if __name__=='__main__':main()
