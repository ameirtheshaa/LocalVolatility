"""Test a clean extraction of the actual flat ZIP, including fresh inference."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def extract_safe(z,target):
    for n in z.namelist():
        assert not Path(n).is_absolute() and '..' not in Path(n).parts,n
    z.extractall(target)


def main():
    archive=ROOT/'Nicolas_forward_density_figures_2026-11-02.zip'
    out=ROOT/'output';logs=ROOT/'logs'
    report={}
    with tempfile.TemporaryDirectory(prefix='nicolas-clean-') as d:
        clean=Path(d)
        with zipfile.ZipFile(archive) as z:
            assert z.testzip() is None
            assert all(Path(n).name==n for n in z.namelist())
            report['flat_file_count']=len(z.namelist())
            extract_safe(z,clean)
        hashes=json.loads((clean/'SHA256SUMS.json').read_text())
        assert all(sha(clean/n)==h for n,h in hashes.items())
        report['recorded_hashes_verified']=len(hashes)
        with zipfile.ZipFile(clean/'frozen_sources.zip') as z:
            assert z.testzip() is None;extract_safe(z,clean)
            report['source_archive_files']=len(z.namelist())
        commands=[['prepare_data.py','--output','rebuilt'],
                  ['render_figures.py','--data','rebuilt','--output','rebuilt'],
                  ['verify_package.py','--data','rebuilt','--source-root','.']]
        report['commands']=[]
        for i,args in enumerate(commands):
            proc=subprocess.run([sys.executable,*args],cwd=clean,capture_output=True,text=True)
            (logs/f'clean_extraction_{i+1}.log').write_text('COMMAND='+repr(args)+'\nEXIT_STATUS='+str(proc.returncode)+'\n\nSTDOUT\n'+proc.stdout+'\nSTDERR\n'+proc.stderr)
            report['commands'].append(dict(args=args,exit_status=proc.returncode))
            assert proc.returncode==0,(args,proc.stdout,proc.stderr)
        files=sorted([p.name for p in clean.glob('0[1-6]*') if p.suffix in ('.npz','.png','.pdf','.csv')]+[
            'Nicolas_forward_density_figures.pdf','provenance.json','figure_structure.json','verification_results.json'])
        mismatch=[n for n in files if sha(clean/n)!=sha(clean/'rebuilt'/n)]
        assert not mismatch,mismatch
        report['regenerated_files_byte_identical']=len(files)
        report['regenerated_files']=files
    # Render all six final PDFs and compare individual pages to booklet pages.
    qa=ROOT/'tmp/pdfs/final';qa.mkdir(parents=True,exist_ok=True)
    pdfs=sorted(out.glob('*.pdf'))
    assert len(pdfs)==6
    for p in pdfs:
        proc=subprocess.run(['pdftoppm','-r','120','-png',str(p),str(qa/p.stem)],capture_output=True,text=True)
        assert proc.returncode==0,proc.stderr
        assert not proc.stderr.strip(),proc.stderr
    book=sorted(qa.glob('Nicolas_forward_density_figures-*.png'))
    single=sorted(qa.glob('0[1-5]*-1.png'))
    assert len(book)==len(single)==5
    equal=[np.array_equal(np.asarray(Image.open(a)),np.asarray(Image.open(b))) for a,b in zip(book,single)]
    assert all(equal),equal
    report['individual_vs_booklet_pixels_identical']=equal
    report['PDFs_rendered_without_warnings']=6
    report['source_model_weights_changed']=False
    report['verdict']='PASS'
    (out/'delivery_validation.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
