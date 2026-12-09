"""Independent numerical and delivery checks for the Nicolas figure package.

These tolerances verify calculations, provenance and the explicitly stated mean
comparison. They do not turn a signed NN estimate into a probability density or
impose an unrequested NN shape-accuracy threshold.
"""
import argparse
import ast
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
from pypdf import PdfReader
from scipy.stats import kstest, norm

from render_figures import main as render, STEMS

TRAP=getattr(np,'trapezoid',None) or np.trapz


def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(data,source_root):
    data,root=Path(data),Path(source_root)
    checks=[]
    def check(name,condition,value,reference,tolerance):
        checks.append(dict(name=name,verdict='PASS' if bool(condition) else 'FAIL',
                           value=value,reference=reference,tolerance=tolerance))
    arrays=[]
    for stem in STEMS:
        with np.load(data/(stem+'.npz'),allow_pickle=False) as a:arrays.append({k:a[k] for k in a.files})
    prov=json.loads((data/'provenance.json').read_text())
    records=json.loads((root/'sources/manifest.json').read_text())
    local=[r for r in records if not Path(r['path']).is_absolute()]
    bad=[r['path'] for r in local if digest(root/r['path'])!=r['sha256']]
    check('frozen_source_integrity',not bad,bad,f'all {len(local)} local source hashes unchanged','exact SHA-256')
    training_calls=[]
    for name in ['frozen_models.py','prepare_data.py','render_figures.py','verify_package.py']:
        tree=ast.parse((root/name).read_text())
        for node in ast.walk(tree):
            if isinstance(node,ast.Call) and isinstance(node.func,ast.Attribute) and node.func.attr in ('fit','train_on_batch','train_step','compile'):
                training_calls.append(f'{name}:{node.lineno}')
    check('no_training_calls',not training_calls,training_calls,'no training API called','exact')

    # Independently fit the quadratic through each uneven-strike quote triple.
    a=arrays[0];ind=[]
    for i in range(1,len(a['quote_K'])-1):
        x=a['quote_K'][i-1:i+2]-a['quote_K'][i]
        coeff=np.linalg.solve(np.column_stack([x*x,x,np.ones(3)]),a['quote_C'][i-1:i+2])
        ind.append(2*coeff[0]*np.exp(float(a['r'])*float(a['T'])))
    err=float(np.max(np.abs(np.array(ind)-a['fd'])))
    check('raw_nonuniform_FD',err<1e-12,err,'three-point quadratic second derivative',1e-12)
    check('negative_FD_retained',int((a['fd']<0).sum())==15,int((a['fd']<0).sum()),15,'exact')
    x=np.array([0.,1.,3.,7.,12.]);y=x*x+3*x+7
    from prepare_data import raw_fd
    pe=float(np.max(np.abs(raw_fd(x,y)-2)))
    check('uneven_grid_polynomial_control',pe<1e-12,pe,0,1e-12)
    wrong=np.diff(y,2)/np.diff(x)[:-1]**2
    check('uneven_grid_negative_control',not np.allclose(wrong,2),wrong.tolist(),'uniform-spacing formula must fail','not equal to 2')

    a=arrays[1];T=float(a['T']);sigma=float(a['sigma']);r=float(a['r']);S0=float(a['S0']);F=S0*np.exp(r*T)
    w=sigma*np.sqrt(T)
    cdf=lambda x:norm.cdf((np.log(np.maximum(x,np.finfo(float).tiny)/F)+w*w/2)/w)
    mass=TRAP(a['analytical'],a['K']);nnmass=TRAP(a['nn'],a['K']);nnmean=TRAP(a['K']*a['nn'],a['K'])
    check('GBM_analytic_mass',abs(mass-1)<1e-6,float(mass),1,1e-6)
    check('GBM_analytic_infinite_integral',abs(prov['figures']['02']['analytic_infinite_mass']-1)<1e-9,
          prov['figures']['02']['analytic_infinite_mass'],1,1e-9)
    check('GBM_NN_signed_mass_compatibility',abs(nnmass-mass)<1e-4,float(nnmass),float(mass),1e-4)
    check('GBM_NN_signed_mean_compatibility',abs(nnmean/F-1)<1e-4,float(nnmean),float(F),'relative 1e-4')
    samples=a['terminal'];se=samples.std(ddof=1)/np.sqrt(len(samples));z=abs(samples.mean()-F)/se
    check('GBM_MC_mean',z<5,float(z),0,'5 standard errors; 200000 paths, seed 20261102')
    D=float(kstest(samples,cdf).statistic);bound=float(np.sqrt(np.log(2/1e-6)/(2*len(samples))))
    check('GBM_MC_distribution',D<bound,D,'GBM CDF',bound)
    shifted=float(kstest(samples*1.2,cdf).statistic)
    check('GBM_distribution_negative_control',shifted>bound,shifted,'20% level shift must fail same bound',bound)
    check('GBM_histogram_mass',abs(np.sum(a['hist']*np.diff(a['hist_edges']))-1)<1e-12,
          float(np.sum(a['hist']*np.diff(a['hist_edges']))),1,1e-12)
    check('GBM_paths_and_steps',len(samples)==200000 and int(a['steps'])==500,
          [len(samples),int(a['steps'])],[200000,500],'exact')

    a=arrays[2];jac=float(np.max(abs(a['market']-float(a['F'])*a['raw_density'])))
    inv=float(abs(TRAP(a['market'],a['m'])-TRAP(a['raw_density'],a['K'])))
    check('forward_coordinate_Jacobian',jac<1e-12 and inv<1e-12,[jac,inv],[0,0],1e-12)
    missing=TRAP(a['raw_density'],a['m'])
    check('missing_Jacobian_negative_control',abs(missing-TRAP(a['raw_density'],a['K']))>.9,float(missing),'omitted Jacobian must lose mass','difference > 0.9')

    a=arrays[4];z=a['realised_z'];g=a['option_implied'];x=a['z']
    check('Nicolas_exact_window',len(z)==316 and str(a['realised_dates'][0])=='2001-08-07' and str(a['realised_dates'][-1])=='2002-11-01',
          [len(z),str(a['realised_dates'][0]),str(a['realised_dates'][-1])],
          [316,'2001-08-07','2002-11-01'],'exact')
    stdchecks=[float(z.mean()),float(z.std(ddof=1)-1),float(TRAP(g,x)-1),
               float(TRAP(x*g,x)),float(TRAP(x*x*g,x)-1)]
    check('separate_standardization',max(abs(v) for v in stdchecks)<1e-10,stdchecks,[0]*5,1e-10)
    check('realised_histogram_complete',abs(np.sum(a['hist']*np.diff(a['hist_edges']))-1)<1e-12,
          float(np.sum(a['hist']*np.diff(a['hist_edges']))),1,1e-12)

    with (data/'06_mean_identity_check.csv').open(newline='') as f:rows=[{k:float(v) for k,v in row.items()} for row in csv.DictReader(f)]
    check('all_maturities',np.array_equal([r['maturity'] for r in rows],[.123,.2,.373,.603,.871]),
          [r['maturity'] for r in rows],[.123,.2,.373,.603,.871],'exact')
    with np.load(data/'06_mean_identity_arrays.npz') as a:
        errors=[]
        for i,row in enumerate(rows):
            errors.extend([abs(TRAP(a['density'][i],a['K'])-row['retained_mass']),
                           abs(TRAP(a['K']*a['density'][i],a['K'])-row['density_mean']),
                           abs(a['simulated_means_by_run'][i].mean()-row['simulated_mean'])])
    check('mean_table_recomputed',max(errors)<1e-9,float(max(errors)),0,1e-9)
    errors=[abs(row['integration_error_rel']) for row in rows]
    check('finite_support_integration_by_parts',max(errors)<1e-6,max(errors),0,'relative 1e-6')
    check('mean_identity_compatibility',max(abs(r[k]) for r in rows for k in ['density_vs_forward_rel','boundary_vs_forward_rel','simulated_vs_forward_rel'])<1e-4,
          max(abs(r[k]) for r in rows for k in ['density_vs_forward_rel','boundary_vs_forward_rel','simulated_vs_forward_rel']),0,'relative 1e-4')

    structure=json.loads((data/'figure_structure.json').read_text())
    check('simple_one_panel_figures',all(s['panels']==1 and len(s['legend'])<=3 and s['plot_objects']<=3 and s['explanatory_texts']==0 for s in structure),
          [[s['panels'],len(s['legend']),s['plot_objects'],s['explanatory_texts']] for s in structure],
          'one panel, <=3 legend entries/objects, no paragraphs','exact')
    check('explicit_standardization_axis',structure[4]['xlabel'].replace('\n',' ')=="Distance from each distribution's own average (standard deviations)",
          structure[4]['xlabel'],'plain English label','exact')
    check('PDF_pages',len(PdfReader(data/'Nicolas_forward_density_figures.pdf').pages)==5,
          len(PdfReader(data/'Nicolas_forward_density_figures.pdf').pages),5,'exact')
    check('ten_individual_exports',all((data/(s+e)).is_file() and (data/(s+e)).stat().st_size>0 for s in STEMS for e in ['.pdf','.png']),
          10,10,'nonempty files')
    # Byte-level reproduction from the saved arrays, without TensorFlow.
    with tempfile.TemporaryDirectory() as tmp:
        render(data,tmp)
        files=[s+e for s in STEMS for e in ['.pdf','.png']]+['Nicolas_forward_density_figures.pdf','figure_structure.json']
        mismatches=[n for n in files if digest(data/n)!=digest(Path(tmp)/n)]
    check('deterministic_render',not mismatches,mismatches,'byte-identical 12 outputs','SHA-256 exact')
    signed_neg=prov['figures']['02']['nn']['negative_mass']
    report=dict(verdict='PASS' if all(c['verdict']=='PASS' for c in checks) else 'FAIL',
        checks=checks,scientific_claims={
            'mean_boundary_identity':'PASS',
            'unqualified_GBM_probability_density_recovery':'FAIL' if signed_neg>0 else 'PASS',
            'risk_neutral_equals_real_world_forecast':'not claimed'},
        limitations=['GBM NN is signed: negative mass '+str(signed_neg)+'. Do not claim global recovery.',
                     'DAX NN also has negative extrapolated density; signed moments are not proof of nonnegativity.',
                     'No numeric NN shape-accuracy threshold was supplied in the handoff; shape discrepancies are reported, not assigned an invented accuracy PASS.',
                     'Realised occupation and risk-neutral terminal laws describe different measures and time horizons.'])
    (data/'verification_results.json').write_text(json.dumps(report,indent=2)+'\n')
    for c in checks:print(c['verdict'],c['name'],c['value'])
    print('Verification:',report['verdict'],'; full GBM probability-density claim:',report['scientific_claims']['unqualified_GBM_probability_density_recovery'])
    return 0 if report['verdict']=='PASS' else 1


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--data',default='output')
    p.add_argument('--source-root',default=str(Path(__file__).resolve().parent));a=p.parse_args()
    raise SystemExit(main(a.data,a.source_root))
