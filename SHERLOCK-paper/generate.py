import zipfile,json,sys,random,csv,re
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import binomtest
from matplotlib.patches import FancyBboxPatch
out=Path(__file__).parent; z=zipfile.ZipFile(sys.argv[1]); figdir=out/'figures'; figdir.mkdir(exist_ok=True)
def read(n): return [json.loads(x) for x in z.read(n+'.jsonl').splitlines()]
n=read('final-neural'); ids=[r['source_index'] for r in n]; assert len(set(ids))==len(ids)==2700
D={}; D['ByT5']={r['source_index']:r['raw_metrics'] for r in n}; D['Statistical']={r['source_index']:r['statistical_metrics'] for r in n}
for name,file in [('Linguistic','v5'),('Optimization','v6'),('SHERLOCK','alphabet'),('Frequency','frequency'),('Hill climbing','hill'),('Annealing','annealing')]:
 rows=read('final-'+file); assert len(rows)==2700 and {r['source_index'] for r in rows}==set(ids); D[name]={r['source_index']:(r['metrics'] if 'metrics' in r else r['methods'][file]['metrics']) for r in rows}
plt.rcParams.update({'font.family':'DejaVu Serif','font.size':9,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
def save(name):
 plt.tight_layout();
 for ext in ['png','svg','pdf']: plt.savefig(figdir/(name+'.'+ext),dpi=600,bbox_inches='tight')
 plt.close()
def metrics(rs):
 return [np.mean([r['letter_accuracy'] for r in rs]),1-sum(r['letter_errors'] for r in rs)/sum(r['reference_letters'] for r in rs),np.mean([r['word_accuracy'] for r in rs]),np.mean([r['exact'] for r in rs])]
order=['Frequency','Hill climbing','Annealing','ByT5','Statistical','Linguistic','Optimization','SHERLOCK']; M=np.array([metrics(list(D[k].values())) for k in order]);
with open(out/'overall.csv','w',newline='') as f: w=csv.writer(f);w.writerow(['method','macro_letter','micro_letter','word','exact']);w.writerows(zip(order,*M.T))
plt.figure(figsize=(8,4)); x=np.arange(8)
for j,label in enumerate(['Macro letter','Micro letter','Word','Exact']): plt.bar(x+(j-1.5)*.19,M[:,j]*100,.18,label=label)
plt.xticks(x,order,rotation=25,ha='right');plt.ylabel('Accuracy (%)');plt.legend(ncol=4,fontsize=8);save('04_overall')
bounds=[25,50,100,250,500,1000,2000,5000,10000]; groups=[[r['source_index'] for r in n if lo<r['length']<=hi] for lo,hi in zip([0]+bounds,bounds)]; L={k:np.array([metrics([D[k][i] for i in g]) for g in groups]) for k in order}
with open(out/'by_length.csv','w',newline='') as f: w=csv.writer(f);w.writerow(['method','upper_bound','n','macro_letter','micro_letter','word','exact']);w.writerows([k,b,len(g),*v] for k in order for b,g,v in zip(bounds,groups,L[k]))
for j,name in [(0,'05_letter'),(3,'06_exact')]:
 plt.figure(figsize=(7,4));
 for k in ['SHERLOCK','Annealing','Hill climbing','ByT5','Frequency']: plt.plot(range(9),L[k][:,j]*100,marker='o',label=k)
 plt.xticks(range(9),bounds);plt.xlabel('Ciphertext length upper bound (characters)');plt.ylabel('Accuracy (%)' if j==0 else 'Exact recovery (%)');plt.legend(fontsize=8);save(name)
plt.figure(figsize=(6,3.5));plt.barh(order[3:],M[3:,3]*100);plt.xlabel('Exact recovery (%)');save('07_ablation')
a=read('final-alphabet');plt.figure(figsize=(5,3));plt.bar(['Before','After'],[327/7,527/7]);plt.ylabel('Full key recovery (%)');plt.ylim(0,100);save('09_key_recovery')
plt.figure(figsize=(5,3));plt.bar(['Elimination','Pangram'],[170,63],label='Correct');plt.bar(['Elimination','Pangram'],[0,9],bottom=[170,63],label='Wrong');plt.bar(['Elimination','Pangram'],[0,14],bottom=[170,72],label='Unverifiable');plt.ylabel('Added mappings');plt.legend();save('10_completion')
t=read('training');plt.figure(figsize=(7,3.5));steps=np.array([r['step'] for r in t]);loss=np.array([r['loss'] for r in t]);plt.plot(steps,loss,alpha=.18,label='Logged training loss'); window=250;plt.plot(steps[window-1:],np.convolve(loss,np.ones(window)/window,'valid'),label='250-record moving mean');v=[r for r in t if 'validation_batch_mean_loss' in r];plt.plot([r['step'] for r in v],[r['validation_batch_mean_loss'] for r in v],label='Validation');plt.xlabel('Logged step');plt.ylabel('Loss');plt.legend();save('03_training')
plt.figure(figsize=(6,3.5));plt.bar(range(9),[len(g) for g in groups]);plt.xticks(range(9),bounds);plt.xlabel('Length upper bound');plt.ylabel('Samples');save('02_dataset_distribution')
plt.figure(figsize=(8,2));ax=plt.gca();ax.axis('off');labels=['Ciphertext','ByT5 + LoRA','Hungarian\nmapping','Dictionary\ncompletion','Language\noptimization','Alphabet\ncompletion'];
for i,l in enumerate(labels):
 x=.01+i*.165;ax.add_patch(FancyBboxPatch((x,.35),.145,.3,boxstyle='round,pad=.008',facecolor='#e8edf4',edgecolor='#34495e'));ax.text(x+.0725,.5,l,ha='center',va='center',fontsize=8)
 if i<5: ax.annotate('',xy=(x+.165,.5),xytext=(x+.145,.5),arrowprops={'arrowstyle':'->'})
save('01_architecture')
from collections import Counter
c=Counter(ch for r in n for ch in r['reference'].upper() if 'A'<=ch<='Z');plt.figure(figsize=(7,3));plt.bar(list('ABCDEFGHIJKLMNOPQRSTUVWXYZ'),[100*c[ch]/sum(c.values()) for ch in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ']);plt.ylabel('Reference letter frequency (%)');save('08_letter_frequency')
plt.figure(figsize=(7,3.5));
for k,f in [('Annealing','annealing'),('Hill climbing','hill')]:
 rr={r['source_index']:r['methods'][f]['seconds'] for r in read('final-'+f)};plt.plot(range(9),[np.mean([rr[i] for i in g]) for g in groups],marker='o',label=k)
rr={r['source_index']:r['seconds'] for r in n};plt.plot(range(9),[np.mean([rr[i] for i in g]) for g in groups],marker='o',label='Neural allocated batch time');plt.xticks(range(9),bounds);plt.ylabel('Seconds (different timing definitions)');plt.xlabel('Length upper bound');plt.legend(fontsize=8);save('11_timing')
rng=np.random.default_rng(299); s=np.array([D['SHERLOCK'][i]['exact'] for i in ids],int); report=[]
for k in ['Frequency','Hill climbing','Annealing']:
 b=np.array([D[k][i]['exact'] for i in ids],int); p=int(sum((s==1)&(b==0)));q=int(sum((s==0)&(b==1)));diff=s-b;boot=np.array([rng.choice(diff,len(diff)).mean() for _ in range(10000)]);report.append(dict(baseline=k,sherlock_only=p,baseline_only=q,p_value=binomtest(min(p,q),p+q,.5).pvalue,delta=float(diff.mean()),bootstrap_95=np.quantile(boot,[.025,.975]).tolist()))
(out/'paired_tests.json').write_text(json.dumps(report,indent=2));print(report)
