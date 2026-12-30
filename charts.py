import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt,seaborn as sns,numpy as np,pandas as pd,re
from pathlib import Path
import json
Path('plots').mkdir(exist_ok=True)
from sklearn.model_selection import train_test_split
T = {int(k): v for k, v in json.loads(Path('figure_data.json').read_text(encoding='utf-8')).items()}
B='#205887';G='#00786E';R='#C8552D';K='#131C36'
sns.set_theme(style='white',font='Liberation Serif',rc={'svg.fonttype':'none','text.color':'black','axes.labelcolor':'black','xtick.color':'black','ytick.color':'black','font.size':12,'xtick.labelsize':11,'ytick.labelsize':11,'axes.labelsize':12,'axes.titlesize':13,'legend.fontsize':11,'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.7})
def new(h=3,n=1):
 global f,a
 f,a=plt.subplots(1,n,figsize=(7.35,h),layout='constrained')
 for ax in f.axes:ax.set_axisbelow(True);ax.grid(axis='y',color='#dce1e6',lw=.6)
def save(n):
 f.savefig('plots/'+n+'.png',dpi=260);f.savefig('plots/'+n+'.svg')
 file='plots/'+n+'.svg'
 s=open(file, encoding='utf-8').read().replace('Liberation Serif','Times New Roman')
 open(file,'w', encoding='utf-8').write(s)
 plt.close(f)
def bar(ax,x,y,col):
 q=ax.bar(x,y,color=col,width=.63);ax.bar_label(q,padding=3,fontsize=11);ax.set_ylim(0,max(y)*1.21)
def key(ax):ax.legend(frameon=False,loc='best')
new(2.5)
for i,(m,x) in enumerate([('Random forest',29),('Logistic regression',54)]):
 a.barh(1-i,86,color=G,height=.5);a.barh(1-i,x,left=86,color='#F6AE70',height=.5)
 a.text(43,1-i,'86 detected',ha='center',va='center',color='white',weight='bold')
 a.text(86+x/2,1-i,str(x),ha='center',va='center')
 a.text(88+x,1-i,str(86+x)+' alerts',va='center')
a.set_yticks([1,0],['Random forest','Logistic regression']);a.set_xlim(0,166);a.grid(False);a.set_xticks([]);sns.despine(left=True,bottom=True)
a.set_title('Fraud detections and false alarms on the same 56,962 payments',loc='left',pad=10)
save('cover')
df=pd.read_csv('creditcard.csv',usecols=['Amount','Class','Time']);tr,_=train_test_split(df,train_size=.8,stratify=df.Class,random_state=42)
new(3)
for i,ax in enumerate([a]):
 for j,c in enumerate([B,R]):
  z=tr[tr.Class==j].Amount.sort_values().to_numpy()
  a.plot(z,np.arange(1,len(z)+1)*100/len(z),color=c,label=['Legitimate','Fraud'][j],lw=2)
a.set(xscale='log',xlim=(.1,30000),xlabel='Payment amount in euros on a logarithmic scale',ylabel='Cumulative share (%)',ylim=(0,102))
a.axvline(10,ls=':',color=K);a.text(11,7,'€10');key(a);save('amount')
new(3.25)
bands=pd.cut(tr.Amount,[-np.inf,1,10,50,100,500,np.inf],labels=['Up to 1','1 to 10','10 to 50','50 to 100','100 to 500','Over 500'])
block=(tr.Time//21600).astype(int)*6
r=100*pd.crosstab(bands,block,values=tr.Class,aggfunc='mean')
sns.heatmap(r,annot=True,fmt='.2f',cmap=sns.light_palette('#5AB2AE',as_cmap=True),cbar=False,linewidths=1,annot_kws={'color':'black','size':11},ax=a)
a.set(xlabel='Start of six-hour interval in elapsed hours',ylabel='Amount (€)');a.tick_params(axis='y',rotation=0);save('heat')
new(3.6,2)
for ax,k,s,c in zip(a,[1,2],['ANOVA F statistic','Forest importance'],[B,G]):
 x=sorted(T[9],key=lambda v:float(v[k].replace(',','')),reverse=True)[:8];v=[float(i[k].replace(',','')) for i in x]
 b=ax.barh([i[0] for i in x],v,color=c,height=.61);ax.bar_label(b,fmt='%.0f' if k==1 else '%.3f',padding=3,fontsize=10);ax.invert_yaxis();ax.set_xlim(0,max(v)*1.31);ax.set_title(s);ax.grid(False);ax.set_xticks([])
sns.despine(bottom=True);save('rank')
new(2.95,2)
for ax,k,s,c in zip(a,[2,3],['False alarms','Missed frauds'],[B,R]):
 z=ax.barh([3,2,1,0],[int(row[k]) for row in T[13]],color=c,height=.55);ax.set_yticks([3,2,1,0],[r[0] for r in T[13]] if k==2 else []);ax.bar_label(z,padding=4);ax.set_xlim(0,[68,34][k-2]);ax.set_xticks([]);ax.grid(False);ax.set_title(s)
sns.despine(bottom=True);save('sample')
new(2.9,2)
for ax,k,lab in zip(a,[1,2],['Forest importance','Logistic regression coefficient']):
 v=[float(z[k].replace('−','-')) for z in T[16]]
 b=ax.barh(['V10','V14','V12','V4'],v,color=[G if i>0 else R for i in v],height=.54);ax.invert_yaxis();ax.axvline(0,c=K,lw=.7);ax.set_title(lab);ax.grid(False);ax.bar_label(b,fmt='%.3f',padding=3,fontsize=10);ax.set_xlim(*[(0,.28),(-1.3,1.65)][k-1]);ax.set_xticks([])
sns.despine(bottom=True,left=True);save('coeff')
new(2.9)
v=np.array([[float(x[i]) for i in [2,3,4,5,6]] for x in T[18]])
sns.heatmap(v,annot=True,fmt='.4f',cmap=sns.light_palette('#6CA6D0',as_cmap=True),cbar=False,linewidths=1.5,xticklabels=['Precision','Recall','F1','ROC AUC','AP'],yticklabels=[r[0] for r in T[18]],annot_kws={'color':'black','size':11},ax=a);a.tick_params(axis='y',rotation=0);a.xaxis.tick_top();save('model')
new(2.9)
x=np.array([float(z[4]) for z in T[18]])
a.errorbar(x,np.arange(5),xerr=[x-[.7521,.6912,.6667,.6588,.1290],[.8585,.8054,.7788,.7725,.1527]-x],fmt='o',capsize=5,c=G,lw=2)
a.set_yticks(range(5),[r[0] for r in T[18]]);a.invert_yaxis();a.set_xlim(0,1);a.set_xlabel('F1 score with 95% bootstrap interval');save('ci')
new(3.2)
for k,c,m,lab in [(5,B,'o','Precision'),(6,R,'s','Recall'),(7,G,'D','F1')]:
 a.plot([r[0] for r in T[22]],[float(r[k]) for r in T[22]],marker=m,lw=2,color=c,label=lab)
a.set_ylim(.68,.91);a.set_ylabel('Score');a.margins(x=.09);a.legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,1.2),frameon=False);save('split')
new(3)
x=np.arange(4);y=np.array([float(r[2][:-1]) for r in T[30]]);z=np.array([float(r[5][:-1]) for r in T[30]])
for j,(v,c,s) in enumerate([(y,B,'Cases detected'),(z,G,'Value detected')]):
 bars=a.bar(x-.18+.36*j,v,.34,color=c,label=s);a.bar_label(bars,fmt='%.1f',padding=2,fontsize=10)
a.set_xticks(x,['Up to €10','Over €10 to €500','Above €500','All payments']);a.set_ylim(0,113);a.set_ylabel('Share detected (%)');a.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,1.24),frameon=False);save('value')
new(2.85)
for j,(col,c,lab) in enumerate([(2,G,'Detected frauds'),(3,R,'False alarms')]):
 a.plot([x[0] for x in T[28]],[float(x[col]) for x in T[28]],color=c,lw=2,marker=['o','s'][j],label=lab)
a.set_ylabel('Expected alerts');a.set_xlabel('Fraud prevalence scenario');key(a);save('base')
new(2.9)
for j,(k,c,l) in enumerate([(2,G,'Additional frauds'),(3,'#F3AF6B','Additional false alarms')]):
 h=a.barh(range(4),[int(r[k]) for r in T[29]],left=0 if j==0 else [int(r[2]) for r in T[29]],color=c,label=l,height=.55)
a.set_yticks(range(4),[r[0] for r in T[29]]);a.invert_yaxis();a.set_xlim(0,118)
for i,r in enumerate(T[29]):a.text(int(r[1])+2,i,r[2]+' of '+r[1]+' fraud',va='center',fontsize=11)
a.grid(False);a.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,1.22),frameon=False);a.set_xlabel('Additional reviews as the cutoff falls');save('extra')
new(2.7,2)
for ax,y,lab,c in zip(a,[[141464,134818,127709,122270],[.079747,.079917,.134896,.086831]],['Inertia','Silhouette score'],[B,G]):
 ax.plot([2,3,4,5],y,marker='o',lw=2,c=c);ax.set_xticks([2,3,4,5]);ax.set_title(lab);ax.set_xlabel('Number of clusters')
save('cluster')
