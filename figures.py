import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import ScalarFormatter
mpl.rcParams.update({'pdf.fonttype':42,'font.size':9,'axes.spines.top':False,'axes.spines.right':False,'axes.titlelocation':'left','axes.titlesize':10,'axes.titleweight':'bold','axes.edgecolor':'#768a97','axes.labelcolor':'#23364A','axes.titlecolor':'#142c43','xtick.color':'#354458','ytick.color':'#354458','legend.frameon':False,'legend.fontsize':8,'lines.linewidth':1.6,'lines.markersize':4})
c=dict(F='#AE4429',E='#195f9c',C='#07937d',B='#7749a3',D='#D88604',T='#3e8aba',H='#b04580',J='#598455')
def save(name):
    plt.savefig('paper/'+name+'.pdf',bbox_inches='tight',pad_inches=.035);plt.close()
def grid(a):
    a.set_axisbelow(True);a.grid(axis='y',color='#e1e6eb',linewidth=.7)
def ticks(a,x):
    a.set_xticks(x,list(map(str,x)))
    a.minorticks_off()
def read(x):return pd.read_csv('results/'+x+'.csv')
z=read('zero')
fig,ax=plt.subplots(1,3,figsize=(7.05,2.26),layout='constrained')
for (l,d),k,m in zip(z.groupby('L'),'FEB','os^'):
    d=d.sort_values('U')
    for a,col in zip(ax,['trace','cond','rel_spin']):
        a.plot(d.U,d[col],m+'-',label=f'L = {l}',c=c[k],mfc='white' if col=='rel_spin' else c[k])
    K=np.load(f'results/response_L{l}U4.npz')['spin']
    ax[1].axhline(np.linalg.cond(K),ls=':',c=c[k],lw=1)
ax[0].set_yscale('log');ax[2].set_yscale('log')
for a,title in zip(ax,['a   Response trace','b   Condition number','c   Relative matrix error']):
    a.set_xscale('log',base=2);ticks(a,[4,8,16,32,64]);a.set_xlabel('$U/t$');a.set_title(title);grid(a)
ax[0].legend(loc='lower left',borderaxespad=0,handlelength=1.4)
ax[2].plot([16,64],[.15,.15/16],'--',c='#374151',lw=1)
ax[2].text(27,.094,'$U^{-2}$',fontsize=8)
save('response')
d=read('anchor')
fig,ax=plt.subplots(1,3,figsize=(7.1,2.66))
fig.subplots_adjust(left=.08,right=.99,bottom=.29,top=.88,wspace=.34)
for a,col,title in zip(ax,'EFv',['a   Ground energy','b   Density functional','c   Inverse potential']):
    for k,marker in zip('FECBDT','os^DPv'):
        h=d[d.method==k];a.plot(h.m,h[col]*(1 if col=='v' else 1e6),marker=marker,ls='--' if k in 'DT' else '-',c=c[k],label=dict(D='F balanced',T='E balanced').get(k,k),lw=1.35)
    a.set_xscale('log',base=2);a.set_yscale('log');ticks(a,[32,128,512,1024]);a.tick_params(labelsize=8)
    a.set_title(title);grid(a);a.set_xlabel('Training potentials')
    if col=='v':a.set_yticks([.01,.1,1],['.01','.1','1'])
fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=6,handlelength=1.9,columnspacing=1.6)
save('anchor')
d=read('grid').query('W==testW and m==512').pivot(index=['L','U','W'],columns='method',values='E')
fig,ax=plt.subplots(1,3,figsize=(6.93,3.35),layout='constrained')
for i,(a,x,title) in enumerate(zip(ax,[d.E/d.F,d.C/d.E,d['T']/d.D],['a   E / F','b   C / E','c   Balanced E / F'])):
    im=a.imshow(np.log2(x.values.reshape(9,3)),cmap='RdBu_r',norm=TwoSlopeNorm(vmin=-1,vcenter=0,vmax=1),aspect=.34)
    a.set_xticks([0,1,2],[1,2,3]);a.set_xlabel('$W/t$');a.set_yticks(range(9),[f'{l}, {u:2d}' for l in [6,8,10] for u in [4,8,12]]);a.set_ylabel('$(L, U/t)$' if i==0 else '')
    a.set_title(title)
    for j in range(9):
        for h in range(3):
            num=x.values.reshape(9,3)[j,h]
            a.text(h,j,f'{num:.2f}',ha='center',va='center',fontsize=8,color='white' if abs(np.log2(num))>.58 else '#112238')
    for v in (2.5,5.5):a.axhline(v,c='white',lw=2)
bar=fig.colorbar(im,ax=ax,location='bottom',aspect=45,shrink=.66,pad=.045)
bar.set_ticks([-1,-.5,0,.5,1],labels=['0.50','0.71','1','1.41','2.00'])
save('ratios')
d=read('local_summary')
fig,ax=plt.subplots(1,2,figsize=(6.95,2.5),layout='constrained')
z=pd.read_csv('results/local.csv.gz').query("L==10 and U==12 and W==2 and method=='C' and ok")
a=ax[0]
for field,color,name in [('qiso','#d78452','Isotropic'),('q',c['E'],'Local tensor')]:
    a.scatter(z.gap,z[field],s=6,c=color,label=name,alpha=.68,lw=0)
a.plot([1e-9,1e-3],[1e-9,1e-3],'--',color='black',lw=.8)
a.set(xscale='log',yscale='log',xlim=(1e-9,1e-3),ylim=(1e-9,1e-3),xlabel='Measured gain / $t$',ylabel='Predicted gain / $t$')
a.set_title('a   Concave network at the anchor');a.legend(loc='upper left',handletextpad=.2)
a=ax[1]
for i,(key,name,color) in enumerate(zip(['errqiso','errq0','errq'],['Isotropic','Zero field','Local tensor'],['#d78452','#799c90',c['E']])):
    vals=d.groupby('method')[key].median().loc[list('FECB')]
    a.bar(np.arange(4)+.23*(i-1),vals,.22,label=name,color=color)
a.set_xticks(range(4),list('FECB'));a.set_ylabel('Absolute log$_2$ error');a.set_ylim(0,1.32);a.legend(ncol=3,fontsize=7,columnspacing=.85,handlelength=1.2);grid(a)
a.set_title('b   Median across 27 cells')
save('gain')
