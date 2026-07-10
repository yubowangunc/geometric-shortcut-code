import numpy as np
from scipy.linalg import expm
from itertools import permutations
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams
rcParams.update({"font.size":9,"font.family":"serif","mathtext.fontset":"cm","axes.linewidth":0.8})

E=np.array([0.80762979,3.53779869,2.71924585,3.39694529,2.57774508,1.62616959])
Z=np.exp(-E).sum(); pi=np.exp(-E)/Z; sp=np.sqrt(pi)
edges=[(0,1),(1,2),(1,3),(3,4),(2,5),(0,4),(3,5),(4,5)]
gbar=np.array([np.exp(-(E[i]+E[j])/2)/Z for i,j in edges])
def vedge(i,j):
    v=np.zeros(6); v[i]=1/sp[i]; v[j]=-1/sp[j]; return v
V=[vedge(i,j) for i,j in edges]; Le=[gbar[e]*np.outer(V[e],V[e]) for e in range(8)]
def L(y): return sum(y[e]*Le[e] for e in range(8))
def q0(p): return (p-pi)/sp
def chi2(stages,q):
    for dur,y in stages: q=expm(-L(np.array(y))*dur)@q
    return q@q

O=1.0
acc=[(0.29100355,[O,O,.05,O,.05,O,.05,.05]),(0.76062900,[O,O,O,O,.05,O,.05,.05]),
     (0.53517797,[O,O,O,O,O,O,.05,.05]),(0.28885264,[O,.05,O,O,O,O,O,.05]),(0.32433684,[O]*8)]
p_acc=np.array([0.07590709,0.00068632,0.17922383,0.60420533,0.03168683,0.10829059]); qa=q0(p_acc)
h=0.30
dly=[(0.30159244,[h,O,O,h,h,O,O,h]),(0.77239761,[h,O,h,h,h,O,O,h]),(2.92600995,[h]*8)]
p_dec=np.array([0.49225675,0.00361645,0.10038694,0.00938681,0.20316338,0.19118968]); qd=q0(p_dec)

# all permutations
Pa=np.array(sorted(chi2([acc[k] for k in p],qa) for p in permutations(range(5))))
Pd=np.array(sorted(chi2([dly[k] for k in p],qd) for p in permutations(range(3))))
fa=chi2(acc,qa); ra=chi2(acc[::-1],qa); fd=chi2(dly,qd); rd=chi2(dly[::-1],qd)

# references: greedy, optimized static, time-averaged static
T1=2.2; T2=4.0
acc_open=chi2([(T1,[O]*8)],qa)
ya_st=[1,1,1,1,0.592802407,1,0.05,0.05]; acc_stat=chi2([(T1,ya_st)],qa)
ybar_a=sum(d*np.array(y) for d,y in acc)/T1; acc_tavg=chi2([(T1,list(ybar_a))],qa)
dly_high=chi2([(T2,[h]*8)],qd)
yd_st=[0.3,1,0.3,0.3,0.3,1,1,0.3]; dly_stat=chi2([(T2,yd_st)],qd)
ybar_d=sum(d*np.array(y) for d,y in dly)/T2; dly_tavg=chi2([(T2,list(ybar_d))],qd)
print("acc: open=%.4e stat=%.4e tavg=%.4e fwd=%.4e rev=%.4e"%(acc_open,acc_stat,acc_tavg,fa,ra))
print("dly: high=%.4e stat=%.4e tavg=%.4e fwd=%.4e rev=%.4e"%(dly_high,dly_stat,dly_tavg,fd,rd))

fig,(ax1,ax2)=plt.subplots(1,2,figsize=(7.0,2.9))
# ---- acceleration ----
xa=np.arange(1,121)
ax1.scatter(xa,Pa,s=10,color="0.6",zorder=2,label="all 120 orderings")
ax1.scatter([1],[fa],s=46,color="#c0392b",zorder=5,edgecolor="k",lw=0.5,label="forward (manuscript)")
ax1.scatter([120],[ra],s=46,color="#2c3e50",marker="s",zorder=5,edgecolor="k",lw=0.5,label="full reverse")
for val,c,ls,lab in [(acc_open,"#7f8c8d","--","all-open (steepest)"),(acc_stat,"#2980b9",":","optimized static"),(acc_tavg,"#27ae60","-.","time-averaged static")]:
    ax1.axhline(val,color=c,ls=ls,lw=1.1,zorder=1,label=lab)
ax1.set_yscale("log"); ax1.set_xlabel("ordering rank (sorted)"); ax1.set_ylabel(r"$\chi^2(T)$")
ax1.set_title("(a) Acceleration: $572\\times$ from ordering alone",fontsize=9)
ax1.annotate("",xy=(60,ra),xytext=(60,fa),arrowprops=dict(arrowstyle="<->",color="k",lw=0.9))
ax1.text(64,np.sqrt(fa*ra),r"$572\times$",fontsize=8,va="center")
ax1.legend(fontsize=6.0,loc="lower right",framealpha=0.9)
# ---- delay ----
xd=np.arange(1,7)
ax2.scatter(xd,Pd,s=22,color="0.6",zorder=2,label="all 6 orderings")
ax2.scatter([6],[fd],s=46,color="#c0392b",zorder=5,edgecolor="k",lw=0.5,label="forward (manuscript)")
ax2.scatter([1],[rd],s=46,color="#2c3e50",marker="s",zorder=5,edgecolor="k",lw=0.5,label="full reverse")
for val,c,ls,lab in [(dly_high,"#7f8c8d","--","all-high (steepest)"),(dly_stat,"#2980b9",":","optimized static"),(dly_tavg,"#27ae60","-.","time-averaged static")]:
    ax2.axhline(val,color=c,ls=ls,lw=1.1,zorder=1,label=lab)
ax2.set_yscale("log"); ax2.set_xlabel("ordering rank (sorted)"); ax2.set_ylabel(r"$\chi^2(T)$")
ax2.set_title("(b) Delay: $3569\\times$ from ordering alone",fontsize=9)
ax2.annotate("",xy=(3.5,fd),xytext=(3.5,rd),arrowprops=dict(arrowstyle="<->",color="k",lw=0.9))
ax2.text(3.65,np.sqrt(fd*rd),r"$3569\times$",fontsize=8,va="center")
ax2.legend(fontsize=6.0,loc="lower right",framealpha=0.9)
plt.tight_layout()
plt.savefig("/tmp/flrev/Festina_Lente_PRL_Source/figures/fig_ordering.pdf",bbox_inches="tight")
plt.savefig("/tmp/flrev/Festina_Lente_PRL_Source/figures/fig_ordering.png",dpi=200,bbox_inches="tight")
print("figure saved")
