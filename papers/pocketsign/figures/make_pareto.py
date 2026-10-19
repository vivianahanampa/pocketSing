"""Pareto preview: server-CPU latency vs top-1, all corpora, paper figure style. Output figures/preview/pareto.png"""
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, os
os.chdir(os.path.dirname(os.path.abspath(__file__)))
BLUE, ORANGE, INK, INK2, MUTED, AXIS, SURFACE, GREY = "#2a78d6", "#eb6834", "#1f1f1f", "#444444", "#8a8a8a", "#bfbfbf", "#ffffff", "#9a9a9a"
plt.rcParams.update({"font.family":"Nimbus Sans","font.size":7.5,"axes.edgecolor":AXIS,"axes.labelcolor":INK2,"xtick.color":INK2,"ytick.color":INK2})
LAT={"PocketSign":3.60,"Uni-Sign":200.69,"GCN-BERT":9.27,"SiLT":5.09,"SPOTER":13.00}   # server CPU ms, Figure 4 data
D=[("LSA64\nArgentinian, 64 signs, 320 test clips", 99.69,(98.12,99.69),(6,0,"center"), 97.50,(96.56,98.12),(96.56,-4,"top"), {"GCN-BERT":(98.44,4,3,"left"),"SPOTER":(97.81,4,-4,"left")}),
   ("PUCP-DGI305, 30 signs\nPeruvian, 107 test clips", 72.90,(70.09,77.57),(6,-7,"top"), 74.77,(66.36,83.18),(83.18,4,"bottom"), {"SPOTER":(60.75,4,0,"left"),"SiLT":(41.12,-3,-7,"right"),"GCN-BERT":(39.25,4,-6,"left")}),
   ("PUCP-DGI305, 38 signs\nPeruvian, 140 test clips", 57.14,None,(6,0,"center"), 62.86,(65.00,70.00),(70.0,4,"bottom"), {}),
   ("Iconic105\nPeruvian, 105 signs, 734 test clips, unseen signers", 96.59,None,(6,0,"center"), None,None,None, {"GCN-BERT":(92.78,4,0,"left"),"SiLT":(91.01,-4,0,"right"),"SPOTER":(90.33,4,-5,"left")})]
fig,axes=plt.subplots(1,4,figsize=(6.9,2.4))
for ax,(title,pk,pr,pl,un,ur,ul,base) in zip(axes,D):
    ax.set_xscale("log"); ax.set_xlim(2.0,520); ax.set_xticks([3,10,30,100,300]); ax.set_xticklabels(["3","10","30","100","300"]); ax.minorticks_off()
    for n,(v,dx,dy,ha) in base.items():
        ax.scatter(LAT[n],v,marker="s",s=20,facecolor=GREY,edgecolor=SURFACE,linewidth=0.6,zorder=3); ax.annotate(n,(LAT[n],v),xytext=(dx,dy),textcoords="offset points",fontsize=5.8,color=INK2,ha=ha,va="center")
    vals=[pk]+[b[0] for b in base.values()]+list(pr or [])
    if un is not None:
        vals+=[un]+list(ur or [])
        if ur: ax.plot([LAT["Uni-Sign"]]*2,ur,color=ORANGE,lw=1.8,solid_capstyle="round",alpha=0.5,zorder=2)
        ax.scatter(LAT["Uni-Sign"],un,marker="^",s=36,facecolor=ORANGE,edgecolor=SURFACE,linewidth=0.6,zorder=4)
        ax.annotate(f"Uni-Sign {un:.2f}",(LAT["Uni-Sign"],ul[0]),xytext=(0,ul[1]),textcoords="offset points",fontsize=6,color=INK2,ha="center",va=ul[2])
    else:
        ax.text(LAT["Uni-Sign"],92.0,"Uni-Sign\nnot run on\nthis split",ha="center",va="center",fontsize=5.6,color=MUTED)
    if pr: ax.plot([LAT["PocketSign"]]*2,pr,color=BLUE,lw=1.8,solid_capstyle="round",alpha=0.5,zorder=2)
    ax.scatter(LAT["PocketSign"],pk,marker="o",s=36,facecolor=BLUE,edgecolor=SURFACE,linewidth=0.6,zorder=5)
    ax.annotate(f"PocketSign {pk:.2f}",(LAT["PocketSign"],pk),xytext=pl[:2],textcoords="offset points",fontsize=6,color=INK,fontweight="bold",ha="left",va=pl[2])
    lo,hi=min(vals),max(vals); pad=(hi-lo)*0.22+1.0; ax.set_ylim(lo-pad*1.3,min(101,hi+pad*1.6))
    ax.set_title(title,loc="left",fontsize=6.2,color=INK,fontweight="bold",linespacing=1.1); ax.grid(axis="y",color="#e9e9e9",lw=0.5)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False); ax.tick_params(labelsize=6.5)
axes[0].set_ylabel("Top-1 (%)"); fig.supxlabel("Per-sign inference time on a server CPU (ms, log scale)",fontsize=7,color=INK2,y=0.01)
H=[plt.Line2D([],[],marker="o",color="none",markerfacecolor=BLUE,markeredgecolor=SURFACE,markersize=6),plt.Line2D([],[],color=BLUE,lw=1.8,alpha=0.5),
   plt.Line2D([],[],marker="^",color="none",markerfacecolor=ORANGE,markeredgecolor=SURFACE,markersize=6),plt.Line2D([],[],color=ORANGE,lw=1.8,alpha=0.5),
   plt.Line2D([],[],marker="s",color="none",markerfacecolor=GREY,markeredgecolor=SURFACE,markersize=5)]
fig.legend(H,["PocketSign, 0.61M (min-val-loss checkpoint)","PocketSign, range over seeds","Uni-Sign, 587M, pretrained (same rule)","Uni-Sign, range over checkpoint rules","pretraining-free baselines, retrained here"],loc="upper center",ncol=3,frameon=False,bbox_to_anchor=(0.5,1.10),handlelength=1.2,columnspacing=1.2,fontsize=6.2)
fig.tight_layout(rect=(0,0.03,1,0.90),w_pad=1.2); os.makedirs("preview",exist_ok=True); fig.savefig("preview/pareto.png",dpi=360,bbox_inches="tight"); print("ok")
