"""Error analysis (E) and TreeSHAP importance (F) for the report: writes report/figures/analysis_E_*, analysis_F_*.
Run from the repository root: python report/make_analysis_figures.py"""
import json, pickle, warnings, numpy as np, pandas as pd, joblib, matplotlib
warnings.filterwarnings("ignore"); matplotlib.use("Agg"); import matplotlib.pyplot as plt
D="preprocessed_multiyear_outputs/"; cfg=json.load(open(D+"config.json")); F=cfg["features"]; CATS=cfg["cat_features"]
te=pd.read_parquet(D+"features_test.parquet")
def _pred(k, cat):
    m = joblib.load(D + f"model_{k}.joblib"); X = te[F].copy()
    if cat:
        for c in CATS: X[c] = X[c].astype("category")
    return (m.predict(X),)
P = {"lightgbm": _pred("lightgbm", True), "random_forest": _pred("random_forest", False),
     "decision_tree": _pred("decision_tree", False), "pca_lr": _pred("pca_lr", False)}
y=te.target.values
M={"LightGBM":P["lightgbm"][0],"Random Forest":P["random_forest"][0],"Decision Tree":P["decision_tree"][0],"PCA + LR":P["pca_lr"][0],"Usual level x deviation":te.prof_x_anom.values,"Historical average":None}
# historical average baseline: rebuild with evaluation.py
import sys; sys.path.insert(0,D); from evaluation import historical_average_baseline
fc=pd.read_parquet(D+"flow_hourly_clean.parquet"); M["Historical average"]=historical_average_baseline(te,fc)
hr=te.hour.values
period=pd.cut(hr,[-1,5,9,13,18,23],labels=["Night (00-05)","AM peak (06-09)","Midday (10-13)","PM peak (14-18)","Evening (19-23)"])
daytype=np.where(te.is_holiday==1,"Holiday",np.where(te.is_weekend==1,"Weekend","Weekday"))
chg=np.abs(y-te.lag_0.values); change=pd.cut(chg,[-1,np.quantile(chg,.5),np.quantile(chg,.9),np.inf],labels=["Stable (bottom 50%)","Moderate (50-90%)","Sudden (top 10%)"])
rows=[]
for g,lab in [("period",period),("day_type",daytype),("change",change)]:
    lab=pd.Series(lab)
    for b in lab.dropna().unique():
        m=(lab==b).values
        for n,p in M.items(): rows.append(dict(group=g,bucket=str(b),model=n,n=int(m.sum()),MAE=float(np.abs(p[m]-y[m]).mean()),bias=float((p[m]-y[m]).mean())))
E=pd.DataFrame(rows); E.round(2).to_csv("report/figures/analysis_E_error_breakdown.csv",index=False)
for g in ["period","day_type","change"]:
    print(E[E.group==g].pivot(index="bucket",columns="model",values="MAE").round(1).to_string()); print()
print(E[(E.group=="day_type")].pivot(index="bucket",columns="model",values="bias").round(0).to_string())
# sensors
s=pd.DataFrame({"sensor":te.sensor.values,"err":np.abs(M["LightGBM"]-y),"y":y,"Fwy":te.Fwy.values}).groupby(["sensor","Fwy"]).agg(mae=("err","mean"),flow=("y","mean")).reset_index()
s["pct"]=100*s.mae/s.flow; print("corr mae-flow",round(s.mae.corr(s.flow),2)); print(s.sort_values("mae",ascending=False).head(3).round(1).to_string(index=False)); print(s.sort_values("pct",ascending=False).head(3).round(1).to_string(index=False))
# holidays by name: LightGBM vs strongest baseline vs hist
te["date"]=pd.to_datetime(te.target_time).dt.normalize()
hol=te[te.is_holiday==1].date.unique()
print("holiday days",len(hol))
# figure E
fig,axes=plt.subplots(1,3,figsize=(15,4.2))
PL=["LightGBM","Random Forest","Decision Tree","PCA + LR","Usual level x deviation","Historical average"]; col=["#1f4e9a","#2e8b57","#e08a1e","#7d4fb0","#6f6f6f","#aaaaaa"]
for ax,g,order in [(axes[0],"period",["Night (00-05)","AM peak (06-09)","Midday (10-13)","PM peak (14-18)","Evening (19-23)"]),(axes[1],"day_type",["Weekday","Weekend","Holiday"]),(axes[2],"change",["Stable (bottom 50%)","Moderate (50-90%)","Sudden (top 10%)"])]:
    t=E[E.group==g].pivot(index="bucket",columns="model",values="MAE").loc[order,PL]; x=np.arange(len(order)); w=0.13
    for i,(n,c) in enumerate(zip(PL,col)): ax.bar(x+(i-2.5)*w,t[n],w,label=n,color=c)
    ax.set_xticks(x); ax.set_xticklabels([o.replace(" (","\n(") for o in order],fontsize=8); ax.set_ylabel("Test MAE (veh/h)"); ax.grid(alpha=.25,axis="y")
axes[0].legend(fontsize=7.5); axes[0].set_title("By time of day",fontsize=10); axes[1].set_title("By day type",fontsize=10); axes[2].set_title("By size of the change in the next hour",fontsize=10)
plt.tight_layout(); plt.savefig("report/figures/analysis_E_error_analysis.png",dpi=170); plt.close()
# ---- F: TreeSHAP on 5000 random test rows (LightGBM)
lg=joblib.load(D+"model_lightgbm.joblib"); rng=np.random.default_rng(42); idx=rng.choice(len(te),5000,replace=False)
X=te[F].iloc[idx].copy()
for c in CATS: X[c]=X[c].astype("category")
sv=lg.predict(X,pred_contrib=True)[:,:-1]; imp=pd.Series(np.abs(sv).mean(0),index=F).sort_values(ascending=False)
print(imp.head(12).round(1).to_string())
grp={f:g for g,fs in cfg["feature_groups"].items() for f in fs}; gi=imp.groupby(grp).sum().sort_values(ascending=False); print((100*gi/gi.sum()).round(1).to_string())
imp.round(2).to_csv("report/figures/analysis_F_shap_importance.csv")
fig,ax=plt.subplots(1,2,figsize=(12,4.2)); top=imp.head(12).iloc[::-1]; ax[0].barh(top.index,top.values,color="#1f4e9a"); ax[0].set_xlabel("Mean |SHAP| (veh/h), LightGBM, 5,000 test rows"); ax[0].set_title("Features that move the prediction most",fontsize=10)
g2=gi.iloc[::-1]; ax[1].barh(g2.index,g2.values,color="#3a75c4"); ax[1].set_xlabel("Summed mean |SHAP| of the group (veh/h)"); ax[1].set_title("By feature group",fontsize=10)
for a in ax: a.grid(alpha=.25,axis="x")
plt.tight_layout(); plt.savefig("report/figures/analysis_F_interpretability.png",dpi=170); plt.close()
# SHAP of lag_week-like key features correlation with value
for f in ["prof_target","lag_0","anom_0","lag_week"]:
    if f in F: print(f,"corr(shap,value)",round(np.corrcoef(X[f].astype(float),sv[:,F.index(f)])[0,1],2))
