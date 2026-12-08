"""Aggregate feature-cell analysis and cross-fitted empirical price bands."""
import json
import hashlib
from pathlib import Path
import numpy as np
from sklearn.model_selection import KFold, GroupKFold
from audit import DATA, ROOT, FEATURES, TARGET, read_input, make_models, metrics

MODELS=("mean","cell_mean_shrunk_50","hist_gradient_boosting")
LEVELS=(.5,.8,.9)

def variance_partition(frame):
    y=frame[TARGET].to_numpy()
    overall=y.mean()
    total=float(np.sum((y-overall)**2))
    within=float(sum(np.sum((g[TARGET]-g[TARGET].mean())**2) for _,g in frame.groupby(FEATURES)))
    return {"total":total,"within":within,"between":total-within,
            "within_share":within/total if total else None}

def bands(train,valid,level):
    q=[(1-level)/2,(1+level)/2]
    def interval(g):
        return np.quantile(g[TARGET],q)
    cells={key:interval(g) for key,g in train.groupby(FEATURES)}
    carats={key:interval(g) for key,g in train.groupby(FEATURES[0])}
    overall=interval(train)
    return np.asarray([cells.get((a,b),carats.get(a,overall))
                       for a,b in valid[FEATURES].itertuples(index=False,name=None)])

def band_metrics(y,limits):
    return {"coverage":float(np.mean((y>=limits[:,0])&(y<=limits[:,1]))),
            "mean_width":float(np.mean(limits[:,1]-limits[:,0])),
            "below":int(np.sum(y<limits[:,0])),"above":int(np.sum(y>limits[:,1])),
            "n":len(y)}

def evaluate(train,grouped):
    y=train[TARGET].to_numpy()
    groups=train[FEATURES].astype(str).agg(":".join,axis=1)
    folds=list(GroupKFold(n_splits=5).split(train,y,groups) if grouped else
               KFold(n_splits=5,shuffle=True,random_state=42).split(train))
    pred={k:np.full(len(train),np.nan) for k in MODELS}
    limits={str(l):np.full((len(train),2),np.nan) for l in LEVELS}
    for a,b in folds:
        tr,va=train.iloc[a],train.iloc[b]
        if grouped and set(groups.iloc[a])&set(groups.iloc[b]):
            raise ValueError("Cell overlap")
        for k in MODELS:
            model,cols=make_models()[k]
            model.fit(tr[cols],y[a])
            pred[k][b]=model.predict(va[cols])
        for l in LEVELS:
            limits[str(l)][b]=bands(tr,va,l)
    if not all(np.isfinite(x).all() for x in [*pred.values(),*limits.values()]):
        raise ValueError("Incomplete predictions")
    result={"models":{k:metrics(y,p) for k,p in pred.items()},
            "bands":{l:band_metrics(y,p) for l,p in limits.items()},"cells":[]}
    for (a,b),idx in train.groupby(FEATURES).indices.items():
        ix=np.asarray(idx)
        result["cells"].append({"carat":int(a),"quality":int(b),"n":len(ix),
            "models":{k:{"mae":float(np.mean(abs(y[ix]-p[ix]))),
                         "bias":float(np.mean(p[ix]-y[ix]))} for k,p in pred.items()},
            "bands":{l:band_metrics(y[ix],p[ix]) for l,p in limits.items()}})
    return result

def build(train,test,recorded,stress):
    cells=[]
    test_counts=test.groupby(FEATURES).size().to_dict()
    for (a,b),g in train.groupby(FEATURES):
        y=g[TARGET].to_numpy()
        cells.append({"carat":int(a),"quality":int(b),"n":len(y),
                      "test_n":int(test_counts.get((a,b),0)),
                      "mean":float(y.mean()),"quantiles":np.quantile(y,[.1,.25,.5,.75,.9]).tolist()})
    row=evaluate(train,False)
    group=evaluate(train,True)
    for calc,expected in [(row["models"],recorded["models"]),(group["models"],stress["cell_holdout"])]:
        for k,vals in calc.items():
            for field,v in vals.items():
                if not np.isclose(v,expected[k][field],rtol=1e-6,atol=1e-8):
                    raise ValueError("Recorded metric mismatch: "+k+"/"+field)
    return {"recorded":recorded,"stress":stress,"cells":cells,"variance":variance_partition(train),
            "row":row,"group":group}

def from_files(folder=DATA,output=ROOT/"results"):
    recorded=json.loads((output/"metrics.json").read_text())
    stress=json.loads((output/"stress_test.json").read_text())
    if hashlib.sha256((folder/"train.csv").read_bytes()).hexdigest()!=recorded["train_sha256"]:
        raise ValueError("Training fingerprint mismatch")
    train,test,_=read_input(folder)
    result=build(train,test,recorded,stress)
    result["test_sha256"]=hashlib.sha256((folder/"test.csv").read_bytes()).hexdigest()
    return result
