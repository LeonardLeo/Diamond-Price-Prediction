"""Stress test unseen carat/quality combinations and validate the persisted submission."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from audit import ROOT,DATA,FEATURES,ID,TARGET,read_input,make_models,metrics


def cell_holdout(train):
    groups=train[FEATURES].astype(str).agg(":".join,axis=1)
    y=train[TARGET].to_numpy()
    chosen=["mean","cell_mean_shrunk_50","hist_gradient_boosting"]
    out={k:np.full(len(train),np.nan) for k in chosen}
    for tr,te in GroupKFold(n_splits=5).split(train,y,groups):
        assert not set(groups.iloc[tr])&set(groups.iloc[te])
        for name in chosen:
            model,cols=make_models()[name]
            model.fit(train.iloc[tr][cols],y[tr])
            out[name][te]=model.predict(train.iloc[te][cols])
    assert all(np.isfinite(v).all() for v in out.values())
    return {k:metrics(y,v) for k,v in out.items()}


def verify_submission(path,sample):
    frame=pd.read_csv(path)
    if list(frame.columns)!=[ID,TARGET] or not frame[ID].equals(sample[ID]):
        raise ValueError("Persisted submission does not follow the sample ID order.")
    if not np.isfinite(frame[TARGET]).all():
        raise ValueError("Persisted predictions are not finite.")
    return {"rows":len(frame),"ordered_ids":"pass","finite_predictions":"pass"}


def run():
    train,test,sample=read_input(DATA)
    report={"submission":verify_submission(ROOT/"results/submission.csv",sample),
            "cell_holdout":cell_holdout(train),
            "interpretation":"Grouped stress test with entirely unseen feature combinations. Not a model-selection criterion: actual test combinations are already represented in training."}
    (ROOT/"results/stress_test.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))
if __name__=="__main__":run()
