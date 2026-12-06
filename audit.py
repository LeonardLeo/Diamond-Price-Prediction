"""Evaluate models on the released binned diamond data, without using hidden/raw targets."""
import json
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.model_selection import KFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parent
DATA=ROOT/"predicting-the-price-of-diamond/public"
FEATURES=["carat_bin","quality_bin"]
FLAG="measurement_flag"
TARGET="price"
ID="id"


def read_input(folder=DATA):
    train=pd.read_csv(folder/"train.csv")
    test=pd.read_csv(folder/"test.csv")
    sample=pd.read_csv(folder/"sample_submission.csv")
    for frame in (train,test):
        if not {ID,*FEATURES,FLAG}.issubset(frame.columns):
            raise ValueError("Missing public columns.")
        if frame[ID].isna().any() or not frame[ID].is_unique:
            raise ValueError("Row identifiers must be present and unique.")
        values=frame[FEATURES+[FLAG]].to_numpy(dtype=float)
        if not np.isfinite(values).all() or not np.equal(values,np.floor(values)).all():
            raise ValueError("Non-finite or non-integral ordinal features.")
        if not frame[FLAG].isin([0,1]).all():
            raise ValueError("Flag must be binary.")
    if TARGET not in train or TARGET in test:
        raise ValueError("Unexpected target placement.")
    if not np.isfinite(train[TARGET]).all() or train[TARGET].lt(0).any():
        raise ValueError("Invalid target values.")
    if set(train[ID])&set(test[ID]):
        raise ValueError("Training and test IDs overlap.")
    if list(sample.columns)!=[ID,TARGET] or not sample[ID].is_unique or set(sample[ID])!=set(test[ID]):
        raise ValueError("Sample submission IDs do not match test IDs.")
    return train,test,sample


class CellMean:
    """Shrink cell means toward the training-only carat-band mean."""
    def __init__(self,alpha=0):
        if alpha<0:raise ValueError("alpha must be nonnegative.")
        self.alpha=alpha

    def fit(self,X,y):
        frame=X[FEATURES].copy().reset_index(drop=True)
        frame[TARGET]=np.asarray(y)
        self.overall=float(frame[TARGET].mean())
        self.carat=frame.groupby("carat_bin")[TARGET].mean().to_dict()
        grouped=frame.groupby(FEATURES)[TARGET].agg(["sum","count"]).reset_index()
        self.cells={}
        for carat,quality,total,count in grouped.itertuples(index=False,name=None):
            prior=self.carat[carat]
            self.cells[(carat,quality)]=(total+self.alpha*prior)/(count+self.alpha)
        return self

    def predict(self,X):
        return np.asarray([self.cells.get((a,b),self.carat.get(a,self.overall))
                           for a,b in X[FEATURES].itertuples(index=False,name=None)],dtype=float)


def metrics(y,pred):
    return {"r2":float(r2_score(y,pred)),"mae":float(mean_absolute_error(y,pred)),
            "rmse":float(np.sqrt(mean_squared_error(y,pred)))}


def make_models():
    params={"learning_rate":.05,"max_depth":3,"max_iter":200,"min_samples_leaf":100,"random_state":42}
    return {"mean":(DummyRegressor(strategy="mean"),FEATURES),
            "cell_mean":(CellMean(0),FEATURES),
            "cell_mean_shrunk_10":(CellMean(10),FEATURES),
            "cell_mean_shrunk_50":(CellMean(50),FEATURES),
            "hist_gradient_boosting":(HistGradientBoostingRegressor(**params),FEATURES),
            "hist_gradient_boosting_with_flag":(HistGradientBoostingRegressor(**params),FEATURES+[FLAG])}


def submission(sample,test,pred):
    pred=np.asarray(pred,dtype=float)
    if len(pred)!=len(test) or not np.isfinite(pred).all() or not test[ID].is_unique:
        raise ValueError("Invalid prediction array or identifiers.")
    result=sample[[ID]].copy()
    result[TARGET]=result[ID].map(pd.Series(pred,index=test[ID]))
    if result[TARGET].isna().any() or set(result[ID])!=set(test[ID]):
        raise ValueError("Submission alignment failed.")
    return result


def run(folder=DATA,output=ROOT/"results"):
    train,test,sample=read_input(folder)
    y=train[TARGET].to_numpy()
    splits=list(KFold(n_splits=5,shuffle=True,random_state=42).split(train))
    names=list(make_models())
    predictions={name:np.full(len(train),np.nan) for name in names}
    fold_results={name:[] for name in names}
    for fold,(tr,va) in enumerate(splits,1):
        for name,(model,columns) in make_models().items():
            model.fit(train.iloc[tr][columns],y[tr])
            p=model.predict(train.iloc[va][columns])
            predictions[name][va]=p
            fold_results[name].append({"fold":fold,**metrics(y[va],p)})
    results={name:{**metrics(y,p),"folds":fold_results[name]} for name,p in predictions.items()}
    winner=max(names,key=lambda name:results[name]["r2"])
    oof=predictions[winner]
    bins=train[FEATURES].copy()
    bins["residual"]=y-oof
    bins["absolute_error"]=abs(y-oof)
    bins[TARGET]=y
    slices=bins.groupby("carat_bin").agg(n=(TARGET,"size"),mean_price=(TARGET,"mean"),
                                          mae=("absolute_error","mean"),mean_signed_error=("residual","mean")).reset_index()
    cell_counts=train.groupby(FEATURES)[TARGET].agg(["count","mean","std"]).reset_index()
    cell_keys=set(map(tuple,train[FEATURES].to_numpy()))
    unseen=sum(tuple(row) not in cell_keys for row in test[FEATURES].to_numpy())
    fitted,columns=make_models()[winner]
    fitted.fit(train[columns],y)
    result=submission(sample,test,fitted.predict(test[columns]))
    output.mkdir(parents=True,exist_ok=True)
    result.to_csv(output/"submission.csv",index=False)
    slices.to_csv(output/"carat_band_errors.csv",index=False)
    cell_counts.to_csv(output/"cell_summary.csv",index=False)
    report={"train_rows":len(train),"test_rows":len(test),"train_flag_nonzero":int(train[FLAG].sum()),
            "test_flag_nonzero":int(test[FLAG].sum()),"distinct_training_feature_cells":len(cell_counts),
            "unseen_test_cells_rows":int(unseen),"selected":winner,"models":results,
            "train_sha256":hashlib.sha256((folder/"train.csv").read_bytes()).hexdigest(),
            "evaluation":"Previously examined public training corpus; five-fold comparison, not independent test performance."}
    (output/"metrics.json").write_text(json.dumps(report,indent=2)+"\n")
    fig,ax=plt.subplots(figsize=(9,4.8),constrained_layout=True)
    order=sorted(names,key=lambda n:results[n]["r2"])
    ax.barh([n.replace("_"," ") for n in order],[results[n]["r2"] for n in order],color=["#126b65" if n==winner else "#8b9daa" for n in order])
    ax.set(xlabel="Pooled out-of-fold R²",title="How much signal remains in the released bins?",xlim=(min(-.02,min(results[n]["r2"] for n in names)),1))
    for i,n in enumerate(order):
        ax.text(max(0,results[n]["r2"])+.01,i,f"{results[n]['r2']:.4f}",va="center")
    fig.savefig(output/"model_comparison.png",dpi=170)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,4.8),constrained_layout=True)
    ax.plot(slices["carat_bin"],slices["mae"],marker="o",color="#126b65")
    ax.set(xlabel="Carat band (ordinal)",ylabel="Mean absolute error (target units)",title="Prediction error by carat band")
    ax.grid(axis="y",alpha=.25)
    fig.savefig(output/"carat_band_errors.png",dpi=170)
    plt.close(fig)
    return report


if __name__=="__main__":print(json.dumps(run(),indent=2))
