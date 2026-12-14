"""Reproduce the final five freight-rate models and all reported diagnostics.

Algorithm source: CD_Spotter4.ipynb, cells 5-48, downloaded 2026-12-14.
This module preserves the model formulas and parameters. English output labels,
portable paths, exports and explicit format checks are the only adaptations.
No network calls, package installation or notebook execution is required.
"""
from pathlib import Path
import argparse,json,hashlib,os,sys,time
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import StratifiedKFold
from threadpoolctl import threadpool_limits
SEMILLA=42
def preparar(df, ref):
    df = df.copy().reset_index(drop=True)
    mediana_peso = ref.assign(w=ref['weight'].abs()).groupby('equipment')['w'].median()
    df['w'] = df['weight'].abs().fillna(df['equipment'].map(mediana_peso)).fillna(ref['weight'].abs().median())
    df['ld'] = np.log(df['distance'])
    df['lw'] = np.log(df['w'])
    df['dow'] = df['date'].dt.dayofweek
    df['mes'] = df['date'].dt.month
    return df

def ciudad_mas_cercana(lat, lon, coords):
    dist2 = (coords['lat'] - lat) ** 2 + ((coords['lon'] - lon) * np.cos(np.radians(lat))) ** 2
    return dist2.idxmin()

def mapear_ciudades(df, coords):
    df = df.copy()
    for lado in ['pickup', 'delivery']:
        nuevas = ~df[lado].isin(coords.index)
        if nuevas.any() and f'{lado}_lat' in df.columns:
            df.loc[nuevas, lado] = [ciudad_mas_cercana(a, b, coords) for a, b in zip(df.loc[nuevas, f'{lado}_lat'], df.loc[nuevas, f'{lado}_lon'])]
    return df

def nivel_promedio(efectos_mes):
    return efectos_mes.mean()

def base_spline(x, nudos):
    t = np.asarray(nudos)
    k = len(t)
    esc = (t[-1] - t[0]) ** 2
    cols = [x]
    for j in range(k - 2):
        c = (np.maximum(x - t[j], 0) ** 3 - np.maximum(x - t[k - 2], 0) ** 3 * (t[k - 1] - t[j]) / (t[k - 1] - t[k - 2]) + np.maximum(x - t[k - 1], 0) ** 3 * (t[k - 2] - t[j]) / (t[k - 1] - t[k - 2])) / esc
        cols.append(c)
    return np.column_stack(cols)

M1_DELTA_HUBER = 0.05
M1_LAMBDA = 1.0
M1_ITER = 20
SPLINE_NUDOS = 5
M4_N_GRUPOS = 3

class LogLinealSpline:

    def __init__(self, delta=M1_DELTA_HUBER, lam=M1_LAMBDA, iteraciones=M1_ITER):
        self.delta, self.lam, self.iteraciones = (delta, lam, iteraciones)

    def _diseno(self, df, con_mes):
        S = base_spline(df['ld'].values, self.nudos)
        cols = {'constante': np.ones(len(df)), 'lw': df['lw'].values}
        for j in range(S.shape[1]):
            cols[f'spl_{j}'] = S[:, j]
        for e in self.equipos[1:]:
            ind = (df['equipment'] == e).values * 1.0
            cols['eq_' + e] = ind
            cols['eq_ld_' + e] = ind * df['ld'].values
        for c in self.origenes[1:]:
            cols['o_' + c] = (df['pickup'] == c).values * 1.0
        for c in self.destinos[1:]:
            cols['d_' + c] = (df['delivery'] == c).values * 1.0
        for d in range(1, 7):
            cols[f'dow_{d}'] = (df['dow'] == d).values * 1.0
        for m in self.meses[1:]:
            cols[f'mes_{m}'] = (df['mes'] == m).values * 1.0 if con_mes else np.zeros(len(df))
        return pd.DataFrame(cols)

    def fit(self, df):
        self.nudos = np.quantile(df['ld'], np.linspace(0.05, 0.95, SPLINE_NUDOS))
        self.equipos = sorted(df['equipment'].unique())
        self.origenes = sorted(df['pickup'].unique())
        self.destinos = sorted(df['delivery'].unique())
        self.meses = sorted(df['mes'].unique())
        X = self._diseno(df, con_mes=True)
        self.columnas = list(X.columns)
        X = X.values
        y = np.log(df['posted_rate'].values)
        pen = self.lam * np.eye(X.shape[1])
        pen[0, 0] = 0
        w = np.ones(len(y))
        for _ in range(self.iteraciones):
            Xw = X * w[:, None]
            self.beta = np.linalg.solve(Xw.T @ X + pen, Xw.T @ y)
            r = y - X @ self.beta
            w = np.where(np.abs(r) <= self.delta, 1.0, self.delta / np.maximum(np.abs(r), 1e-12))
        self.efectos_mes = pd.Series([0.0] + [self.beta[self.columnas.index(f'mes_{m}')] for m in self.meses[1:]], index=self.meses)
        self.nivel = nivel_promedio(self.efectos_mes)
        return self

    def predict(self, df):
        return np.exp(self._diseno(df, con_mes=False).values @ self.beta + self.nivel)

class M4Spline:

    def __init__(self, n_grupos=M4_N_GRUPOS):
        self.n_grupos = n_grupos

    def fit(self, df):
        self.cortes = np.quantile(df['w'], np.linspace(0, 1, self.n_grupos + 1)[1:-1])
        g = np.digitize(df['w'].values, self.cortes)
        self.submodelos = {k: LogLinealSpline().fit(df[g == k].reset_index(drop=True)) for k in np.unique(g)}
        return self

    def predict(self, df):
        g = np.digitize(df['w'].values, self.cortes)
        out = np.zeros(len(df))
        for k, m in self.submodelos.items():
            if (g == k).any():
                out[g == k] = m.predict(df[g == k].reset_index(drop=True))
        return out

SUAVE_NUDOS = 5
SUAVE_DELTA = 0.05
SUAVE_PENAL = 1.0
SUAVE_ITER = 25

class Suave:

    def _X(self, df, ajustar=False, con_mes=False):
        num = np.column_stack([base_spline(df['ld'].values, self.kd), base_spline(df['lw'].values, self.kw)])
        if ajustar:
            self.mu, self.sd = (num.mean(0), num.std(0))
        num = (num - self.mu) / self.sd
        cols = [np.ones(len(df)), *num.T]
        for e in self.cat['equipment'][1:]:
            ind = (df['equipment'] == e).values * 1.0
            cols += [ind, ind * num[:, 0]]
        for c in ['pickup', 'delivery', 'dow']:
            cols += [(df[c] == v).values * 1.0 for v in self.cat[c][1:]]
        self.i_mes = len(cols)
        cols += [(df['mes'] == m).values * 1.0 if con_mes else np.zeros(len(df)) for m in self.meses[1:]]
        return np.column_stack(cols)

    def fit(self, df):
        self.cat = {c: sorted(df[c].unique()) for c in ['equipment', 'pickup', 'delivery', 'dow']}
        self.meses = sorted(df['mes'].unique())
        self.kd = np.quantile(df['ld'], np.linspace(0.05, 0.95, SUAVE_NUDOS))
        self.kw = np.quantile(df['lw'], np.linspace(0.05, 0.95, SUAVE_NUDOS))
        X = self._X(df, ajustar=True, con_mes=True)
        y = np.log(df['posted_rate'].values)
        P = np.eye(X.shape[1]) * SUAVE_PENAL
        P[0, 0] = 0
        w = np.ones(len(y))
        for _ in range(SUAVE_ITER):
            b = np.linalg.solve(X.T @ (w[:, None] * X) + P, X.T @ (w * y))
            w = np.minimum(1, SUAVE_DELTA / np.maximum(np.abs(y - X @ b), 1e-12))
        self.beta = b
        self.efectos_mes = pd.Series(np.r_[0, b[self.i_mes:]], index=self.meses)
        self.nivel = nivel_promedio(self.efectos_mes)
        return self

    def predict(self, df):
        return np.exp(self._X(df) @ self.beta + self.nivel)

RUTA_K = 60
RUTA_CLIP = 0.4

RES_FOLDS = 3
RES_TOPE = 0.1
RES_INTENSIDAD = 1.0
RES_PONDERAR_USD = True
RES_ARBOL = dict(loss='absolute_error', learning_rate=0.04, max_iter=180, max_leaf_nodes=7, min_samples_leaf=150, l2_regularization=10, early_stopping=False, random_state=SEMILLA)

class ConRuta:

    def __init__(self, Base):
        self.Base = Base

    def fit(self, df):
        self.base = self.Base().fit(df)
        r = np.clip(np.log(df['posted_rate'].values) - np.log(self.base.predict(df)), -RUTA_CLIP, RUTA_CLIP)
        agg = pd.DataFrame({'ruta': (df['pickup'] + '|' + df['delivery']).values, 'r': r}).groupby('ruta')['r'].agg(['sum', 'count'])
        self.efecto_ruta = agg['sum'] / (agg['count'] + RUTA_K)
        return self

    def predict(self, df):
        ef = (df['pickup'] + '|' + df['delivery']).map(self.efecto_ruta).fillna(0).values
        return self.base.predict(df) * np.exp(ef)

class ConResidual:

    def __init__(self, Base):
        self.Base = Base

    def _F(self, df):
        X = df[['ld', 'lw', 'equipment', 'pickup', 'delivery', 'dow']].copy()
        for c, v in self.cat.items():
            X[c] = pd.Categorical(X[c], categories=v)
        return X

    def fit(self, df):
        r = np.zeros(len(df))
        for i_fit, i_val in StratifiedKFold(RES_FOLDS, shuffle=True, random_state=SEMILLA).split(df, df['mes']):
            a, b = (df.iloc[i_fit].reset_index(drop=True), df.iloc[i_val].reset_index(drop=True))
            rr = np.log(b['posted_rate'].values) - np.log(self.Base().fit(a).predict(b))
            r[i_val] = rr - pd.Series(rr).groupby(b['mes'].values).transform('median').values
        self.base = self.Base().fit(df)
        self.cat = {c: sorted(df[c].unique()) for c in ['equipment', 'pickup', 'delivery']}
        peso = None
        if RES_PONDERAR_USD:
            p = self.base.predict(df)
            peso = np.clip(p / np.median(p), 0.25, 4)
        self.arbol = HistGradientBoostingRegressor(categorical_features='from_dtype', **RES_ARBOL).fit(self._F(df), r, sample_weight=peso)
        return self

    def predict(self, df):
        c = np.clip(self.arbol.predict(self._F(df)), -RES_TOPE, RES_TOPE)
        return self.base.predict(df) * np.exp(RES_INTENSIDAD * c)

LAGS_HAC = 7
N_BOOT = 4000
BLOQUE_DIAS = 7
ALFA = 0.05
COBERTURA = 0.8

def metricas(y, p):
    e = y - p
    return {'MAE': np.mean(np.abs(e)), 'RMSE': np.sqrt(np.mean(e ** 2)), 'WAPE_%': 100 * np.sum(np.abs(e)) / np.sum(y), 'MdAPE_%': 100 * np.median(np.abs(e) / y), 'Sesgo (real − pred)': np.mean(e), 'R2': 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)}

def diebold_mariano(y, p1, p2, fechas, perdida='abs'):
    l1, l2 = (np.abs(y - p1), np.abs(y - p2)) if perdida == 'abs' else ((y - p1) ** 2, (y - p2) ** 2)
    d = pd.Series(l1 - l2).groupby(np.asarray(fechas)).mean().values
    n = len(d)
    z = d - d.mean()
    var = z @ z / n
    for k in range(1, LAGS_HAC + 1):
        var += 2 * (1 - k / (LAGS_HAC + 1)) * (z[k:] @ z[:-k]) / n
    dm = d.mean() / np.sqrt(var / n)
    return (dm, 2 * stats.norm.sf(abs(dm)))

def holm(pvalores):
    p = np.asarray(pvalores, float)
    orden = np.argsort(p)
    m = len(p)
    ajust = np.empty(m)
    acum = 0.0
    for rango, i in enumerate(orden):
        acum = max(acum, min(1.0, (m - rango) * p[i]))
        ajust[i] = acum
    return ajust

def bootstrap_dif_mae(y, p1, p2, fechas):
    dias, cod = np.unique(np.asarray(fechas), return_inverse=True)
    n = len(dias)
    s1 = np.bincount(cod, weights=np.abs(y - p1))
    s2 = np.bincount(cod, weights=np.abs(y - p2))
    c = np.bincount(cod)
    rng = np.random.default_rng(SEMILLA)
    inicios = rng.integers(0, n, size=(N_BOOT, int(np.ceil(n / BLOQUE_DIAS))))
    idx = ((inicios[:, :, None] + np.arange(BLOQUE_DIAS)) % n).reshape(N_BOOT, -1)[:, :n]
    dif = (s1[idx].sum(1) - s2[idx].sum(1)) / c[idx].sum(1)
    return np.quantile(dif, [0.025, 0.975])

def pinball(y, q, tau):
    return np.mean(np.maximum(tau * (y - q), (tau - 1) * (y - q)))

RUTA_K_PAR = 60

class ConRutaJerarquica:

    def __init__(self, Base):
        self.Base = Base

    @staticmethod
    def _par(df):
        return pd.Series(np.where(df['pickup'] < df['delivery'], df['pickup'] + '|' + df['delivery'], df['delivery'] + '|' + df['pickup']))

    def fit(self, df):
        self.base = self.Base().fit(df)
        r = np.clip(np.log(df['posted_rate'].values) - np.log(self.base.predict(df)), -RUTA_CLIP, RUTA_CLIP)
        par = self._par(df).values
        a = pd.DataFrame({'par': par, 'r': r}).groupby('par')['r'].agg(['sum', 'count'])
        self.ef_par = a['sum'] / (a['count'] + RUTA_K_PAR)
        r_dir = r - pd.Series(par).map(self.ef_par).values
        b = pd.DataFrame({'ruta': (df['pickup'] + '|' + df['delivery']).values, 'r': r_dir}).groupby('ruta')['r'].agg(['sum', 'count'])
        self.ef_dir = b['sum'] / (b['count'] + RUTA_K)
        return self

    def predict(self, df):
        ef = self._par(df).map(self.ef_par).fillna(0).values + (df['pickup'] + '|' + df['delivery']).map(self.ef_dir).fillna(0).values
        return self.base.predict(df) * np.exp(ef)

MODELS = {
    "Smooth + route + residual": lambda: ConResidual(lambda: ConRuta(Suave)),
    "M5 + residual": lambda: ConResidual(lambda: ConRuta(M4Spline)),
    "Smooth + route": lambda: ConRuta(Suave),
    "M4 spline + residual": lambda: ConResidual(M4Spline),
    "M5 (M4 spline + route)": lambda: ConRuta(M4Spline),
}
FOLDS={"May-Jun control":([1,2,3,4],[5,6]),
       "Jul-Aug selection":([1,2,3,4,5,6],[7,8]),
       "Sep-Oct comparison":([1,2,3,4,5,6,7,8],[9,10])}
METRIC_NAMES={"WAPE_%":"WAPE_pct","MdAPE_%":"MdAPE_pct","Sesgo (real − pred)":"Bias_actual_minus_predicted"}

def load_csv(data_dir,name,dates=False):
    for filename in [name,name.replace("_","-")]:
        path=data_dir/filename
        if path.is_file():return pd.read_csv(path,parse_dates=["date"] if dates else None)
    raise FileNotFoundError(f"Missing {name} in {data_dir}")

def point_metrics(y,p):
    return {METRIC_NAMES.get(k,k):float(v) for k,v in metricas(y,p).items()}

def main(data_dir,output_dir,threads=3,include_hypotheses=True):
    out=Path(output_dir);out.mkdir(parents=True,exist_ok=True)
    data=Path(data_dir)
    train=load_csv(data,"train_test.csv",True);train["mes"]=train.date.dt.month
    validation=load_csv(data,"validation.csv",True)
    template=load_csv(data,"validation_predictions_template.csv")
    december_original=load_csv(data,"december_chart_inputs.csv")
    december=december_original.assign(date=pd.to_datetime(december_original.date))
    assert train.load_id.is_unique and validation.load_id.is_unique and template.load_id.is_unique
    assert set(validation.load_id)==set(template.load_id) and not set(train.load_id)&set(validation.load_id)
    assert train.posted_rate.gt(0).all() and np.isfinite(train.posted_rate).all()
    all_metrics=[];fold_predictions={};split_rows=[]
    start=time.perf_counter()
    with threadpool_limits(limits=threads):
        for fold,(months_fit,months_test) in FOLDS.items():
            raw_fit=train[train.mes.isin(months_fit)]
            raw_test=train[train.mes.isin(months_test)]
            a=preparar(raw_fit,raw_fit);b=preparar(raw_test,raw_fit)
            assert a.date.max()<b.date.min()
            split_rows.append(dict(fold=fold,train_n=len(a),test_n=len(b),train_start=str(a.date.min().date()),
                                   train_end=str(a.date.max().date()),test_start=str(b.date.min().date()),test_end=str(b.date.max().date())))
            y=b.posted_rate.to_numpy()
            rpm=(a.posted_rate/a.distance).groupby(a.equipment).median()
            predictions={"Baseline":(b.distance*b.equipment.map(rpm)).to_numpy()}
            for name,factory in MODELS.items():
                predictions[name]=factory().fit(a).predict(b)
                print(f"{fold}: {name}, MAE={np.mean(np.abs(y-predictions[name])):.8f}",flush=True)
            frame=b[["load_id","date","posted_rate","distance","weight","equipment"]].copy()
            for name,pred in predictions.items():
                frame[name]=pred
                all_metrics.append(dict(fold=fold,model=name,**point_metrics(y,pred)))
            frame.to_csv(out/(fold[:7].replace("-","_")+"_predictions.csv"),index=False)
            fold_predictions[fold]=dict(y=y,dates=b.date.to_numpy(),distance=b.distance.to_numpy(),a=a,preds=predictions,b=b)
        metrics=pd.DataFrame(all_metrics)
        metrics.to_csv(out/"point_metrics_all_folds.csv",index=False)
        pd.DataFrame(split_rows).to_csv(out/"splits.csv",index=False)
        selected=metrics[(metrics.fold=="Jul-Aug selection")&(metrics.model!="Baseline")].sort_values("MAE").iloc[0].model
        print("Selected:",selected,flush=True)
        cmp=fold_predictions["Sep-Oct comparison"];sel=fold_predictions["Jul-Aug selection"]
        metrics[metrics.fold=="Sep-Oct comparison"].sort_values("MAE").to_csv(out/"point_metrics_comparison.csv",index=False)
        paired=[];all_pairs=[]
        for fold in ["Jul-Aug selection","Sep-Oct comparison"]:
            f=fold_predictions[fold];pf=f["preds"][selected]
            for name,p in f["preds"].items():
                if name==selected:continue
                da,pa=diebold_mariano(f["y"],pf,p,f["dates"],"abs")
                ds,ps=diebold_mariano(f["y"],pf,p,f["dates"],"cuad")
                lo,hi=bootstrap_dif_mae(f["y"],pf,p,f["dates"])
                paired.append(dict(fold=fold,reference=name,delta_MAE=np.mean(abs(f["y"]-pf))-np.mean(abs(f["y"]-p)),
                                   CI95_low=lo,CI95_high=hi,DM_absolute=da,p_absolute=pa,DM_squared=ds,p_squared=ps))
        paired=pd.DataFrame(paired)
        for loss in ["absolute","squared"]:paired[f"p_{loss}_Holm_5"]=paired.groupby("fold")[f"p_{loss}"].transform(lambda x:holm(x.to_numpy()))
        paired.to_csv(out/"winner_vs_alternatives.csv",index=False)
        names=list(cmp["preds"])
        for loss in ["abs","cuad"]:
            rows=[]
            for i,a_name in enumerate(names):
                for b_name in names[i+1:]:
                    dm,p=diebold_mariano(cmp["y"],cmp["preds"][a_name],cmp["preds"][b_name],cmp["dates"],loss)
                    rows.append(dict(loss="absolute" if loss=="abs" else "squared",model_a=a_name,model_b=b_name,DM=dm,p=p))
            adj=holm([r["p"] for r in rows])
            for row,p in zip(rows,adj):row["p_Holm_15"]=p
            all_pairs.extend(rows)
        pd.DataFrame(all_pairs).to_csv(out/"all_pairwise_DM.csv",index=False)
        # These are transferred-residual diagnostics, not calibrated-coverage guarantees.
        threshold=float((cmp["a"].posted_rate/cmp["a"].distance).quantile(.75))
        event=(cmp["y"]/cmp["distance"]>threshold).astype(float)
        climate=float(((cmp["a"].posted_rate/cmp["a"].distance)>threshold).mean())
        climate_brier=float(np.mean((climate-event)**2))
        probability_rows=[];probabilities=cmp["b"][["load_id","date","posted_rate"]].copy();probabilities["event_high_rpm"]=event
        for name,p in cmp["preds"].items():
            residual=np.sort(np.log(sel["y"])-np.log(sel["preds"][name]))
            probability=1-np.searchsorted(residual,np.log(threshold*cmp["distance"])-np.log(p),side="right")/len(residual)
            lo=p*np.exp(np.quantile(residual,.1));hi=p*np.exp(np.quantile(residual,.9))
            brier=float(np.mean((probability-event)**2))
            probability_rows.append(dict(model=name,Brier=brier,Brier_skill=1-brier/climate_brier,
                                         coverage_80=float(np.mean((cmp["y"]>=lo)&(cmp["y"]<=hi))),
                                         mean_interval_width=float(np.mean(hi-lo)),Pinball_q10=float(pinball(cmp["y"],lo,.1)),
                                         Pinball_q90=float(pinball(cmp["y"],hi,.9))))
            probabilities[name]=probability
        prob_metrics=pd.DataFrame(probability_rows)
        prob_metrics.to_csv(out/"probabilistic_metrics.csv",index=False)
        probabilities.to_csv(out/"event_probabilities.csv",index=False)
        # Segment diagnostics reproduce the notebook's comparison-period quantile bins.
        segmented=[]
        segment_values={"equipment":cmp["b"].equipment.to_numpy(),
                        "distance_tercile":pd.qcut(cmp["b"].distance,3,labels=["short","medium","long"]).astype(str).to_numpy()}
        for dimension,values in segment_values.items():
            for group in sorted(set(values)):
                mask=values==group
                for name,p in cmp["preds"].items():segmented.append(dict(dimension=dimension,group=group,model=name,n=int(sum(mask)),**point_metrics(cmp["y"][mask],p[mask])))
        pd.DataFrame(segmented).to_csv(out/"segment_metrics.csv",index=False)
        hypothesis_metrics=[];hypothesis_significance=[]
        if include_hypotheses:
            hypotheses={"H1 Smooth + residual":lambda:ConResidual(Suave),
                        "H2 Smooth + hierarchical route + residual":lambda:ConResidual(lambda:ConRutaJerarquica(Suave))}
            for fold,f in fold_predictions.items():
                predictions={name:f["preds"][name] for name in [selected,"M5 + residual"]}
                for name,factory in hypotheses.items():predictions[name]=factory().fit(f["a"]).predict(f["b"])
                predictions["H3 Average of the two best"]=(predictions[selected]+predictions["M5 + residual"])/2
                for name,p in predictions.items():
                    hypothesis_metrics.append(dict(fold=fold,model=name,**point_metrics(f["y"],p)))
                    if fold!="May-Jun control" and name!=selected:
                        dm,pa=diebold_mariano(f["y"],p,predictions[selected],f["dates"],"abs")
                        dms,ps=diebold_mariano(f["y"],p,predictions[selected],f["dates"],"cuad")
                        lo,hi=bootstrap_dif_mae(f["y"],p,predictions[selected],f["dates"])
                        hypothesis_significance.append(dict(fold=fold,alternative=name,delta_MAE=point_metrics(f["y"],p)["MAE"]-point_metrics(f["y"],predictions[selected])["MAE"],CI95_low=lo,CI95_high=hi,DM_absolute=dm,p_absolute=pa,DM_squared=dms,p_squared=ps))
                print("Additional hypotheses:",fold,flush=True)
            pd.DataFrame(hypothesis_metrics).to_csv(out/"additional_hypotheses_metrics.csv",index=False)
            hsig=pd.DataFrame(hypothesis_significance)
            for loss in ["absolute","squared"]:hsig[f"p_{loss}_Holm_4"]=hsig.groupby("fold")[f"p_{loss}"].transform(lambda x:holm(x.to_numpy()))
            hsig.to_csv(out/"additional_hypotheses_tests.csv",index=False)
        coordinates=pd.concat([train[["pickup","pickup_lat","pickup_lon"]].set_axis(["ciudad","lat","lon"],axis=1),train[["delivery","delivery_lat","delivery_lon"]].set_axis(["ciudad","lat","lon"],axis=1)]).drop_duplicates("ciudad").set_index("ciudad")
        full=preparar(train,train);v=preparar(mapear_ciudades(validation,coordinates),train);d=preparar(december,train)
        final_validation={};final_december={};checks=[]
        for name,factory in MODELS.items():
            model=factory().fit(full)
            final_validation[name]=model.predict(v);final_december[name]=model.predict(d)
            print("Final fit:",name,flush=True)
        frame=template[["load_id"]].copy()
        for name,p in final_validation.items():frame[name]=frame.load_id.map(pd.Series(p,index=v.load_id))
        frame.to_csv(out/"all_validation_predictions.csv",index=False)
        december_all=december_original.copy()
        for name,p in final_december.items():december_all[name]=p
        december_all.to_csv(out/"all_december_predictions.csv",index=False)
        submission=frame[["load_id",selected]].rename(columns={selected:"predicted_rate"})
        submission.predicted_rate=submission.predicted_rate.round(2)
        december_submission=december_original.copy();december_submission.predicted_rate=np.round(final_december[selected],2)
        assert list(submission.columns)==["load_id","predicted_rate"] and len(submission)==12000
        assert submission.load_id.equals(template.load_id) and np.isfinite(submission.predicted_rate).all() and submission.predicted_rate.gt(0).all()
        assert len(december_submission)==31 and np.isfinite(december_submission.predicted_rate).all() and december_submission.predicted_rate.gt(0).all()
        pd.testing.assert_frame_equal(december_submission.drop(columns="predicted_rate"),december_original.drop(columns="predicted_rate"))
        (out/"data").mkdir(exist_ok=True)
        submission.to_csv(out/"validation_predictions.csv",index=False)
        december_submission.to_csv(out/"data/december_chart_inputs.csv",index=False)
        pred_agreement=[]
        pf=final_validation[selected]
        for name,p in final_validation.items():pred_agreement.append(dict(model=name,mean_absolute_difference=float(np.mean(abs(p-pf))),mean_relative_difference_pct=float(100*np.mean(abs(p-pf)/pf)),correlation=float(np.corrcoef(p,pf)[0,1]),mean_prediction=float(p.mean())))
        pd.DataFrame(pred_agreement).to_csv(out/"validation_prediction_agreement.csv",index=False)
        pd.DataFrame(final_december).describe().to_csv(out/"december_summary.csv")
        import sklearn,scipy
        evidence=dict(source="CD_Spotter4.ipynb",source_id="1_v3yGu_TWs_zur0FDCZJ_tuGlDlX-DXa",winner=selected,
            source_cells=dict(models=[5,8,9,11,12,14,15,16,18],point_metrics=[21,23,24],DM_bootstrap=[21,27,29],probabilistic=[31],final_predictions=[33],hypotheses=[45,46,47,48],scorer=[51,52]),
            versions=dict(python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__),
            splits=split_rows,metrics=metrics.to_dict(orient="records"),probabilistic=prob_metrics.to_dict(orient="records"),
            winner_comparisons=paired.to_dict(orient="records"),all_pairwise=all_pairs,
            event=dict(definition="rate per mile above training Jan-Aug 75th percentile",threshold_rpm=threshold,frequency_test=float(event.mean()),climate_probability=climate,climate_brier=climate_brier),
            december=dict(mean=float(december_submission.predicted_rate.mean()),minimum=float(december_submission.predicted_rate.min()),maximum=float(december_submission.predicted_rate.max())),
            validation=dict(n=len(submission),minimum=float(submission.predicted_rate.min()),maximum=float(submission.predicted_rate.max()),mean=float(submission.predicted_rate.mean())),
            checks="Exact IDs/order, 12000/31 rows, finite positive rates, unchanged December inputs verified",elapsed_seconds=time.perf_counter()-start)
        (out/"final_evidence.json").write_text(json.dumps(evidence,indent=2,ensure_ascii=False),encoding="utf-8")
        print("Reproduction completed:",out,flush=True)
    return evidence

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir",type=Path,default=Path("data"))
    parser.add_argument("--output-dir",type=Path,default=Path("results"))
    parser.add_argument("--threads",type=int,default=3)
    parser.add_argument("--skip-hypotheses",action="store_true")
    args=parser.parse_args()
    main(args.data_dir,args.output_dir,args.threads,not args.skip_hypotheses)
