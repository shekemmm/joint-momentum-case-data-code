from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]; DATA=ROOT/'01_原始数据'/'CSMAR原始下载'; BASE=ROOT/'02_清洗与中间数据'
FACT=BASE/'03_因子构造'/'factor_panel.csv.gz'; POOL=BASE/'02_申万数据准备'/'monthly_stock_pool_sw.csv.gz'; FIN=BASE/'01_基础清洗'/'财务PIT合并.csv.gz'
OUT=ROOT/'04_实证结果'/'02_多因子回测'; OUT.mkdir(parents=True,exist_ok=True)
START='2014-03-31'; END='2023-12-29'; SIG_START='2014-03-01'; SIG_END='2023-12-31'; TOPQ=.10
LABELS={'HS300':'沪深300','baseline':'Size+BP基准','research':'Size+BP+CMC研究','equal':'等权1/3','lowcmc':'低CMC10%','highcmc':'高CMC40%'}
MODELS={
 'baseline':(0.50,0.50,0.00),
 'research':(0.40,0.40,0.20),
 'equal':(1/3,1/3,1/3),
 'lowcmc':(0.45,0.45,0.10),
 'highcmc':(0.30,0.30,0.40),
}
COSTS=[0,10,20]
PERIODS=[('2014-04—2023-12（全样本）','2014-04-01','2023-12-31'),('2014-04—2019-12（早期）','2014-04-01','2019-12-31'),('2020-01—2023-12（后期）','2020-01-01','2023-12-31')]
plt.rcParams['figure.dpi']=180; plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei']; plt.rcParams['axes.unicode_minus']=False

def daily_files():
 out=[]
 for p in sorted(DATA.glob('*日个股回报率*.zip')):
  with zipfile.ZipFile(p) as z:
   n=[x for x in z.namelist() if x.lower().endswith('.csv')][0]; d=pd.read_csv(z.open(n),encoding='utf-8-sig',dtype=str,usecols=['Trddt'],nrows=1)
  if len(d) and d.Trddt.iloc[0][:4] in {str(y) for y in range(2014,2020)}: out.append(p)
 for p in sorted((DATA/'2020至2026年重新补充').glob('*日个股回报率*.zip')):
  with zipfile.ZipFile(p) as z:
   n=[x for x in z.namelist() if x.lower().endswith('.csv')][0]; d=pd.read_csv(z.open(n),encoding='utf-8-sig',dtype=str,usecols=['Trddt'],nrows=1)
  if len(d) and d.Trddt.iloc[0][:4] in {str(y) for y in range(2020,2024)}: out.append(p)
 return out

def load_returns_and_index():
 parts=[]
 for p in daily_files():
  with zipfile.ZipFile(p) as z:
   n=[x for x in z.namelist() if x.lower().endswith('.csv')][0]; d=pd.read_csv(z.open(n),encoding='utf-8-sig',dtype={'Stkcd':str,'Trddt':str},usecols=['Stkcd','Trddt','Markettype','Dretwd'])
  d=d[d.Trddt.between(START,END)].copy(); d['Stkcd']=d.Stkcd.str.zfill(6); d['Markettype']=pd.to_numeric(d.Markettype,errors='coerce'); d['Dretwd']=pd.to_numeric(d.Dretwd,errors='coerce'); d=d[d.Markettype.isin({1,4,16,32,64})]; parts.append(d[['Trddt','Stkcd','Dretwd']])
 daily=pd.concat(parts,ignore_index=True).drop_duplicates(['Stkcd','Trddt'])
 with zipfile.ZipFile(next(DATA.glob('*指数文件145814272*.zip'))) as z: ix=pd.read_csv(z.open('TRDNEW_Index.csv'),dtype=str,usecols=['Indexcd','Trddt','Clsindex'])
 ix=ix[ix.Indexcd=='000300'].copy(); ix['Trddt']=pd.to_datetime(ix.Trddt); ix['close']=pd.to_numeric(ix.Clsindex,errors='coerce'); ix=ix[ix.Trddt.between(pd.Timestamp(START),pd.Timestamp(END))].sort_values('Trddt')
 return daily,ix.dropna(subset=['close'])

def winsor_z(s):
 s=pd.Series(s,dtype='float64'); s=s.replace([np.inf,-np.inf],np.nan); s=s.dropna()
 if len(s)<10 or s.std(ddof=0)==0: return pd.Series(np.nan,index=s.index)
 lo,hi=s.quantile([.01,.99]); q=s.clip(lo,hi); return (q-q.mean())/q.std(ddof=0)

def build_model_panel():
 panel=pd.read_csv(FACT,dtype={'Stkcd':str,'date':str}); panel=panel[panel.CMC.notna()].copy(); panel=panel[(panel.date>=SIG_START)&(panel.date<=SIG_END)]
 pool=pd.read_csv(POOL,dtype={'Stkcd':str,'date':str},usecols=['Stkcd','date','Dsmvtll'])
 fin=pd.read_csv(FIN,dtype={'Stkcd':str}); fin['Stkcd']=fin.Stkcd.str.zfill(6); fin['Annodt_dt']=pd.to_datetime(fin.Annodt_dt,errors='coerce'); fin['Accper_dt']=pd.to_datetime(fin.Accper_dt,errors='coerce'); fin['equity']=pd.to_numeric(fin.equity,errors='coerce'); fin=fin.dropna(subset=['Annodt_dt','equity'])
 out=[]
 for dt,g in panel.groupby('date'):
  p=pool[pool.date==dt][['Stkcd','Dsmvtll']]; m=g.merge(p,on='Stkcd',how='left'); avail=fin[fin.Annodt_dt<=pd.Timestamp(dt)].sort_values(['Stkcd','Accper_dt','Annodt_dt']).drop_duplicates('Stkcd',keep='last')[['Stkcd','equity']]; m=m.merge(avail,on='Stkcd',how='left')
  m['size_raw']=np.log(m.Dsmvtll.where(m.Dsmvtll>0)); m['bp']=m.equity/(m.Dsmvtll*1000); m=m[np.isfinite(m.bp)&(m.bp>0)&np.isfinite(m.size_raw)&m.CMC.notna()].copy()
  for c in ['size_raw','bp','CMC']:
   z=winsor_z(m[c]); m[c+'_z']=z.reindex(m.index)
  m['size_z']=-m['size_raw_z']; m['cmc_z']=m['CMC_z']
  out.append(m[['date','Stkcd','industry_code','industry_name','Dsmvtll','equity','size_raw','bp','CMC','size_z','bp_z','cmc_z']])
 mp=pd.concat(out,ignore_index=True); mp.to_csv(OUT/'monthly_model_panel.csv.gz',index=False,compression='gzip',encoding='utf-8-sig')
 return mp

def make_targets(mp,cal):
 targets={m:{} for m in MODELS}; target_detail=[]; cal_idx={d:i for i,d in enumerate(cal)}; signal_dates=sorted(mp.date.unique())
 for ds in signal_dates:
  g=mp[mp.date==ds].dropna(subset=['size_z','bp_z','cmc_z'])
  n=len(g)
  if n<20: continue
  k=cal_idx.get(ds); 
  if k is None or k+1>=len(cal): continue
  rd=cal[k+1]
  for name,(ws,wb,wc) in MODELS.items():
   score=ws*g.size_z+wb*g.bp_z+wc*g.cmc_z; top=int(np.ceil(TOPQ*n)); sel=g.loc[score.nlargest(top).index,'Stkcd'].tolist(); targets[name][rd]=sel
   target_detail.append({'model':name,'signal_date':ds,'rebalance_date':rd,'n_valid':n,'n_holdings':len(sel)})
 return targets,pd.DataFrame(target_detail)

def simulate(cal,retmat,codes,targets,cost_bps):
 pos={c:i for i,c in enumerate(codes)}; values={}; nav=[]; records=[]
 for i,ds in enumerate(cal):
  # existing holdings earn today's return
  if values:
   for c in list(values):
    j=pos.get(c); r=float(retmat[i,j]) if j is not None and np.isfinite(retmat[i,j]) else 0.0; values[c]*=(1+r)
  # rebalance at today's close; new holdings earn from next day
  if ds in targets:
   total=sum(values.values()) if values else 1.0; old={c:v/total for c,v in values.items()} if total>0 else {}
   sel=targets[ds]; tw={c:1.0/len(sel) for c in sel}; union=set(old)|set(tw); gross=sum(abs(tw.get(c,0)-old.get(c,0)) for c in union); oneway=gross/2; cost=total*gross*cost_bps/10000; total2=total-cost; values={c:total2*tw[c] for c in sel}
   records.append({'rebalance_date':ds,'n_holdings':len(sel),'one_way_turnover':oneway,'traded_notional':gross,'cost_pct':cost/total if total>0 else np.nan,'portfolio_value_before_cost':total})
  nav.append(sum(values.values()) if values else 1.0)
 return pd.Series(nav,index=pd.to_datetime(cal)),pd.DataFrame(records)

def perf(r):
 r=pd.Series(r).dropna();
 if len(r)==0: return dict(n=0,ann_return=np.nan,ann_vol=np.nan,sharpe=np.nan,max_drawdown=np.nan,positive_share=np.nan)
 nav=(1+r).cumprod(); vol=float(r.std(ddof=1)*np.sqrt(52)); arith=float(r.mean()*52); geo=float(nav.iloc[-1]**(52/len(r))-1) if nav.iloc[-1]>0 else np.nan
 return dict(n=len(r),ann_return=geo,ann_vol=vol,sharpe=arith/vol if vol>0 else np.nan,max_drawdown=float((nav/nav.cummax().clip(lower=1.0)-1).min()),positive_share=float((r>0).mean()))

def main():
 mp=build_model_panel(); daily,idx=load_returns_and_index(); cal=sorted(idx.Trddt.dt.strftime('%Y-%m-%d').unique()); ret=daily.pivot(index='Trddt',columns='Stkcd',values='Dretwd').reindex(cal).fillna(0.0); codes=list(ret.columns); retmat=ret.values
 targets,target_detail=make_targets(mp,cal); target_detail.to_csv(OUT/'rebalance_records.csv',index=False,encoding='utf-8-sig')
 print('model panel',len(mp),'dates',mp.date.nunique(),'stocks avg',mp.groupby('date').size().mean(),'cal',len(cal),'targets', {k:len(v) for k,v in targets.items()},flush=True)
 # weekly dates: include start date and week-end dates
 cdt=pd.to_datetime(cal); week_end=sorted(cdt.to_series().groupby(cdt.to_series().dt.to_period('W-FRI')).max().tolist()); sample_dates=[pd.Timestamp(START)]+[d for d in week_end if d>pd.Timestamp(START)]
 # run simulations
 core_models=('baseline','research')
 costs_by_model={name: COSTS if name in core_models else (0,10) for name in MODELS}
 navs={}; turn={}
 for name,costs in costs_by_model.items():
  for c in costs:
   key=f'{name}_cost{c}'; nv,rd=simulate(cal,retmat,codes,targets[name],c); navs[key]=nv; turn[key]=rd
  print('sim',name,flush=True)
 # weekly return table
 navw=pd.DataFrame({k:v.reindex(sample_dates).ffill() for k,v in navs.items()}); navw.index.name='date'
 ixw=pd.Series(idx.close.values,index=pd.to_datetime(idx.Trddt)).reindex(sample_dates).ffill(); navw.insert(0,'HS300',ixw); navw.index.name='date'; navw.to_csv(OUT/'model_weekly_nav.csv',index_label='date',encoding='utf-8-sig')
 wr=navw.pct_change(); wr.index.name='date'; wr.to_csv(OUT/'weekly_returns.csv.gz',index_label='date',compression='gzip',encoding='utf-8-sig')
 # full-sample metrics for all models, subperiod metrics for the two main models
 rows=[]; excess_rows=[]
 for label,start,end in PERIODS:
  idxp=wr[(wr.index>=pd.Timestamp(start))&(wr.index<=pd.Timestamp(end))]
  hs=idxp.HS300
  period_models=MODELS if label==PERIODS[0][0] else core_models
  for name in period_models:
   for c in costs_by_model[name]:
    key=f'{name}_cost{c}'; r=idxp[key]; p=perf(r)
    # excess vs HS300 / baseline same cost
    ex_hs=r-hs
    rows.append({'period':label,'model':name,'cost_bps':c,'ann_return':p['ann_return'],'ann_vol':p['ann_vol'],'sharpe':p['sharpe'],'max_drawdown':p['max_drawdown'],'positive_week_share':p['positive_share'],'excess_hs300_mean_weekly':ex_hs.mean(),'excess_hs300_ann_arith':ex_hs.mean()*52,'excess_hs300_ann_vol':ex_hs.std(ddof=1)*np.sqrt(52),'excess_hs300_ir':(ex_hs.mean()*52)/(ex_hs.std(ddof=1)*np.sqrt(52)) if ex_hs.std(ddof=1)>0 else np.nan,'excess_hs300_positive_share':(ex_hs>0).mean()})
    if name=='research':
     base=idxp[f'baseline_cost{c}']; ex_b=r-base; rel_b=(1+r).cumprod()/(1+base).cumprod(); excess_rows.append({'period':label,'model':name,'cost_bps':c,'excess_vs_baseline_mean_weekly':ex_b.mean(),'excess_vs_baseline_ann_arith':ex_b.mean()*52,'excess_vs_baseline_ann_vol':ex_b.std(ddof=1)*np.sqrt(52),'excess_vs_baseline_ir':(ex_b.mean()*52)/(ex_b.std(ddof=1)*np.sqrt(52)) if ex_b.std(ddof=1)>0 else np.nan,'excess_vs_baseline_positive_share':(ex_b>0).mean(),'excess_vs_baseline_max_drawdown':float((rel_b/rel_b.cummax()-1).min()),'relative_nav_end':float(rel_b.iloc[-1])})
 # baseline/research metrics and HS300 separately
 hrows=[]
 for label,start,end in PERIODS:
  hs=wr[(wr.index>=pd.Timestamp(start))&(wr.index<=pd.Timestamp(end))].HS300; p=perf(hs); hrows.append({'period':label,'model':'HS300','cost_bps':0,'ann_return':p['ann_return'],'ann_vol':p['ann_vol'],'sharpe':p['sharpe'],'max_drawdown':p['max_drawdown'],'positive_week_share':p['positive_share'],'excess_hs300_mean_weekly':np.nan,'excess_hs300_ann_arith':np.nan,'excess_hs300_ann_vol':np.nan,'excess_hs300_ir':np.nan,'excess_hs300_positive_share':np.nan})
 metrics=pd.DataFrame(hrows+rows); metrics.to_csv(OUT/'backtest_metrics.csv',index=False,encoding='utf-8-sig')
 excess=pd.DataFrame(excess_rows); excess.to_csv(OUT/'incremental_analysis.csv',index=False,encoding='utf-8-sig')
 # turnover summary
 tr=[]
 for name,costs in costs_by_model.items():
  for c in costs:
   x=turn[f'{name}_cost{c}']; tr.append({'model':name,'cost_bps':c,'rebalances':len(x),'mean_one_way_turnover':x.one_way_turnover.mean(),'median_one_way_turnover':x.one_way_turnover.median(),'annualized_turnover':x.one_way_turnover.mean()*12,'total_traded_notional':x.traded_notional.sum(),'mean_cost_pct':x.cost_pct.mean()})
 pd.DataFrame(tr).to_csv(OUT/'turnover_summary.csv',index=False,encoding='utf-8-sig')
 # weight sensitivity full period, cost 0 and10
 wrows=[]
 for name,(ws,wb,wc) in MODELS.items():
  for c in [0,10]:
   r=metrics[(metrics.period==PERIODS[0][0])&(metrics.model==name)&(metrics.cost_bps==c)].iloc[0]; b=metrics[(metrics.period==PERIODS[0][0])&(metrics.model=='baseline')&(metrics.cost_bps==c)].iloc[0]
   wrows.append({'model':name,'size_weight':ws,'bp_weight':wb,'cmc_weight':wc,'cost_bps':c,'ann_return':r.ann_return,'ann_vol':r.ann_vol,'sharpe':r.sharpe,'max_drawdown':r.max_drawdown,'ann_excess_vs_baseline':r.ann_return-b.ann_return,'sharpe_diff_vs_baseline':r.sharpe-b.sharpe})
 w=pd.DataFrame(wrows); w.to_csv(OUT/'weight_sensitivity.csv',index=False,encoding='utf-8-sig')
 # plots: net value net 10bp, HS300, baseline/research; include gross 0? use 10 main
 fig,ax=plt.subplots(figsize=(11,5)); x=navw.index
 ax.plot(x,navw.HS300/navw.HS300.iloc[0],label='沪深300',color='#333333',lw=1.8)
 for name in ['baseline','research']:
  s=navw[f'{name}_cost10']; ax.plot(x,s/s.iloc[0],label=LABELS[name]+'（单边10bp）',lw=1.8)
 ax.set_title('多因子组合净值对比（2014-03—2023，单边成本10bp）'); ax.set_xlabel('日期'); ax.set_ylabel('净值'); ax.grid(alpha=.2,ls='--'); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT/'net_value_comparison.png',dpi=180,bbox_inches='tight'); plt.close(fig)
 # drawdown
 fig,ax=plt.subplots(figsize=(11,4.5))
 for name,col in [('HS300','#333333'),('baseline','#3A6EA5'),('research','#C4473A')]:
  k='HS300' if name=='HS300' else f'{name}_cost10'; s=navw[k]/navw[k].iloc[0]; ax.plot(x,s/s.cummax()-1,label=('沪深300' if name=='HS300' else LABELS[name]+'（10bp）'),color=col)
 ax.set_title('组合回撤对比'); ax.set_ylabel('回撤'); ax.grid(alpha=.2,ls='--'); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT/'drawdown_comparison.png',dpi=180,bbox_inches='tight'); plt.close(fig)
 # excess vs baseline
 fig,ax=plt.subplots(figsize=(10,4.4)); b=navw['baseline_cost10']; r=navw['research_cost10']; rel=r/b; ax.plot(x,rel,label='研究模型/基准模型',color='#C4473A'); ax.axhline(1,color='black',lw=.7); ax.set_title('研究模型相对Size+BP基准的相对净值'); ax.set_ylabel('相对净值'); ax.grid(alpha=.2,ls='--'); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT/'relative_nav.png',dpi=180,bbox_inches='tight'); plt.close(fig)
 # weights chart full 0bp
 w0=w[w.cost_bps==0]; fig,ax=plt.subplots(figsize=(9,4.2)); short={'baseline':'基准模型','research':'40/40/20','equal':'等权模型','lowcmc':'低CMC10%','highcmc':'高CMC40%'}; ax.bar(range(len(w0)),w0.ann_return*100,color='#3A6EA5'); ax.set_xticks(range(len(w0))); ax.set_xticklabels([short[x] for x in w0.model]); ax.set_title('不同权重的年化收益（未计交易成本）'); ax.set_ylabel('年化收益（%）'); ax.grid(axis='y',alpha=.2,ls='--'); fig.tight_layout(); fig.savefig(OUT/'weight_sensitivity.png',dpi=180,bbox_inches='tight'); plt.close(fig)
 # cost chart
 fig,ax=plt.subplots(figsize=(8,4.2)); cdf=metrics[(metrics.period==PERIODS[0][0])&(metrics.model.isin(['baseline','research']))]; pv=cdf.pivot(index='cost_bps',columns='model',values='ann_return')*100; ax.plot(pv.index,pv['baseline'],marker='o',label=LABELS['baseline']); ax.plot(pv.index,pv['research'],marker='o',label=LABELS['research']); ax.set_xlabel('单边交易成本（bp）'); ax.set_ylabel('年化收益（%）'); ax.set_title('交易成本敏感性'); ax.grid(alpha=.2,ls='--'); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT/'cost_sensitivity.png',dpi=180,bbox_inches='tight'); plt.close(fig)
 # console summary
 mainm=metrics[(metrics.period==PERIODS[0][0])]; ex=excess[(excess.period==PERIODS[0][0])]
 print('metrics\n',mainm[mainm.cost_bps.isin([0,10,20])].to_string(index=False)); print('\nincrement\n',ex.to_string(index=False)); print('\nturnover\n',pd.DataFrame(tr).to_string(index=False)); print('\nweights\n',w0.to_string(index=False)); print('DONE',OUT)
if __name__=='__main__': main()
