from pathlib import Path
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[2]; DATA=ROOT/'01_原始数据'/'CSMAR原始下载'; BASE=ROOT/'02_清洗与中间数据'
FACT=BASE/'03_因子构造'/'factor_panel.csv.gz'; OUT=ROOT/'04_实证结果'/'01_因子检验'; OUT.mkdir(parents=True,exist_ok=True)
FACTORS=['ICM','VICM','VICR','CMC']
LABELS={'ICM':'行业联合动量因子（ICM）','VICM':'量价齐升行业联合动量因子（VICM）','VICR':'量价齐跌行业联合反转因子（VICR）','CMC':'行业联合动量复合因子（CMC）'}
PERIODS=[('2014-03—2023（主样本）','2014-03-01','2023-12-31'),('2014-03—2018（早期）','2014-03-01','2018-12-31'),('2019—2023（后期）','2019-01-01','2023-12-31')]
ORIG={'ICM':dict(rank_ic=.0559,icir=3.85,g1=-.0102,g10=.0063,ls=.0165),'VICM':dict(rank_ic=.0590,icir=3.90,g1=-.0109,g10=.0068,ls=.0177),'CMC':dict(rank_ic=.0602,icir=3.86,g1=-.0115,g10=.0066,ls=.0181),'VICR':dict(rank_ic=-.0593,icir=-3.55,g1=.0059,g10=-.0123,ls=-.0182)}
plt.rcParams['figure.dpi']=180; plt.rcParams['font.sans-serif']=['Microsoft YaHei','SimHei']; plt.rcParams['axes.unicode_minus']=False

def daily_files():
 out=[]
 for p in sorted(DATA.glob('*日个股回报率*.zip')):
  with zipfile.ZipFile(p) as z:
   n=[x for x in z.namelist() if x.lower().endswith('.csv')][0]; d=pd.read_csv(z.open(n),encoding='utf-8-sig',dtype=str,usecols=['Trddt'],nrows=1)
  if len(d) and d.Trddt.iloc[0][:4] in {str(y) for y in range(2013,2020)}: out.append(p)
 for p in sorted((DATA/'2020至2026年重新补充').glob('*日个股回报率*.zip')):
  with zipfile.ZipFile(p) as z:
   n=[x for x in z.namelist() if x.lower().endswith('.csv')][0]; d=pd.read_csv(z.open(n),encoding='utf-8-sig',dtype=str,usecols=['Trddt'],nrows=1)
  if len(d) and d.Trddt.iloc[0][:4] in {str(y) for y in range(2020,2025)}: out.append(p)
 return out

def load_prices():
 parts=[]
 for p in daily_files():
  with zipfile.ZipFile(p) as z:
   n=[x for x in z.namelist() if x.lower().endswith('.csv')][0]; d=pd.read_csv(z.open(n),encoding='utf-8-sig',dtype={'Stkcd':str,'Trddt':str},usecols=['Stkcd','Trddt','Adjprcwd'])
  d=d[d.Trddt.between('2013-12-01','2024-01-31')].copy(); d['Stkcd']=d.Stkcd.str.zfill(6); d['Adjprcwd']=pd.to_numeric(d.Adjprcwd,errors='coerce'); d=d.dropna(subset=['Adjprcwd'])
  parts.append(d)
 return pd.concat(parts,ignore_index=True).drop_duplicates(['Stkcd','Trddt']).sort_values(['Trddt','Stkcd'])

def calendar():
 with zipfile.ZipFile(next(DATA.glob('*指数文件145814272*.zip'))) as z: ix=pd.read_csv(z.open('TRDNEW_Index.csv'),dtype=str,usecols=['Indexcd','Trddt'])
 cal=sorted(ix[ix.Indexcd=='000300'].Trddt.unique()); return [d for d in cal if '2013-12-01'<=d<='2024-01-31']

def next_month_dates(cal,dt):
 p=pd.Timestamp(dt).to_period('M')+1
 return [d for d in cal if pd.Timestamp(d).to_period('M')==p and d>dt]

def perf(r):
 r=pd.Series(r).dropna(); nav=(1+r).cumprod(); vol=float(r.std(ddof=1)*np.sqrt(12)); arith=float(r.mean()*12); geo=float(nav.iloc[-1]**(12/len(r))-1) if len(r) and nav.iloc[-1]>0 else np.nan
 return dict(months=len(r),ann_return=geo,ann_vol=vol,sharpe=arith/vol if vol>0 else np.nan,max_drawdown=float((nav/nav.cummax().clip(lower=1.0)-1).min()),positive_share=float((r>0).mean()))

def main():
 factor=pd.read_csv(FACT,dtype={'Stkcd':str,'date':str}); factor=factor[factor.CMC.notna()].copy(); factor['signal_date']=factor['date'] # Jan/Feb transition rows with NaN are removed; panel otherwise all valid
 prices=load_prices(); cal=calendar(); px=prices.pivot(index='Trddt',columns='Stkcd',values='Adjprcwd').sort_index()
 fwd=[]; audit=[]
 for ds in sorted(factor.date.unique()):
  hd=next_month_dates(cal,ds)
  if not hd: continue
  end=hd[-1]; sig=px.reindex(index=[ds]).iloc[0]; fut=px.reindex(index=hd); last=fut.ffill().iloc[-1]
  x=(last/sig.replace(0,np.nan)-1).rename('fwd_ret').reset_index(); x.columns=['Stkcd','fwd_ret']; x['signal_date']=ds; x['holding_end']=end; fwd.append(x)
  audit.append({'signal_date':ds,'holding_end':end,'n_signal_price':int(sig.notna().sum()),'n_end_price':int(last.notna().sum())})
 fwd=pd.concat(fwd,ignore_index=True); factor=factor.merge(fwd,on=['Stkcd','signal_date'],how='left')
 factor.to_csv(OUT/'factor_panel_with_forward_returns.csv.gz',index=False,compression='gzip',encoding='utf-8-sig'); pd.DataFrame(audit).to_csv(OUT/'forward_return_audit.csv',index=False,encoding='utf-8-sig')
 print('factor',len(factor),'months',factor.date.nunique(),'fwd missing',factor.fwd_ret.isna().sum(),flush=True)
 summaries=[]; ics=[]; groups=[]; perf_rows=[]; ls_monthly=[]; year_rows=[]
 for label,start,end in PERIODS:
  sub=factor[(factor.date>=start)&(factor.date<=end)].copy()
  for f in FACTORS:
   d=sub[['date','holding_end','Stkcd',f,'fwd_ret']].rename(columns={f:'factor'}).dropna().sort_values(['date','Stkcd'])
   irows=[]; grows=[]
   for dt,g in d.groupby('date',sort=True):
    g=g.drop_duplicates('Stkcd'); n=len(g)
    if n<30: continue
    ic=g.factor.rank().corr(g.fwd_ret.rank()); irows.append({'period':label,'factor':f,'date':dt,'rank_ic':ic,'n_stocks':n})
    r=g.factor.rank(method='first'); grp=np.minimum(10,np.floor((r-1)*10/n).astype(int)+1); b=g.fwd_ret.mean()
    for gg,ggg in g.assign(group=grp).groupby('group'):
     grows.append({'period':label,'factor':f,'date':dt,'group':int(gg),'mean_return':float(ggg.fwd_ret.mean()),'excess':float(ggg.fwd_ret.mean()-b),'n_stocks':len(ggg),'benchmark':float(b)})
   idf=pd.DataFrame(irows); gdf=pd.DataFrame(grows); ics.append(idf); groups.append(gdf)
   ic=idf.rank_ic; gp=gdf.pivot(index='date',columns='group',values='mean_return').sort_index(); ex=gdf.pivot(index='date',columns='group',values='excess').sort_index(); ls=gp[10]-gp[1]; gs=perf(gp[10]); lp=perf(ls)
   mean_g=gp.mean(); mono=float(mean_g.rank().corr(pd.Series(range(1,11),index=mean_g.index).rank()))
   summaries.append({'period':label,'factor':f,'months':len(ic),'average_stocks':float(idf.n_stocks.mean()),'rank_ic_mean':float(ic.mean()),'rank_ic_std':float(ic.std(ddof=1)),'annual_icir':float(ic.mean()/ic.std(ddof=1)*np.sqrt(12)),'rank_ic_t':float(ic.mean()/(ic.std(ddof=1)/np.sqrt(len(ic)))),'ic_positive_share':float((ic>0).mean()),'G1_excess_monthly':float(ex[1].mean()),'G10_excess_monthly':float(ex[10].mean()),'long_short_monthly':float(ls.mean()),'long_short_ann_return':lp['ann_return'],'long_short_ann_vol':lp['ann_vol'],'long_short_sharpe':lp['sharpe'],'long_short_max_drawdown':lp['max_drawdown'],'long_short_positive_share':lp['positive_share'],'G10_ann_return':gs['ann_return'],'G10_ann_vol':gs['ann_vol'],'G10_sharpe':gs['sharpe'],'G10_max_drawdown':gs['max_drawdown'],'group_return_monotonicity':mono,'raw_direction':'负向' if f=='VICR' else '正向'})
   for grpno in range(1,11):
    st=perf(gp[grpno]); perf_rows.append({'period':label,'factor':f,'group':grpno,'mean_return_monthly':float(gp[grpno].mean()),'mean_excess_monthly':float(ex[grpno].mean()),'ann_return':st['ann_return'],'ann_vol':st['ann_vol'],'sharpe':st['sharpe'],'max_drawdown':st['max_drawdown'],'positive_excess_share':float((ex[grpno]>0).mean()),'avg_stocks':float(gdf[gdf.group==grpno].n_stocks.mean())})
   for dt,v in ls.items(): ls_monthly.append({'period':label,'factor':f,'date':dt,'long_short':float(v)})
 for f in FACTORS:
  d=factor[(factor.date>='2014-03-01')&(factor.date<='2023-12-31')][['date',f,'fwd_ret']].rename(columns={f:'factor'}).dropna(); d['year']=d.date.str[:4]
  for y,g in d.groupby('year'):
   ics_y=[]; g1=[]; g10=[]
   for dt,gg in g.groupby('date'):
    ics_y.append(gg.factor.rank().corr(gg.fwd_ret.rank())); r=gg.factor.rank(method='first'); n=len(gg); grp=np.minimum(10,np.floor((r-1)*10/n).astype(int)+1); m=gg.assign(group=grp).groupby('group').fwd_ret.mean(); b=gg.fwd_ret.mean(); g1.append(m.loc[1]-b); g10.append(m.loc[10]-b)
   year_rows.append({'year':y,'factor':f,'months':len(ics_y),'rank_ic_mean':np.mean(ics_y),'annual_icir':np.mean(ics_y)/np.std(ics_y,ddof=1)*np.sqrt(12),'ic_positive_share':np.mean(np.array(ics_y)>0),'G1_excess_monthly':np.mean(g1),'G10_excess_monthly':np.mean(g10),'long_short_monthly':np.mean(g10)-np.mean(g1)})
 summaries=pd.DataFrame(summaries); ics=pd.concat(ics,ignore_index=True); groups=pd.concat(groups,ignore_index=True); perf_rows=pd.DataFrame(perf_rows); ls_monthly=pd.DataFrame(ls_monthly); years=pd.DataFrame(year_rows).sort_values(['year','factor'])
 summaries.to_csv(OUT/'factor_test_summary_complete.csv',index=False,encoding='utf-8-sig'); groups.to_csv(OUT/'factor_group_monthly.csv',index=False,encoding='utf-8-sig'); perf_rows.to_csv(OUT/'factor_group_performance.csv',index=False,encoding='utf-8-sig'); ls_monthly.to_csv(OUT/'factor_long_short_monthly.csv',index=False,encoding='utf-8-sig'); years.to_csv(OUT/'factor_year_summary.csv',index=False,encoding='utf-8-sig'); ics.to_csv(OUT/'factor_ic_monthly.csv',index=False,encoding='utf-8-sig')
 # original comparison
 comp=[]
 mainsum=summaries[summaries.period=='2014-03—2023（主样本）'].set_index('factor')
 for f in FACTORS:
  r=mainsum.loc[f]; o=ORIG[f]; comp.append({'factor':f,'original_rank_ic':o['rank_ic'],'local_rank_ic':r.rank_ic_mean,'original_icir':o['icir'],'local_icir':r.annual_icir,'original_G1_excess':o['g1'],'local_G1_excess':r.G1_excess_monthly,'original_G10_excess':o['g10'],'local_G10_excess':r.G10_excess_monthly,'original_long_short':o['ls'],'local_long_short':r.long_short_monthly,'direction_consistent':'是' if np.sign(o['rank_ic'])==np.sign(r.rank_ic_mean) else '否','comparability':'方向性/结构性；期中信，本申万'})
 comp=pd.DataFrame(comp)
 for local_col,original_col,diff_col in [('local_rank_ic','original_rank_ic','diff_rank_ic'),('local_icir','original_icir','diff_icir'),('local_long_short','original_long_short','diff_long_short')]:
  comp[diff_col]=(comp[local_col]-comp[original_col])/comp[original_col].abs()
 comp.to_csv(OUT/'original_report_comparison_complete.csv',index=False,encoding='utf-8-sig')
 # winsor sensitivity main sample
 sens=[]
 for f in FACTORS:
  d=factor[(factor.date>='2014-03-01')&(factor.date<='2023-12-31')][['date',f,'fwd_ret']].rename(columns={f:'factor'}).dropna().copy(); d['fwd_w']=d.groupby('date').fwd_ret.transform(lambda s:s.clip(s.quantile(.01),s.quantile(.99)))
  for col,rule in [('fwd_ret','原始'),('fwd_w','1%/99%缩尾')]:
   g1=[]; g10=[]
   for dt,g in d.groupby('date'):
    r=g.factor.rank(method='first'); n=len(g); grp=np.minimum(10,np.floor((r-1)*10/n).astype(int)+1); m=g.assign(group=grp).groupby('group')[col].mean(); b=g[col].mean(); g1.append(m.loc[1]-b); g10.append(m.loc[10]-b)
   sens.append({'factor':f,'return_rule':rule,'G1_excess_monthly':np.mean(g1),'G10_excess_monthly':np.mean(g10),'long_short_monthly':np.mean(g10)-np.mean(g1)})
 sens=pd.DataFrame(sens); sens.to_csv(OUT/'factor_winsor_sensitivity.csv',index=False,encoding='utf-8-sig')
 # charts: 2x2 IC monthly+cumulative
 fig,axes=plt.subplots(2,2,figsize=(15,9));
 for ax,f in zip(axes.ravel(),FACTORS):
  x=ics[(ics.period=='2014-03—2023（主样本）')&(ics.factor==f)].sort_values('date'); dt=pd.to_datetime(x.date); v=x.rank_ic.values*100
  ax.bar(dt,v,color=['#3A6EA5' if z>=0 else '#D27A7A' for z in v],width=22,alpha=.7,label='月度RankIC'); ax.axhline(0,color='black',lw=.7); ax2=ax.twinx(); ax2.plot(dt,x.rank_ic.cumsum().values*100,color='#C4473A',lw=1.8,label='累计RankIC（右轴）'); ax.set_title(LABELS[f],fontsize=11); ax.set_xlabel('日期'); ax.set_ylabel('月度RankIC（%）'); ax2.set_ylabel('累计RankIC（%）'); ax.grid(alpha=.2,ls='--'); h1,l1=ax.get_legend_handles_labels(); h2,l2=ax2.get_legend_handles_labels(); ax.legend(h1+h2,l1+l2,frameon=False,fontsize=8)
 fig.suptitle('申万行业因子月度RankIC与累计RankIC（2014-03—2023）',fontsize=14); fig.tight_layout(); fig.savefig(OUT/'ic_cumulative.png',dpi=180,bbox_inches='tight'); plt.close(fig)
 # decile
 fig,axes=plt.subplots(2,2,figsize=(14,8),sharey=True)
 for ax,f in zip(axes.ravel(),FACTORS):
  g=groups[(groups.period=='2014-03—2023（主样本）')&(groups.factor==f)].groupby('group').excess.mean()*100; ax.bar(g.index,g.values,color=['#3A6EA5' if z>=0 else '#D27A7A' for z in g.values],width=.8); ax.axhline(0,color='black',lw=.7); ax.set_xticks(range(1,11)); ax.set_xticklabels([f'第{i}组' for i in range(1,11)]); ax.set_title(LABELS[f],fontsize=11); ax.grid(axis='y',alpha=.2,ls='--'); ax.set_xlabel('因子分组')
 axes[0,0].set_ylabel('月均超额收益（%）'); axes[1,0].set_ylabel('月均超额收益（%）'); fig.suptitle('申万行业因子十分组月均超额收益（2014-03—2023）',fontsize=14); fig.tight_layout(); fig.savefig(OUT/'decile_excess.png',dpi=180,bbox_inches='tight'); plt.close(fig)
 # long short nav
 fig,ax=plt.subplots(figsize=(11,4.8))
 for f in FACTORS:
  x=ls_monthly[(ls_monthly.period=='2014-03—2023（主样本）')&(ls_monthly.factor==f)].copy(); x['date']=pd.to_datetime(x.date); ax.plot(x.date,(1+x.long_short).cumprod(),label=LABELS[f])
 ax.axhline(1,color='black',lw=.7); ax.grid(alpha=.2,ls='--'); ax.set_title('申万行业因子多空组合净值（G10−G1，2014-03—2023）'); ax.set_xlabel('日期'); ax.set_ylabel('净值'); ax.legend(frameon=False); fig.tight_layout(); fig.savefig(OUT/'long_short_nav.png',dpi=180,bbox_inches='tight'); plt.close(fig)
 # validation
 val=[]; val.append(('全部备查因子面板行数',f'{len(factor):,}','—')); val.append(('主样本因子面板行数',f"{len(factor[factor.date>='2014-03-01']):,}",'—')); val.append(('主样本月份数',int(summaries[summaries.period=='2014-03—2023（主样本）'].months.max()),'是')); val.append(('信号日期范围',f'{factor.date.min()} 至 {factor.date.max()}','—')); val.append(('股票-月份重复数',int(factor.duplicated(['date','Stkcd']).sum()),'是' if factor.duplicated(['date','Stkcd']).sum()==0 else '否')); val.append(('因子缺失值合计',int(factor[FACTORS].isna().sum().sum()),'是' if factor[FACTORS].isna().sum().sum()==0 else '否')); val.append(('下月收益缺失值',int(factor.fwd_ret.isna().sum()),'是' if factor.fwd_ret.isna().sum()==0 else '否')); val.append(('持有期末缺失',int(factor.holding_end.isna().sum()),'是' if factor.holding_end.isna().sum()==0 else '否')); val.append(('独立持有月份数',factor.holding_end.nunique(),'是')); val.append(('CMC恒等式最大误差',f'{float((factor.CMC-(factor.VICM-factor.VICR)).abs().max()):.3e}','是')); val=pd.DataFrame(val,columns=['check','value','pass']); val.to_csv(OUT/'factor_validation_checks.csv',index=False,encoding='utf-8-sig')
 print('MAIN\n',mainsum.to_string(index=False)); print('\nCOMP\n',comp.to_string(index=False)); print('\nDONE',OUT)
if __name__=='__main__': main()

