from pathlib import Path
import zipfile
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
DATA=ROOT/'01_原始数据'/'CSMAR原始下载'
SW=ROOT/'01_原始数据'/'Tushare申万2014_2023'
BASE=ROOT/'02_清洗与中间数据'
PREP=BASE/'02_申万数据准备'; OUT=BASE/'03_因子构造'
PREP.mkdir(parents=True,exist_ok=True); OUT.mkdir(parents=True,exist_ok=True)
START='2013-12-01'; END='2024-01-31'
MONTH_START='2014-01'; MONTH_END='2023-12'
W5=2**(-np.arange(5)/4); W15=2**(-np.arange(15)/14)

def daily_files():
    out=[]
    for p in sorted(DATA.glob('*日个股回报率*.zip')):
        with zipfile.ZipFile(p) as z:
            n=[x for x in z.namelist() if x.lower().endswith('.csv')][0]
            d=pd.read_csv(z.open(n),encoding='utf-8-sig',dtype=str,usecols=['Trddt'],nrows=1)
        if len(d) and (d.Trddt.iloc[0][:4] in {str(y) for y in range(2013,2024)}): out.append(p)
    for p in sorted((DATA/'2020至2026年重新补充').glob('*日个股回报率*.zip')):
        with zipfile.ZipFile(p) as z:
            n=[x for x in z.namelist() if x.lower().endswith('.csv')][0]
            d=pd.read_csv(z.open(n),encoding='utf-8-sig',dtype=str,usecols=['Trddt'],nrows=1)
        if len(d) and d.Trddt.iloc[0][:4] in {str(y) for y in range(2020,2025)}: out.append(p)
    return out

def load_daily():
    parts=[]
    for p in daily_files():
        with zipfile.ZipFile(p) as z:
            n=[x for x in z.namelist() if x.lower().endswith('.csv')][0]
            d=pd.read_csv(z.open(n),encoding='utf-8-sig',dtype={'Stkcd':str,'Trddt':str},usecols=['Stkcd','Trddt','Markettype','Trdsta','Dretwd','Dnshrtrd','Adjprcwd','Dsmvtll'])
        d['Stkcd']=d.Stkcd.str.zfill(6)
        d=d[d.Trddt.between(START,END)].copy()
        for c in ['Markettype','Trdsta','Dretwd','Dnshrtrd','Adjprcwd','Dsmvtll']: d[c]=pd.to_numeric(d[c],errors='coerce')
        d=d[d.Markettype.isin({1,4,16,32,64})]
        parts.append(d)
        print('daily',p.name,len(d),flush=True)
    return pd.concat(parts,ignore_index=True).drop_duplicates(['Stkcd','Trddt']).sort_values(['Trddt','Stkcd'])

def calendar():
    with zipfile.ZipFile(next(DATA.glob('*指数文件145814272*.zip'))) as z:
        ix=pd.read_csv(z.open('TRDNEW_Index.csv'),dtype=str,usecols=['Indexcd','Trddt'])
    cal=sorted(ix[ix.Indexcd=='000300'].Trddt.unique())
    return [x for x in cal if START<=x<=END]

def load_meta():
    with zipfile.ZipFile(next(DATA.glob('*公司文件144555203*.zip'))) as z:
        co=pd.read_csv(z.open('TRDNEW_Co.csv'),encoding='utf-8-sig',dtype=str)
    co['Stkcd']=co.Stkcd.str.zfill(6); co['Listdt']=pd.to_datetime(co.Listdt,errors='coerce'); co['DelistedDate']=pd.to_datetime(co.DelistedDate,errors='coerce')
    with zipfile.ZipFile(next(DATA.glob('*特殊处理变动文件145302158*.zip'))) as z:
        st=pd.read_csv(z.open('SPT_Trdchg.csv'),encoding='utf-8-sig',dtype=str)
    st['Stkcd']=st.Stkcd.str.zfill(6); st['Execudt']=pd.to_datetime(st.Execudt,errors='coerce')
    return co,st

def main():
    print('loading daily...',flush=True)
    daily=load_daily(); cal=calendar(); cal_dt=pd.to_datetime(cal)
    cal_s=pd.Series(cal_dt); month_ends=sorted(cal_s.groupby(cal_s.dt.to_period('M')).max().tolist()); month_ends=[d for d in month_ends if pd.Period(MONTH_START,'M')<=d.to_period('M')<=pd.Period(MONTH_END,'M')]
    ret=daily.pivot(index='Trddt',columns='Stkcd',values='Dretwd').sort_index()
    vol=daily.pivot(index='Trddt',columns='Stkcd',values='Dnshrtrd').sort_index()
    ret=ret.reindex(cal); vol=vol.reindex(cal)
    traded=(vol>0)&ret.notna()
    ret=ret.fillna(0.0); vol=vol.fillna(0.0)
    company,st=load_meta(); list_map=company.set_index('Stkcd').Listdt; delist_map=company.set_index('Stkcd').DelistedDate
    # 申万历史归属
    mem=pd.read_csv(SW/'申万一级行业历史归属_2014_2023.csv',dtype={'index_code':str,'con_code':str,'l1_code':str})
    mem['Stkcd']=mem.con_code.str[:6].str.zfill(6); mem['in_dt']=pd.to_datetime(mem.in_date,format='%Y%m%d',errors='coerce'); mem['out_dt']=pd.to_datetime(mem.out_date,format='%Y%m%d',errors='coerce')
    cls=pd.read_csv(SW/'申万一级行业分类_SW2021.csv',dtype=str); name_map=cls.set_index('index_code').industry_name.to_dict()
    # 申万行业日收益
    ind=pd.read_csv(SW/'申万一级行业日行情_2014_2023.csv.gz',dtype={'ts_code':str,'trade_date':str})
    ind['date']=pd.to_datetime(ind.trade_date,format='%Y%m%d',errors='coerce'); ind['r']=pd.to_numeric(ind['pct_change'],errors='coerce')/100
    indret=ind.pivot_table(index='date',columns='ts_code',values='r',aggfunc='last').sort_index(); indret.index=indret.index.strftime('%Y-%m-%d')
    print('daily rows',len(daily),'calendar',len(cal),'months',len(month_ends),'ind rows',len(ind),flush=True)

    pool_parts=[]; factor_parts=[]; coverage=[]; manual=[]
    for n,dt in enumerate(month_ends,1):
        ds=dt.strftime('%Y-%m-%d'); k=cal.index(ds); window=cal[max(0,k-19):k+1]
        if len(window)!=20: continue
        snap=daily[daily.Trddt==ds].set_index('Stkcd').sort_index()
        if snap.empty: continue
        recent=set(st[(st.Execudt<=dt)&(st.Execudt>dt-pd.DateOffset(months=3))].Stkcd)
        listed=set(list_map[list_map<=dt-pd.DateOffset(months=6)].index)
        base=snap[(~snap.Trdsta.isin([2,3,5,6]))&(snap.Adjprcwd>0)].copy(); base=base[base.index.isin(listed)&~base.index.isin(recent)]; delisted_base=delist_map.reindex(base.index); base=base[delisted_base.isna()|delisted_base.gt(dt)]
        codes=list(base.index)
        active=mem[(mem.in_dt<=dt)&(mem.out_dt.isna()|(mem.out_dt>dt))].sort_values('in_dt').drop_duplicates('Stkcd',keep='last').set_index('Stkcd')
        ind_code=active.l1_code.reindex(codes); ind_name=ind_code.map(name_map)
        rwin=ret.reindex(index=window,columns=codes).fillna(0.0); vwin=vol.reindex(index=window,columns=codes).fillna(0.0)
        valid=traded.reindex(index=window,columns=codes).fillna(False).sum(axis=0); susp=20-valid
        ready=ind_code.notna()&(susp<=5)
        indmat=indret.reindex(index=window,columns=ind_code.values).values.T
        bad_ind=np.isnan(indmat).any(axis=1)
        factors=pd.DataFrame(np.nan,index=range(len(codes)),columns=['ICM','VICM','VICR','CMC'])
        if len(codes):
            score_r=rwin.values.T; score_vp=(rwin.values*vwin.values).T
            top5=np.argsort(-score_r,axis=1,kind='stable')[:,:5]
            top5v=np.argsort(-score_vp,axis=1,kind='stable')[:,:5]
            bot15=np.argsort(score_vp,axis=1,kind='stable')[:,:15]
            icm=(np.take_along_axis(indmat,top5,axis=1)*W5).sum(axis=1)
            vicm=(np.take_along_axis(indmat,top5v,axis=1)*W5).sum(axis=1)
            vicr=(np.take_along_axis(indmat,bot15,axis=1)*W15).sum(axis=1)
            factors['ICM']=np.where(bad_ind,np.nan,icm); factors['VICM']=np.where(bad_ind,np.nan,vicm); factors['VICR']=np.where(bad_ind,np.nan,vicr); factors['CMC']=factors.VICM-factors.VICR
        f=pd.DataFrame({'date':ds,'Stkcd':codes,'industry_code':ind_code.values,'industry_name':ind_name.values,'ICM':factors.ICM.values,'VICM':factors.VICM.values,'VICR':factors.VICR.values,'CMC':factors.CMC.values,'n_valid_days':valid.values,'n_suspended_days':susp.values,'factor_window_ready':ready.values})
        f=f[f.factor_window_ready].copy(); factor_parts.append(f)
        p=base[['Dsmvtll']].copy(); p.index.name='Stkcd'; p['date']=ds; p['industry_code']=ind_code; p['industry_name']=ind_name; p['factor_window_ready']=ready; p['n_valid_days']=valid; p['n_suspended_days']=susp; pool_parts.append(p)
        computed_n=int(f.CMC.notna().sum()); ready_n=int(ready.sum()); coverage.append({'date':ds,'all_stocks':len(codes),'industry_matched':int(ind_code.notna().sum()),'factor_ready':ready_n,'computed':computed_n,'factor_ready_over_all':ready_n/len(codes) if len(codes) else np.nan,'computed_over_all':computed_n/len(codes) if len(codes) else np.nan,'computed_within_ready':computed_n/ready_n if ready_n else np.nan})
        if '000001' in codes and ds=='2023-12-29':
            j=codes.index('000001'); ix=indret.reindex(index=window,columns=[ind_code.iloc[j]]).iloc[:,0].values
            for rank_i,day_i in enumerate(top5v[j],1): manual.append({'kind':'VICM_top5','rank':rank_i,'date':window[day_i],'stock_return':score_r[j,day_i],'score_return_volume':score_vp[j,day_i],'industry_return':ix[day_i],'weight':W5[rank_i-1],'contribution':W5[rank_i-1]*ix[day_i]})
            for rank_i,day_i in enumerate(bot15[j],1): manual.append({'kind':'VICR_bottom15','rank':rank_i,'date':window[day_i],'stock_return':score_r[j,day_i],'score_return_volume':score_vp[j,day_i],'industry_return':ix[day_i],'weight':W15[rank_i-1],'contribution':W15[rank_i-1]*ix[day_i]})
        if n%12==0: print('month',n,ds,'pool',len(f),flush=True)
    panel=pd.concat(factor_parts,ignore_index=True); pool=pd.concat(pool_parts,ignore_index=False).reset_index(); cov=pd.DataFrame(coverage)
    panel.to_csv(OUT/'factor_panel.csv.gz',index=False,compression='gzip',encoding='utf-8-sig'); pool.to_csv(PREP/'monthly_stock_pool_sw.csv.gz',index=False,compression='gzip',encoding='utf-8-sig'); cov.to_csv(OUT/'factor_monthly_coverage.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(manual).to_csv(OUT/'manual_validation_000001_2023-12-29.csv',index=False,encoding='utf-8-sig')
    cm=panel[['ICM','VICM','VICR','CMC']].corr(); cm.to_csv(OUT/'factor_correlation.csv',encoding='utf-8-sig')
    cmc_err=float((panel.CMC-(panel.VICM-panel.VICR)).abs().max())
    print('coverage_all',cov.computed_over_all.mean(),'panel',len(panel),'dates',panel.date.nunique(),'err',cmc_err); print('corr\n',cm.to_string()); print('OUT',OUT)
if __name__=='__main__': main()

