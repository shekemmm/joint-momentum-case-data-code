from pathlib import Path
import zipfile, json
import pandas as pd
ROOT=Path(__file__).resolve().parents[2]
CLEAN=ROOT/'02_清洗与中间数据'/'01_基础清洗'
def find(pattern: str) -> Path:
    matches = sorted(ROOT.rglob(pattern))
    if not matches:
        raise FileNotFoundError(pattern)
    return matches[0]

def read_csv_zip(path: Path, member: str, **kwargs) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        return pd.read_csv(z.open(member), encoding='utf-8-sig', **kwargs)

def load_financials():
    ann = read_csv_zip(find('*133950231*.zip'), 'IAR_Rept.csv', dtype=str)
    ann['Stkcd'] = ann.Stkcd.str.zfill(6)
    ann['Accper_dt'] = pd.to_datetime(ann.Accper, errors='coerce')
    ann['Annodt_dt'] = pd.to_datetime(ann.Annodt, errors='coerce')
    bs = []
    for pat in ['*193019625*.zip', '*134334691*.zip']:
        p = find(pat)
        with zipfile.ZipFile(p) as z:
            b = pd.read_csv(z.open('FS_Combas.csv'), encoding='utf-8-sig', dtype={'Stkcd': str, 'Accper': str, 'Typrep': str})
        b['Stkcd'] = b.Stkcd.str.zfill(6)
        bs.append(b)
    b = pd.concat(bs, ignore_index=True).drop_duplicates(['Stkcd', 'Accper', 'Typrep'])
    b = b[b.Typrep == 'A'].copy()
    b['Accper_dt'] = pd.to_datetime(b.Accper, errors='coerce')
    b = b[b.Accper_dt.dt.strftime('%m-%d').isin(['03-31', '06-30', '09-30', '12-31'])]
    b['equity'] = pd.to_numeric(b.A003100000, errors='coerce')
    r = b.merge(ann[['Stkcd', 'Accper', 'Annodt_dt']], on=['Stkcd', 'Accper'], how='inner')
    return r.dropna(subset=['Annodt_dt', 'equity']).sort_values(['Stkcd', 'Accper_dt'])

def main():
    CLEAN.mkdir(parents=True,exist_ok=True)
    fin=load_financials()
    if fin.duplicated(['Stkcd','Accper']).any():
        raise ValueError('财务报告与公告日期匹配出现重复，请检查输入数据版本。')
    if (fin.Annodt_dt<fin.Accper_dt).any():
        raise ValueError('发现公告日期早于报告期。')
    fin.to_csv(CLEAN/'财务PIT合并.csv.gz',index=False,compression='gzip',encoding='utf-8-sig')
    sw=ROOT/'01_原始数据'/'Tushare申万2014_2023'
    ind=pd.read_csv(sw/'申万一级行业日行情_2014_2023.csv.gz',dtype={'trade_date':str,'ts_code':str})
    members=pd.read_csv(sw/'申万一级行业历史归属_2014_2023.csv',dtype=str)
    if ind.duplicated(['ts_code','trade_date']).any(): raise ValueError('行业日行情存在重复键。')
    summary={'研究信号主样本':'2014-03至2023-12','单因子收益观察期':'2014-04至2024-01','组合回测收益区间':'2014-04至2023-12','行业口径':'申万一级行业SW2021数据集','财务行数':len(fin),'财务报告期起点':str(fin.Accper_dt.min()),'财务公告日起点':str(fin.Annodt_dt.min()),'行业行情行数':len(ind),'行业历史归属行数':len(members),'说明':'实际股票池覆盖率由第二步因子构造生成；财务按公告日期筛选，不代表已验证所有历史修订版本。'}
    print(json.dumps(summary,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__': main()
