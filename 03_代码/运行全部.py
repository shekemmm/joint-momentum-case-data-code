"""按顺序运行四个核心步骤，日志保存在项目的说明文档目录下。"""
from pathlib import Path
import os
import subprocess
import sys
import time
import json
import hashlib
from datetime import datetime, timezone, timedelta

ROOT=Path(__file__).resolve().parents[1]
STEPS=[
    '01_数据审计与清洗/01_数据审计与财务PIT.py',
    '02_因子构造/02_申万因子构造.py',
    '03_因子检验/03_因子检验.py',
    '04_多因子回测/04_多因子回测.py',
]

def main():
    stamp=datetime.now(timezone(timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
    logs=ROOT/'05_说明文档'/'运行日志'/stamp
    logs.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env['PYTHONIOENCODING']='utf-8'
    env['MPLCONFIGDIR']=str(ROOT/'05_说明文档'/'运行缓存'/'matplotlib')
    metadata={'run_id':stamp,'status':'running','steps':[],
              'code_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (ROOT/'代码').rglob('*.py')}}
    def save_metadata():
        (logs/'本次运行.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding='utf-8')
    save_metadata()
    for i,rel in enumerate(STEPS,1):
        t=time.monotonic()
        logfile=logs/f'{i:02d}.log'
        print(f'[{i}/4] 开始 {rel}',flush=True)
        with logfile.open('w',encoding='utf-8') as output:
            result=subprocess.run([sys.executable,'-u',str(ROOT/'代码'/rel)],cwd=ROOT,env=env,stdout=output,stderr=subprocess.STDOUT)
        metadata['steps'].append({'script':rel,'returncode':result.returncode,'seconds':round(time.monotonic()-t,2)})
        if result.returncode:
            metadata['status']='failed'
        save_metadata()
        if result.returncode:
            print(logfile.read_text(encoding='utf-8')[-6000:],flush=True)
            raise SystemExit(f'第{i}步失败，退出码{result.returncode}。日志：{logfile}')
        print(f'[{i}/4] 完成，用时 {time.monotonic()-t:.1f} 秒，日志 {logfile.name}',flush=True)
    metadata['status']='completed'
    save_metadata()
    print(f'四步计算全部完成。日志目录为 {logs}',flush=True)

if __name__=='__main__':
    main()
