"""Compare frozen baseline and candidate on held-out excerpts (Jieba)."""
from pathlib import Path
import argparse, json, shutil, sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
sys.path.insert(0,str(ROOT/'policy_final_validation'))
import validation as v

def canon(s): return s.replace('\r\n','\n').replace('\r','\n')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline',type=Path,default=ROOT/'validation_runs/baseline')
    p.add_argument('--labels',type=Path,required=True)
    p.add_argument('--out',type=Path,default=ROOT/'validation_runs/test_dictionary_comparison')
    p.add_argument('--dev-info',type=Path,default=ROOT/'validation_runs/dev_dictionary_comparison/evaluation_info.json')
    a=p.parse_args(); b=a.baseline.resolve(); out=a.out.resolve()
    if out.exists() and any(out.iterdir()): raise FileExistsError(f'{out} 已存在，请使用新 --out 目录，保留旧结果。')
    manifest_path=b/'sample_manifest.json'
    m=json.loads(manifest_path.read_text(encoding='utf-8'))
    if m['engine']!='jieba': raise ValueError('基准必须是已冻结的Jieba样本')
    import jieba
    if jieba.__version__!='0.42.1': raise ValueError('需要Jieba 0.42.1')
    if v.digest(v.DICT)!=m['dictionary_sha256']: raise ValueError('原始词典与冻结样本不一致')
    for n,h in m['config_sha256'].items():
        if v.digest(v.PRE.parent/'config'/n)!=h: raise ValueError(f'原始配置与冻结样本不一致: {n}')
    dev=json.loads(a.dev_info.read_text(encoding='utf-8'))
    if dev.get('stage')!='dev' or dev.get('engine')!='jieba' or dev.get('engine_version')!=jieba.__version__: raise ValueError('开发实验记录不匹配')
    for path,key in [(manifest_path,'manifest_sha256'),(v.DICT,'original_dictionary_sha256'),(HERE/'theme_dictionary_v2.tsv','candidate_dictionary_sha256'),(HERE/'domain_terms_v2.txt','candidate_domain_terms_sha256')]:
        if v.digest(path)!=dev.get(key):raise ValueError(f'冻结版本不一致: {path}')
    v.verify_sources()
    sample=[r for r in m['sample'] if r['stage']=='test']; ids=[r['ID'] for r in sample]
    if {r['filename'] for r in sample}&{r['filename'] for r in m['sample'] if r['stage']=='dev'}:raise ValueError('开发与验证政策重叠')
    assert len(ids)==len(set(ids))==70
    labels=v.labels(a.labels,ids); rows={r['ID']:r for r in v.read_csv(a.labels)}
    for r in sample:
        x=rows[r['ID']]
        if (x['文件名']!=r['filename'] or int(x['句段编号'])!=int(r['unit']) or canon(x['原文'])!=canon(r['text'])):raise ValueError(f'原文/编号与冻结样本不一致: {r["ID"]}')
    base_lex=v.read_lex(v.DICT); new_lex=v.read_lex(HERE/'theme_dictionary_v2.tsv')
    t0=v.make_tokenizer(v.PRE); base_preds={r['ID']:v.predicted(t0(r['text'])[0],base_lex) for r in sample}
    for r in sample:
        if base_preds[r['ID']]!=r['pred']:raise ValueError(f'原始预测复现不一致: {r["ID"]}')
    out.mkdir(parents=True,exist_ok=True)
    cfg=out/'revised_preprocessing';cfg.mkdir();shutil.copy2(v.PRE,cfg/'preprocess.py');shutil.copytree(v.PRE.parent/'config',cfg/'config');shutil.copy2(HERE/'domain_terms_v2.txt',cfg/'config/domain_terms.txt');shutil.copy2(HERE/'theme_dictionary_v2.tsv',out/'theme_dictionary_v2.tsv')
    t1=v.make_tokenizer(cfg/'preprocess.py'); metrics=[]; detail=[]
    for name,tok,lex in [('原始词典',t0,base_lex),('修订候选',t1,new_lex)]:
        pp={}
        for r in sample:
            i=r['ID']; tokens=set(tok(r['text'])[0]);hits=[sorted(tokens&lex[t]) for t in v.THEMES];pred=[int(bool(h)) for h in hits];pp[i]=pred;ref=labels[i]
            detail.append(dict(ID=i,方案=name,文件名=r['filename'],原文=r['text'],参考标签=' '.join(k for k,y in zip(v.LABELS,ref) if y),程序标签=' '.join(k for k,y in zip(v.LABELS,pred) if y),误判=' '.join(k for k,y,z in zip(v.LABELS,ref,pred) if not y and z),遗漏=' '.join(k for k,y,z in zip(v.LABELS,ref,pred) if y and not z),命中词=' | '.join(k+':'+','.join(h) for k,h in zip(v.LABELS,hits) if h),模型辅助备注=rows[i]['备注']))
        for mode in ['原始分层样本','按层抽样权重']:
            w=[1 if mode=='原始分层样本' else r['weight'] for r in sample]; f=[]
            for j,t in enumerate(v.THEMES):
                q=v.measures([labels[i][j] for i in ids],[pp[i][j] for i in ids],w);metrics.append(dict(方案=name,口径=mode,主题=t,**q));f.append(q['F1'])
            q=v.measures([x for i in ids for x in labels[i]],[x for i in ids for x in pp[i]],[x for x in w for _ in v.LABELS]);metrics.append(dict(方案=name,口径=mode,主题='Micro',**q));fs=[x for x in f if x is not None];metrics.append(dict(方案=name,口径=mode,主题='Macro',F1=sum(fs)/len(fs) if fs else None))
    v.save_csv(out/'test_metrics.csv',['方案','口径','主题','TP','FP','FN','TN','precision','recall','F1'],metrics)
    v.save_csv(out/'test_errors.csv',['ID','方案','文件名','原文','参考标签','程序标签','误判','遗漏','命中词','模型辅助备注'],detail)
    v.jsonsave(out/'evaluation_info.json',dict(stage='test',dev_evaluation_sha256=v.digest(a.dev_info),sample=70,reference='model-assisted semantic coding; not independent human gold',engine='jieba',engine_version=jieba.__version__,baseline_predictions_verified=70,source_hashes_verified=59,manifest_sha256=v.digest(manifest_path),reference_sha256=v.digest(a.labels),original_dictionary_sha256=v.digest(v.DICT),candidate_dictionary_sha256=v.digest(HERE/'theme_dictionary_v2.tsv'),candidate_domain_terms_sha256=v.digest(HERE/'domain_terms_v2.txt'),limitations='验证样本政策与开发样本不重叠；模型辅助参考标签未经独立人工复核；分层样本未经加权的指标并非抽样框总体估计；词典命中标签不等于全文主题权重的有效性。'))
    for r in metrics:
        if r['口径']=='原始分层样本' and r['主题'] in ['Micro','Macro']:
            print(r['方案'],r['主题'],f"F1={r['F1']:.4f}" if r['F1'] is not None else 'F1=NA',flush=True)
    print('完成：独立保留样本的模型辅助验证。请发送 test_metrics.csv、test_errors.csv、evaluation_info.json。',flush=True)

if __name__=='__main__':main()
