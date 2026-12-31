"""R1: assemble the Roboflow Embryo files (versions 9, 11, 12, 16 as supplied) + Kromp into one reconstruction index.
Labels: Roboflow D5-OK->Good, D3-OK->Fair, D3-NG/D5-NG->Bad (mapping stated in the authors' own response document, not verified).
Kromp: supplementary rule (ICM+TE grade sum 0/1/>=2), NOT the authors' undocumented rule."""
import json,glob,os,re,hashlib,collections,pandas as pd
B=__import__('os').environ.get('BFN_DATA','data').rstrip('/')+'/'; O='outputs/recon/'
rows=[]
for ver,d in (('v9','rf9c'),('v11','rf11'),('v12','rf12'),('v16','rf')):
    for s in ('train','valid','test'):
        f=f'{B}{d}/{s}/_annotations.coco.json'
        if not os.path.exists(f): continue
        j=json.load(open(f)); c={x['id']:x['name'] for x in j['categories']}; lab=collections.defaultdict(set)
        for a in j['annotations']: lab[a['image_id']].add(c[a['category_id']])
        for im in j['images']:
            p=f'{B}{d}/{s}/{im["file_name"]}'; L=lab[im['id']]-{'ok-or-ng'}
            m=re.match(r'(D\d_\d+)_jpg',im['file_name'])
            rows.append(dict(source='roboflow',version=ver,rf_split=s,path=p,fname=im['file_name'],sid=m.group(1) if m else None,rawlabels='|'.join(sorted(L)),sha=hashlib.sha256(open(p,'rb').read()).hexdigest()))
r=pd.DataFrame(rows); print(len(r),'files; missing sid',r.sid.isna().sum(),'; no/multi label',(r.rawlabels.str.count(r'\|')>0).sum(),(r.rawlabels=='').sum())
print(r.rawlabels.value_counts().to_dict())
g=r.groupby('sid').rawlabels.nunique(); print('source ids',r.sid.nunique(),'ids with >1 distinct label string',(g>1).sum())
conf=r.groupby('sid').rawlabels.agg(lambda x:sorted(set(x))); print(conf[g>1].head(10).to_dict())
print('exact duplicate files (same sha):',r.duplicated('sha',keep=False).sum(),'in',r[r.duplicated('sha',keep=False)].sha.nunique(),'groups; across versions:',r.groupby('sha').version.nunique().gt(1).sum())
print(r.groupby('version').sid.nunique().to_dict()); r.to_csv(O+'roboflow_index_all_files.csv',index=False)
