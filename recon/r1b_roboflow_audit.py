"""R1b: composition and duplication audit of the supplied Roboflow Embryo files (versions 9, 11, 12, 16)."""
import pandas as pd, json
P='outputs/recon/'
r=pd.read_csv(P+'roboflow_index_all_files.csv'); u=r.drop_duplicates('sha')
lab=lambda x: x.map({'D5-OK':'Good','D3-OK':'Fair','D3-NG':'Bad','D5-NG':'Bad'})
out={}
out['files_supplied']=len(r); out['files_per_version']=r.groupby('version').size().to_dict()
out['source_embryos']=int(r.sid.nunique()); out['byte_unique_files']=len(u)
out['byte_unique_files_v9_v11_v12']=int(r[r.version.isin(['v9','v11','v12'])].drop_duplicates('sha').shape[0])
out['variants_per_source_embryo']=u.groupby('sid').size().describe().round(2).to_dict()
out['raw_label_files_unique']=u.rawlabels.value_counts().to_dict(); out['raw_label_source_embryos']=u.drop_duplicates('sid').rawlabels.value_counts().to_dict()
out['mapped_class_files_unique']=lab(u.rawlabels).value_counts().to_dict(); out['mapped_class_source_embryos']=lab(u.drop_duplicates('sid').rawlabels).value_counts().to_dict()
out['source_embryos_with_conflicting_labels']=int((r.groupby('sid').rawlabels.nunique()>1).sum())
out['files_sharing_bytes_across_versions']=int(r.groupby('sha').version.nunique().gt(1).sum())
out['roboflow_own_split_leak']={v:int(r[(r.version==v)].groupby('sid').rf_split.nunique().gt(1).sum()) for v in ['v9','v11','v12','v16']}
# source embryos appearing in different Roboflow train/valid splits of the same or of different versions
sp=r.groupby('sid').apply(lambda g:set(zip(g.version,g.rf_split))); out['embryos_in_train_of_one_version_and_valid_of_another']=int(sum(1 for s in sp if any(x[1]=='train' for x in s) and any(x[1]=='valid' for x in s)))
json.dump(out,open(P+'roboflow_audit.json','w'),indent=1,default=str); print(json.dumps(out,indent=1,default=str))
