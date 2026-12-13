"""Raw-audio Mission 2 deployment: W2V-BERT + verified 660Hz-rich head."""
from __future__ import annotations
import argparse, csv, hashlib, json, os, resource, subprocess, tempfile, time, traceback, wave, zipfile
from types import SimpleNamespace
from pathlib import Path
import numpy as np
import torch
from scipy.signal import resample_poly

THRESHOLD=0.5; ROWS=111947; CALLS=3640; W2V_BATCH=8; RICH_BATCH=16
BASE_VARIANT='M2_W2V_PLUS_660HZ_RICH_ENSEMBLE_V1'
DURATION_VARIANT='M2_W2V_PLUS_660HZ_RICH_DURATION_GATE_V1'
def duration_gate_manifest():
    return {'enabled':True,'cutoff_ms':1000,'short_weights':{'w2v':0.5,'rich_660hz':0.5},'long_route':'w2v_only','comparison':'endAt-startAt <= cutoff_ms','source':'internal-valid duration gate candidate; no validation fit'}

def now(): return time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
def atomic(path, obj):
    if path is None: return
    path.parent.mkdir(parents=True, exist_ok=True); tmp=path.with_name('.'+path.name+'.partial')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n'); os.replace(tmp,path)
def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def status(path, phase, completed, total, started, state='running', **extra):
    snap={'schema_version':2,'status':state,'phase':phase,'step':completed,'completed':completed,'total':total,
          'elapsed_seconds':time.monotonic()-started,'updated_at_utc':now(),'pid':os.getpid(),
          'resources':{'rss_mib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.0},**extra}
    try: snap['resources']['gpu']=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True,timeout=3).strip().splitlines()
    except Exception: pass
    atomic(path,snap)
def log(path,event,**kw):
    if path:
        with path.open('a') as f: f.write(json.dumps({'event':event,'at_utc':now(),**kw})+'\n'); f.flush()
def rows_from_labels(label_dir,audio_dir,limit=None):
    from model_backend import Row
    labels=sorted(label_dir.glob('*.json'))
    if len(labels)!=CALLS: raise ValueError(f'calls {len(labels)} != {CALLS}')
    out=[]
    for lp in labels:
        ap=audio_dir/(lp.stem+'.wav')
        if not ap.is_file(): raise FileNotFoundError(ap)
        data=json.loads(lp.read_text())
        for u in data.get('utterances',[]):
            s,e=u['startAt'],u['endAt']
            if not isinstance(s,int) or not isinstance(e,int) or s<0 or e<=s: raise ValueError('bad span')
            out.append(Row(lp.stem,str(ap),s,e,0))
            if limit is not None and len(out)>=limit: return out[:limit]
    if limit is None and len(out)!=ROWS: raise ValueError(f'rows {len(out)} != {ROWS}')
    return out
def rich_rows(rows): return [(Path(r.audio_path).name,r.start_ms,r.end_ms) for r in rows]
def read_audio8(path):
    with wave.open(path,'rb') as h:
        if (h.getnchannels(),h.getsampwidth(),h.getframerate(),h.getcomptype())!=(1,2,8000,'NONE'): raise ValueError('audio format')
        x=np.frombuffer(h.readframes(h.getnframes()),dtype='<i2').copy()
    return x
def w2v_wave(row,cache):
    x=cache.get(row.audio_path)
    s=max(0,round(row.start_ms*8000/1000)); e=min(x.size,round(row.end_ms*8000/1000)); x=x[s:e].astype(np.float32)
    x=resample_poly(x,2,1).astype(np.float32,copy=False)
    lo=4000; hi=96000
    if x.size>hi:
        off=(x.size-hi)//2; x=x[off:off+hi]
    elif x.size<lo:
        d=lo-x.size; x=np.pad(x,(d//2,d-d//2))
    return np.ascontiguousarray(x)
def duration_route_canary():
    pw=np.asarray([0.2,0.2,0.2],dtype=np.float64); pr=np.asarray([0.8,0.8,0.8],dtype=np.float64)
    duration=np.asarray([999,1000,1001],dtype=np.int64)
    p=np.where(duration<=1000,(pw+pr)*0.5,pw)
    if not np.allclose(p,np.asarray([0.5,0.5,0.2])) or not np.array_equal((p>=0.5).astype(np.uint8),np.asarray([1,1,0],dtype=np.uint8)):
        raise RuntimeError('duration route canary failed')
    rows=[SimpleNamespace(start_ms=0,end_ms=999),SimpleNamespace(start_ms=0,end_ms=1000),SimpleNamespace(start_ms=0,end_ms=1001)]
    routed,count=apply_route(pw,pr,rows,{'deployment_variant':DURATION_VARIANT,'duration_gate':duration_gate_manifest()})
    if not np.allclose(routed,np.asarray([0.5,0.5,0.2])) or count!=2: raise RuntimeError('duration manifest canary failed')
def apply_route(p_w2v,p_rich,rows,manifest):
    variant=manifest.get('deployment_variant')
    if variant==BASE_VARIANT:
        return (p_w2v+p_rich)*0.5, None
    if variant!=DURATION_VARIANT:
        raise ValueError('unsupported deployment variant')
    route=manifest.get('duration_gate')
    if route!=duration_gate_manifest():
        raise ValueError('duration gate manifest contract')
    duration=np.asarray([r.end_ms-r.start_ms for r in rows],dtype=np.int64)
    if (duration<=0).any(): raise ValueError('invalid duration')
    short=duration<=route['cutoff_ms']
    p=np.where(short,0.5*p_w2v+0.5*p_rich,p_w2v)
    return p,int(short.sum())
def extract_root(zip_path):
    td=tempfile.TemporaryDirectory(prefix='m2_ensemble_'); root=Path(td.name)
    with zipfile.ZipFile(zip_path) as z:
        m=json.loads(z.read('manifest.json'))
        if m.get('deployment_variant') not in (BASE_VARIANT,DURATION_VARIANT): raise ValueError('variant')
        if m.get('deployment_variant')==DURATION_VARIANT and m.get('duration_gate')!=duration_gate_manifest(): raise ValueError('duration gate manifest contract')
        for n,h in m['payload_sha256'].items():
            b=z.read(n)
            if sha_bytes(b)!=h: raise ValueError('payload sha '+n)
            q=root/n; q.parent.mkdir(parents=True,exist_ok=True); q.write_bytes(b)
        (root/'manifest.json').write_bytes(z.read('manifest.json'))
    return td,m,root
def run(a):
    if not torch.cuda.is_available() or a.device!='cuda': raise RuntimeError('CUDA required')
    if a.batch_size!=RICH_BATCH: raise ValueError('deployment batch must be 16')
    if a.probabilities_out is None: raise ValueError('--probabilities_out is required')
    for path in (a.output,a.probabilities_out,a.status_out,a.terminal_status_out,a.run_log,a.pid_out):
        if path is not None and path.exists(): raise FileExistsError(path)
    if a.pid_out is not None:
        a.pid_out.parent.mkdir(parents=True,exist_ok=True); a.pid_out.write_text(str(os.getpid())+'\n')
    started=time.monotonic(); status(a.status_out,'preflight',0,ROWS,started); log(a.run_log,'start',pid=os.getpid())
    td,m,root=extract_root(a.ckpt_path); os.sys.path.insert(0,str(root))
    try:
        if m.get('deployment_variant')==DURATION_VARIANT: duration_route_canary()
        from transformers import AutoFeatureExtractor, WavLMModel
        from model_backend import AudioCache, FreshModel, _batch_rows, _bucket_batches
        from w2v_model import W2VBertForRoleClassification
        import lightgbm as lgb
        from m2_660hz_features import auxiliary_features, run_canary, span_bounds
        rows=rows_from_labels(a.label_dir,a.audio_dir,a.max_segments); total=len(rows); keys=rich_rows(rows)
        p_w2v=np.full(total,np.nan,dtype=np.float64); wcache={}; w2v_seen=[]
        log(a.run_log,'w2v_start',batch_size=W2V_BATCH,rows=total)
        wmodel=W2VBertForRoleClassification.from_pretrained(root/'model'/'w2v',local_files_only=True).to('cuda').eval()
        wproc=AutoFeatureExtractor.from_pretrained(root/'model'/'w2v',local_files_only=True)
        with torch.inference_mode():
            for n in range(0,total,W2V_BATCH):
                batch=rows[n:n+W2V_BATCH]; waves=[]
                w2v_seen.extend(rich_rows(batch))
                for r in batch:
                    if r.audio_path not in wcache: wcache[r.audio_path]=read_audio8(r.audio_path)
                    waves.append(w2v_wave(r,wcache))
                enc=wproc(waves,sampling_rate=16000,padding=True,return_attention_mask=True,return_tensors='pt')
                with torch.autocast(device_type='cuda',dtype=torch.bfloat16):
                    logits=wmodel(input_features=enc['input_features'].cuda(),attention_mask=enc['attention_mask'].cuda()).logits.float()
                p_w2v[n:n+len(batch)]=torch.softmax(logits,dim=1)[:,1].cpu().numpy()
                if n==0 or (n//W2V_BATCH)%25==0 or n+W2V_BATCH>=total: status(a.status_out,'w2v_inference',min(n+W2V_BATCH,total),total,started,rows_per_second=min(n+W2V_BATCH,total)/max(time.monotonic()-started,1e-9)); log(a.run_log,'w2v_heartbeat',completed=min(n+W2V_BATCH,total))
        del wmodel,wproc,wcache; torch.cuda.empty_cache(); log(a.run_log,'w2v_end',rows=total)
        p_rich=np.full(total,np.nan,dtype=np.float64); rich_seen=[]; status(a.status_out,'rich_start',0,total,started)
        model_dir=root/'model'/'base'; backbone=WavLMModel.from_pretrained(model_dir,local_files_only=True); model=FreshModel(backbone)
        payload=torch.load(root/'model'/'joint_checkpoint.pt',map_location='cpu',weights_only=False); model.load_state_dict(payload['state_dict'],strict=True); model.to('cuda').eval()
        proc=AutoFeatureExtractor.from_pretrained(model_dir,local_files_only=True); booster=lgb.Booster(model_file=str(root/'model'/'lightgbm.txt'))
        run_canary(); cache=AudioCache(); batches=_bucket_batches(rows,RICH_BATCH)
        for number,b in enumerate(batches,1):
            rich_seen.extend(b)
            vals,mask,_=_batch_rows(rows,b,cache,proc,'cuda')
            with torch.inference_mode(),torch.autocast(device_type='cuda',dtype=torch.bfloat16): pooled,emb,_,_=model(vals,mask)
            merged=torch.cat((pooled.float(),emb.float()),1).cpu().numpy(); aux=[]
            for i in b:
                r=rows[i]; audio=cache.get(r.audio_path); s,e=span_bounds(r.start_ms,r.end_ms,audio.size); aux.append(auxiliary_features(audio[s:e].astype(np.float32)/32768.0,r.end_ms-r.start_ms))
            p_rich[np.asarray(b)]=booster.predict(np.concatenate((merged,np.asarray(aux,dtype=np.float32)),1))
            if number==1 or number%25==0 or number==len(batches): status(a.status_out,'rich_inference',sum(len(x) for x in batches[:number]),total,started); log(a.run_log,'rich_heartbeat',batch=number,completed=sum(len(x) for x in batches[:number]))
        if w2v_seen!=list(keys) or sorted(rich_seen)!=list(range(total)) or len(set(rich_seen))!=total: raise RuntimeError('branch row-key contract differs')
        if len(p_w2v)!=len(p_rich) or len(p_w2v)!=len(keys) or not np.isfinite(p_w2v).all() or not np.isfinite(p_rich).all(): raise RuntimeError('branch probability coverage differs')
        p,duration_route_rows=apply_route(p_w2v,p_rich,rows,m)
        pred=(p>=THRESHOLD).astype(np.uint8)
        if not np.isfinite(p).all() or not ((p>=0)&(p<=1)).all(): raise RuntimeError('invalid ensemble probabilities')
        a.output.parent.mkdir(parents=True,exist_ok=True); a.probabilities_out.parent.mkdir(parents=True,exist_ok=True)
        np.savez(a.probabilities_out,audio_name=np.asarray([k[0] for k in keys]),start_ms=np.asarray([k[1] for k in keys]),end_ms=np.asarray([k[2] for k in keys]),p_w2v=p_w2v,p_660hz_rich=p_rich,p_ensemble=p)
        with a.output.open('x',newline='') as f:
            w=csv.writer(f); w.writerow(['audio file name','startAt','endAt','speaker'])
            for r,y in zip(rows,pred.tolist(),strict=True): w.writerow([Path(r.audio_path).name,r.start_ms,r.end_ms,int(y)])
        report={'status':'complete','official_score':False,'metric_class':'official_validation_candidate' if total==ROWS else 'development_canary','deployment_variant':m['deployment_variant'],'rows':total,'calls':len(set(r.call_id for r in rows)),'threshold':THRESHOLD,'weights':m['weights'],'branch_batch_sizes':m['branch_batch_sizes'],'duration_gate':m.get('duration_gate'),'duration_route_rows':duration_route_rows,'csv':str(a.output),'probabilities':str(a.probabilities_out),'elapsed_seconds':time.monotonic()-started}
        atomic(a.terminal_status_out,report); status(a.status_out,'complete',ROWS,ROWS,started,state='complete'); log(a.run_log,'complete',rows=ROWS)
        return report
    except BaseException as e:
        atomic(a.terminal_status_out,{'status':'failed','error_type':type(e).__name__,'error':str(e),'traceback':traceback.format_exc()}); status(a.status_out,'failed',0,ROWS,started,state='failed',error=str(e)); log(a.run_log,'failed',error_type=type(e).__name__,error=str(e),traceback=traceback.format_exc()); raise
    finally: td.cleanup()
def main():
    p=argparse.ArgumentParser(); p.add_argument('--audio_dir',type=Path,required=True); p.add_argument('--label_dir',type=Path,required=True); p.add_argument('--ckpt_path',type=Path,required=True); p.add_argument('--output',type=Path,required=True); p.add_argument('--device',default='cuda'); p.add_argument('--batch_size',type=int,default=16); p.add_argument('--threads',type=int,default=2); p.add_argument('--max_segments',type=int); p.add_argument('--probabilities_out',type=Path,required=True); p.add_argument('--status_out',type=Path); p.add_argument('--pid_out',type=Path); p.add_argument('--terminal_status_out',type=Path); p.add_argument('--run_log',type=Path); print(json.dumps(run(p.parse_args()),indent=2))
if __name__=='__main__': main()
