"""Validate and collect the same-host Qwen4 matrix for the TP4 report."""
import hashlib
import gzip
import json
from pathlib import Path
from statistics import median


import argparse
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--results',type=Path,required=True)
parser.add_argument('--workload',type=Path,required=True)
parser.add_argument('--output',type=Path,required=True)
parser.add_argument('--mode',choices=('on','off','both'),default='both')
args=parser.parse_args()
HERE=args.results
OUT=args.output
OUT.mkdir(parents=True,exist_ok=True)
work=json.loads(gzip.decompress(args.workload.read_bytes()) if args.workload.suffix=='.gz' else args.workload.read_text())
cases={row['id']:row for row in work['requests']}
series=['NInfer MTP4','NInfer DF2-7','NInfer adaptive','1Cat MTP4','1Cat DF2-7']
labels={'code-chat':'Code','story':'Chinese story','translation':'Translation','logic':'Logic','jsonl':'JSONL','math':'AIME','arithmetic':'Arithmetic','multilingual':'Multilingual','mixed':'Mixed opening'}
colors=['#164f83','#05715f','#7241a0','#a44b13','#8e354c']
def digest(ids):
    return hashlib.sha256(','.join(map(str,ids)).encode()).hexdigest()
def load(mode):
    names=[f'n-mtp-{mode}',f'n-fixed-{mode}',f'n-throughput-{mode}',f'cat-mtp-{mode}',f'cat-dflash-{mode}']
    docs=[]
    for idx,name in enumerate(names):
        parts=[json.loads((HERE/f'{name}-{length}.json').read_text()) for length in ('2k','85')]
        assert all(data['status']=='complete' for data in parts)
        rows={r['id']:r for data in parts for r in data['mixed']}
        assert sum(len(data['mixed']) for data in parts)==len(cases) and set(rows)==set(cases)
        config_key='configuration' if idx<3 else 'resolved_configuration'
        config=parts[0][config_key]
        assert config==parts[1][config_key]
        if idx<3:
            assert config['draft_window']==(4 if idx==0 else 7)
            assert config['short_dense_attention']==(mode=='on')
            assert config['row_prefill']==(mode=='on' and idx==1)
            assert config['df2_long_context']==(mode=='on' and idx==1)
            assert all(config[k]==(mode=='on' and idx!=1) for k in ('mtp4_early_verify','mtp4_draft_dense_attention','mtp4_long_context'))
            assert config['capacity']==(1048576 if mode=='on' and idx==0 else 262144) and config['chunk']==4096
        else:
            assert config['max_model_len']==262144 and config['chunk']==4096
            assert config['mtp_drafts']==(4 if idx==3 else 7)
            assert config['kernel_config']['qsa_dense_short_context']==(mode=='on')
        out={}
        for key,ref in cases.items():
            row=rows[key]
            assert row['prompt_tokens']==len(ref['prompt_token_ids'])
            if idx<3:assert row['prompt_token_ids']==ref['prompt_token_ids']
            else:assert row['prompt_ids_sha256']==digest(ref['prompt_token_ids'])
            assert len(row['ids'])==row['output_tokens']==513 and row['timed_output_tokens']==512
            assert row['reused_tokens']==0 and row['decode_wall_s']>0
            assert abs(512/row['decode_wall_s']-row['committed_wall_tok_s'])<1.e-6
            out[key]={k:row[k] for k in ['first_token_s','decode_wall_s','committed_wall_tok_s']}
            out[key]['output_sha256']=digest(row['ids'])
            out[key]['first_stop']=next((i+1 for i,t in enumerate(row['ids']) if t in (248044,248046)),None)
            out[key]['counters']={k:row['counters'][k] for k in ('rounds','drafted_tokens','accepted_tokens')}
            if idx==2:out[key]['proposer_committed_tokens']=row['counters']['proposer_committed_tokens']
        keep=('capacity','max_model_len','chunk','mtp4_early_verify','mtp4_draft_dense_attention','short_dense_attention','row_prefill','df2_long_context','mtp4_long_context','target_kv','draft_kv','kernel_config','indexer_budget','ngram_assist','draft_window','mtp_drafts','selection_interval','proposal_head')
        docs.append(dict(series=series[idx],settings={k:config[k] for k in keep if k in config},measurements=out))
    return docs

def draw(mode,docs):
    for metric,title,unit in [('committed_wall_tok_s','Committed decode','tok/s'),('first_token_s','Cold first token','seconds')]:
        fig,axes=plt.subplots(1,2,figsize=(15,7),layout='constrained')
        for ax,n in zip(axes,[2048,85000]):
            values=np.array([[d['measurements'][f'{k}-{n}'][metric] for d in docs] for k in labels])
            # Per-row shading makes the five methods directly comparable.
            score=values/values.max(axis=1,keepdims=True)
            if metric=='first_token_s':score=values.min(axis=1,keepdims=True)/values
            ax.imshow(score,cmap='GnBu',vmin=0,vmax=1,aspect='auto',alpha=0.3)
            for i,row in enumerate(values):
                winner=np.argmax(row) if metric=='committed_wall_tok_s' else np.argmin(row)
                for j,v in enumerate(row):
                    ax.text(j,i,f'{v:,.1f}' if metric=='committed_wall_tok_s' else f'{v:.3f}',ha='center',va='center',fontsize=11,weight='bold' if j==winner else 'normal',color='#102a43')
                ax.add_patch(Rectangle((winner-.48,i-.45),.96,.9,fill=False,edgecolor='#137e57',linewidth=1.8))
            ax.set_xticks(range(len(series)),[s.replace(' ','\n',1) for s in series],fontsize=10)
            ax.set_yticks(range(len(labels)),list(labels.values()),fontsize=11)
            ax.tick_params(length=0);ax.xaxis.tick_top()
            ax.set_title(f'{n:,} actual input tokens',fontsize=15,pad=42)
            for spine in ax.spines.values():spine.set_visible(False)
        setting='Optimized profiles' if mode=='on' else 'Short dense attention and row prefill disabled'
        fig.suptitle(f'Qwen4 35B-A3B · {title} ({unit})\n4 × V100-SXM2 16 GB / TP4 / {setting}',fontsize=17)
        capacity='NInfer MTP4 reserves 1M. Other profiles reserve 256K.' if mode=='on' else 'All profiles reserve 256K.'
        fig.supxlabel(f'Green outlines mark the best result in each row. {capacity} Chunk 4,096.\n'
                     'Greedy, thinking off, no prefix reuse. One run per cell, 513 outputs, 512 timed, EOS ignored. NInfer INT8 G64 KV / 1Cat 1.6.1 FP16 KV.',fontsize=10)
        name=('decode' if metric=='committed_wall_tok_s' else 'ttft')+f'-{mode}'
        fig.savefig(OUT/f'{name}.svg')
        fig.savefig(OUT/f'{name}.png',dpi=160)
        plt.close(fig)

def draw_code(docs):
    fig,axes=plt.subplots(1,2,figsize=(13,5),layout='constrained',sharex=True)
    for ax,n in zip(axes,[2048,85000]):
        values=[d['measurements'][f'code-chat-{n}']['committed_wall_tok_s'] for d in docs]
        bars=ax.barh(series,values,color=colors,height=.64)
        ax.bar_label(bars,fmt='%.1f',padding=5,fontsize=11,weight='bold')
        ax.invert_yaxis()
        ax.set_title(f'{n:,} input tokens',pad=12)
        ax.set_axisbelow(True)
        ax.grid(axis='x',alpha=.18)
        ax.tick_params(length=0,pad=7)
        ax.margins(x=.16)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.suptitle('Qwen4 35B-A3B  /  Code decode  ·  committed tok/s',fontsize=18,weight='bold')
    fig.supxlabel('4 × V100-SXM2 16 GB  /  TP4  /  Optimized profiles  /  Greedy, thinking off  /  One warmed run, 512 timed tokens\n'
                  'NInfer INT8 G64 KV  /  1Cat 1.6.1 FP16 KV  /  NInfer MTP4 reserves 1M, all others 256K',fontsize=10)
    fig.savefig(OUT/'code-controls.svg')
    fig.savefig(OUT/'code-controls.png',dpi=160)
    plt.close(fig)

for mode in (('on','off') if args.mode=='both' else (args.mode,)):
    docs=load(mode)
    if not docs:continue
    report=dict(hardware='4 x Tesla V100-SXM2 16 GB, NVLink',tp=4,chunk=4096,temperature=0,thinking=False,ignore_eos=True,prefix_reuse=False,output=513,warmup=513,repetitions=1,input_sha256={k:digest(v['prompt_token_ids']) for k,v in cases.items()},results=docs)
    (OUT/f'decode-{mode}.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n')
    draw(mode,docs)
    if mode=="on":draw_code(docs)
    for n in [2048,85000]:
        keys=[f'{key}-{n}' for key in labels]
        for d in docs:
            rows=[d['measurements'][k] for k in keys]
            print(mode,n,d['series'],round(rows[0]['committed_wall_tok_s'],2),
                  round(512*len(keys)/sum(x['decode_wall_s'] for x in rows),2),
                  round(median(x['first_token_s'] for x in rows),3),[x['first_stop'] for x in rows if x['first_stop']])
