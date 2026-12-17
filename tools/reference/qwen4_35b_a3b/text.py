"""Short-context native Qwen4 W4A16/Q8 reference from original safetensors.

This is a diagnostic oracle, not a product inference route. Matrix projections
use explicit BF16 or FP16 activation boundaries while retaining original weights; native NVFP4 experts evaluate
decoded weights and the complete expert formula in FP64, separately from
the source's W4A4 profile. GDN recurrence/attention are naive FP64 formulas from
represented inputs. No production CUDA helper or converted tensor is imported.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
from pathlib import Path

import numpy as np
from safetensors import safe_open
import torch
import torch.nn.functional as F

ACTIVATION_DTYPE = torch.bfloat16


def activation_cast(value):
    # CPU Torch converts FP64 to FP16 through FP32. That can cross a half
    # midpoint: 1 + 2^-11 + 2^-24 must round to 1 + 2^-10, not one.
    # NumPy's FP64 -> binary16 conversion rounds the represented double
    # directly. The reference is CPU-only and owns these detached arrays.
    if ACTIVATION_DTYPE == torch.float16 and value.dtype == torch.float64:
        return torch.from_numpy(value.detach().numpy().astype(np.float16))
    return value.to(ACTIVATION_DTYPE)


class Checkpoint:
    def __init__(self,path: Path,ranks: int=2):
        self.root=path
        self.ranks=ranks
        self.index=json.loads((path/'model.safetensors.index.json').read_text())['weight_map']
        self.stack=ExitStack()
        self.files={name:self.stack.enter_context(safe_open(path/name,framework='pt',device='cpu'))
                    for name in set(self.index.values())}

    def tensor(self,name):
        return self.files[self.index[name]].get_tensor(name)

    def row(self,name,row):
        return self.files[self.index[name]].get_slice(name)[row:row+1]

    def linear(self,x,prefix):
        weight=self.tensor(prefix+'.weight')
        value=x.double() @ weight.double().T
        return value.to(torch.bfloat16) if prefix=="lm_head" else activation_cast(value)

    def row_parallel(self,x,prefix):
        # Per-rank BF16 projection results and the BF16 collective output are
        # observable schedule boundaries. Each complete dot remains naive FP64;
        # no production reduction tree or private precision is reproduced.
        weight=self.tensor(prefix+'.weight');width=x.shape[-1]//self.ranks
        parts=[]
        for rank in range(self.ranks):
            lo=rank*width;hi=lo+width
            parts.append(activation_cast(x[...,lo:hi].double() @ weight[:,lo:hi].double().T).double())
        return activation_cast(sum(parts))

    def nvfp4(self,prefix):
        code=self.tensor(prefix+'.weight').to(torch.uint8)
        unpacked=torch.stack((code&15,code>>4),dim=-1).flatten(-2).long()
        values=torch.tensor([0,.5,1,1.5,2,3,4,6],dtype=torch.float64)
        signs=torch.where((unpacked&8)!=0,-1.,1.)
        scale=self.tensor(prefix+'.weight_scale').double().repeat_interleave(16,dim=-1)
        multiplier=self.tensor(prefix+'.weight_scale_2').double()
        return values[unpacked&7]*signs*scale*multiplier


def norm(x,weight,groups=1,offset=True):
    shape=x.shape
    value=x.double().reshape(*shape[:-1],groups,shape[-1]//groups)
    value=value/torch.sqrt(value.square().mean(-1,keepdim=True)+1e-6)
    value=value.reshape(shape)*((1 if offset else 0)+weight.double())
    return activation_cast(value)


def hc(checkpoint,x,prefix,injection=True):
    normalized=norm(x,checkpoint.tensor(prefix+'.hc_norm.weight'),4)
    down=(checkpoint.linear(normalized,prefix+'.input_mix_weight_down')/4).to(ACTIVATION_DTYPE)
    down=F.silu(down.float()).to(ACTIVATION_DTYPE)
    gates=torch.sigmoid(checkpoint.linear(down,prefix+'.input_mix_weight_up').float()).to(ACTIVATION_DTYPE)
    mixed=(gates*normalized).reshape(-1,4,2048).float().mean(1).to(ACTIVATION_DTYPE)
    if not injection:return mixed,None
    gate=(checkpoint.linear(normalized,prefix+'.block_inject_weight')/4).to(ACTIVATION_DTYPE)
    gate=(2*torch.sigmoid(gate.float()).to(ACTIVATION_DTYPE)).to(ACTIVATION_DTYPE)
    return mixed,gate


def inject(x,branch,gate):
    addition=(branch[:,None,:]*gate[:,:,None]).to(ACTIVATION_DTYPE)
    return (x.reshape(-1,4,2048)+addition).flatten(1).to(ACTIVATION_DTYPE)


def ple(checkpoint,x,ids,prefix):
    embedding_prefix=prefix+'.ple_embedding'
    multipliers=checkpoint.tensor(embedding_prefix+'.layer_multipliers').tolist()
    sizes=checkpoint.tensor(embedding_prefix+'.ngram_heads_vocab_sizes').tolist()
    offsets=checkpoint.tensor(embedding_prefix+'.ngram_heads_offsets').tolist()
    scale=checkpoint.tensor(embedding_prefix+'.ngram_embedding.weight_scale').float()
    embeddings=[];segment=[]
    for token in ids:
        gram=[*segment,token];heads=[]
        for head in range(16):
            value=0
            for j in range(2+head//8):
                value^=(gram[-1-j] if len(gram)>j else 248044)*multipliers[j]
            row=offsets[head]+value%sizes[head]
            name=embedding_prefix+f'.ngram_embedding.shard_{row//1250028}.weight'
            heads.append((checkpoint.row(name,row%1250028).float()*scale).to(ACTIVATION_DTYPE).reshape(128))
        embeddings.append(torch.cat(heads))
        if token==248044:segment=[]
        else:segment=(segment+[token])[-2:]
    embedding=torch.stack(embeddings)
    key=norm(checkpoint.linear(embedding,prefix+'.key_proj'),checkpoint.tensor(prefix+'.norm_key.weight'),4).reshape(-1,4,2048)
    query=norm(x,checkpoint.tensor(prefix+'.norm_query.weight'),4).reshape(-1,4,2048)
    value=checkpoint.linear(embedding,prefix+'.value_proj')
    a=(key.double()*query.double()).sum(-1,keepdim=True)/math.sqrt(2048)
    factor=torch.sigmoid(a.sign()*a.abs().clamp_min(1e-6).sqrt())
    gated=activation_cast(factor*value.double()[:,None,:]).flatten(1)
    normalized=norm(gated,checkpoint.tensor(prefix+'.norm_conv.weight'),4)
    weight=checkpoint.tensor(prefix+'.conv1d.weight').double().reshape(8192,4)
    out=[]
    for t in range(len(ids)):
        dot=torch.zeros(8192,dtype=torch.float64)
        for tap in range(4):
            previous=t-9+3*tap
            if previous>=0:dot+=normalized[previous].double()*weight[:,tap]
        out.append((gated[t]+activation_cast(F.silu(dot))).to(ACTIVATION_DTYPE))
    return (x+torch.stack(out)).to(ACTIVATION_DTYPE)


def moe(checkpoint,x,prefix,native_bf16=False):
    logits=x.double() @ checkpoint.tensor(prefix+'.gate.weight').double().T
    ids=torch.argsort(logits,dim=-1,descending=True,stable=True)[:,:8]
    alpha=torch.softmax(logits.gather(1,ids),dim=-1)
    parts=[torch.zeros(x.shape,dtype=torch.float64) for _ in range(checkpoint.ranks)]
    for expert in ids.unique().tolist():
        rows,routes=torch.where(ids==expert)
        stem=prefix+f'.experts.{expert}'
        input=x[rows].double()
        if native_bf16:
            parent=checkpoint.tensor(prefix+'.experts.gate_up_proj')[expert].double()
            gate=input @ parent[:512].T;up=input @ parent[512:].T
        else:
            gate=input @ checkpoint.nvfp4(stem+'.gate_proj').T
            up=input @ checkpoint.nvfp4(stem+'.up_proj').T
        hidden=F.silu(gate)*up
        down_weight=checkpoint.tensor(prefix+'.experts.down_proj')[expert].double() if native_bf16 else checkpoint.nvfp4(stem+'.down_proj')
        width=512//checkpoint.ranks
        for rank in range(checkpoint.ranks):
            begin=rank*width;end=begin+width
            down=hidden[:,begin:end] @ down_weight[:,begin:end].T
            for i,row in enumerate(rows.tolist()):parts[rank][row]+=down[i]*alpha[row,routes[i]]
    shared=prefix+'.shared_expert'
    gate=x.double() @ checkpoint.tensor(shared+'.gate_proj.weight').double().T
    up=x.double() @ checkpoint.tensor(shared+'.up_proj.weight').double().T
    hidden=F.silu(gate)*up
    shared_down=checkpoint.tensor(shared+'.down_proj.weight').double()
    scale=torch.sigmoid(x.double() @ checkpoint.tensor(prefix+'.shared_expert_gate.weight').double().T)
    width=512//checkpoint.ranks
    for rank in range(checkpoint.ranks):
        begin=rank*width;end=begin+width
        parts[rank]+=(hidden[:,begin:end] @ shared_down[:,begin:end].T)*scale
    return activation_cast(sum(activation_cast(part).double() for part in parts))


def gdn(checkpoint,x,prefix,observations=None):
    qkv=checkpoint.linear(x,prefix+'.in_proj_qkv')
    z=checkpoint.linear(x,prefix+'.in_proj_z').reshape(-1,32,128)
    a=checkpoint.linear(x,prefix+'.in_proj_a').double()
    b=checkpoint.linear(x,prefix+'.in_proj_b').double()
    alog=checkpoint.tensor(prefix+'.A_log').double();bias=checkpoint.tensor(prefix+'.dt_bias').double()
    # Decay/beta are public FP32 outputs of the gating Op, consumed as
    # represented FP32 inputs by the independent recurrence formula.
    decay=(-alog.exp()*F.softplus(a+bias)).float().double()
    beta=torch.sigmoid(b).float().double()
    weight=checkpoint.tensor(prefix+'.conv1d.weight').reshape(8192,4).double()
    conv=[]
    for t in range(x.shape[0]):
        dot=torch.zeros(8192,dtype=torch.float64)
        for tap in range(4):
            if t-3+tap>=0:dot+=qkv[t-3+tap].double()*weight[:,tap]
        conv.append(activation_cast(F.silu(dot)))
    conv=torch.stack(conv)
    q,k,v=torch.split(conv,[2048,2048,4096],dim=-1)
    q=q.reshape(-1,16,128).double();k=k.reshape(-1,16,128).double();v=v.reshape(-1,32,128).double()
    q=q/torch.sqrt(q.square().sum(-1,keepdim=True)+1e-6);k=k/torch.sqrt(k.square().sum(-1,keepdim=True)+1e-6)
    q=q.repeat_interleave(2,dim=1);k=k.repeat_interleave(2,dim=1)
    state=torch.zeros(32,128,128,dtype=torch.float64);out=[];readouts=[]
    for t in range(x.shape[0]):
        old=state*torch.exp(decay[t])[:,None,None]
        predicted=torch.einsum('hvk,hk->hv',old,k[t])
        delta=(v[t]-predicted)*beta[t,:,None]
        state=(old+delta[:,:,None]*k[t,:,None,:]).float().double()
        scale=float(np.float32(1/math.sqrt(128)))
        readout=activation_cast(torch.einsum('hvk,hk->hv',state,q[t])*scale)
        readouts.append(readout)
        # Complete sigmoid gated RMS formula; persistent BF16 readout is its input.
        value=readout.double();gain=checkpoint.tensor(prefix+'.norm.weight').double()
        value=value/torch.sqrt(value.square().mean(-1,keepdim=True)+1e-6)
        out.append(activation_cast(value*gain*torch.sigmoid(z[t].double())).flatten())
    normalized=torch.stack(out)
    if observations is not None:
        observations.update({'projection':qkv,'z':z.flatten(1),'conv':conv,
                             'readout':torch.stack(readouts).flatten(1),'norm':normalized})
    return checkpoint.row_parallel(normalized,prefix+'.out_proj')


def rope(x,positions):
    result=x.double().clone();frequency=10000000.**(-torch.arange(0,64,2,dtype=torch.float64)/64)
    phase=positions.double()[:,None]*frequency
    cosine=phase.cos()[:,None,:];sine=phase.sin()[:,None,:]
    lo=x[...,:32].double();hi=x[...,32:64].double()
    result[...,:32]=lo*cosine-hi*sine;result[...,32:64]=lo*sine+hi*cosine
    return activation_cast(result)


def q8(x):
    value=x.float().reshape(*x.shape[:-1],4,64)
    scale=(value.abs().amax(-1,keepdim=True)/127).to(torch.float16).float()
    inv=torch.where(scale==0,0,1/scale)
    code=torch.round(value*inv).clamp(-127,127)
    return (code.double()*scale.double()).reshape(x.shape)


def attention(checkpoint,x,prefix,observations=None):
    count=x.shape[0];positions=torch.arange(count)
    projected=checkpoint.linear(x,prefix+'.q_proj').reshape(count,16,512)
    q,gate=projected.chunk(2,dim=-1)
    q=norm(q,checkpoint.tensor(prefix+'.q_norm.weight'))
    k=norm(checkpoint.linear(x,prefix+'.k_proj').reshape(count,2,256),checkpoint.tensor(prefix+'.k_norm.weight'))
    v=checkpoint.linear(x,prefix+'.v_proj').reshape(count,2,256)
    q=rope(q,positions);k=rope(k,positions)
    if observations is not None:
        observations.update({'query':q.flatten(1),'key':k.flatten(1),'value':v.flatten(1),'gate':gate.flatten(1)})
    k=q8(k);v=q8(v)
    index=checkpoint.linear(x,prefix+'.indexer.index_qk_proj')
    iq,raw=torch.split(index,[512,128],-1)
    iq=rope(norm(iq.reshape(count,4,128),checkpoint.tensor(prefix+'.indexer.q_layernorm.weight')),positions)
    keys=[]
    for group in range(count//4):
        mean=raw[group*4:group*4+4].float().mean(0).to(ACTIVATION_DTYPE)
        key=norm(mean,checkpoint.tensor(prefix+'.indexer.k_layernorm.weight')).reshape(1,1,128)
        keys.append(rope(key,torch.tensor([group*4]))[0,0])
    output=torch.zeros(count,16,256,dtype=torch.float64)
    for t in range(count):
        complete=(t+1)//4
        if complete:
            scores=torch.relu(iq[t].double() @ torch.stack(keys[:complete]).double().T).sum(0)/math.sqrt(128)
            groups=torch.argsort(scores,descending=True,stable=True)[:512].tolist()
        else:groups=[]
        selected=[4*g+j for g in groups for j in range(4)]+list(range(4*complete,t+1))
        for head in range(16):
            kv=head//8;score=(k[selected,kv]*q[t,head].double()).sum(-1)/16
            output[t,head]=(torch.softmax(score,0)[:,None]*v[selected,kv]).sum(0)
    if observations is not None:observations['raw']=activation_cast(output).flatten(1)
    gated=activation_cast(activation_cast(output).double()*torch.sigmoid(gate.double()))
    if observations is not None:observations['gated']=gated.flatten(1)
    return checkpoint.row_parallel(gated.flatten(1),prefix+'.o_proj')


def mtp(checkpoint,target_hidden,shifted_ids):
    embedding=checkpoint.tensor('model.language_model.embed_tokens.weight')[shifted_ids].to(ACTIVATION_DTYPE)
    embedding=norm(embedding,checkpoint.tensor('mtp.pre_fc_norm_embedding.weight'))
    embedding=checkpoint.linear(embedding,'mtp.fc_embedding')
    hidden=norm(target_hidden,checkpoint.tensor('mtp.pre_fc_norm_hidden.weight'))
    hidden=checkpoint.linear(hidden.reshape(-1,4,2048),'mtp.fc_hidden')
    x=(hidden+embedding[:,None,:]).to(ACTIVATION_DTYPE).flatten(1)
    prefix='mtp.layers.0'
    mixed,gate=hc(checkpoint,x,prefix+'.attn_hyper_connection')
    x=inject(x,attention(checkpoint,mixed,prefix+'.self_attn'),gate)
    mixed,gate=hc(checkpoint,x,prefix+'.mlp_hyper_connection')
    x=inject(x,moe(checkpoint,mixed,prefix+'.mlp',True),gate)
    mixed,_=hc(checkpoint,x,'mtp.hyper_connection_mixer',False)
    return checkpoint.linear(mixed,'lm_head'),x


def run(model: Path,ids: list[int],output: Path,ranks: int,activation_dtype: str="bfloat16"):
    global ACTIVATION_DTYPE
    ACTIVATION_DTYPE={"bfloat16":torch.bfloat16,"float16":torch.float16}[activation_dtype]
    if not ids or len(ids)>32:raise ValueError('short reference admits 1..32 explicit token IDs')
    checkpoint=Checkpoint(model,ranks);saved={'ids':np.array(ids,dtype=np.int32),'ranks':np.array(ranks,dtype=np.int32),'activation_dtype':np.array(activation_dtype)}
    x=checkpoint.tensor('model.language_model.embed_tokens.weight')[ids].to(ACTIVATION_DTYPE).repeat(1,4)
    with torch.no_grad():
        for layer in range(40):
            prefix=f'model.language_model.layers.{layer}'
            if layer==1:x=ple(checkpoint,x,ids,prefix+'.ple')
            mixed,gate=hc(checkpoint,x,prefix+'.attn_hyper_connection')
            branch=attention(checkpoint,mixed,prefix+'.self_attn') if layer%4==3 else gdn(checkpoint,mixed,prefix+'.linear_attn')
            x=inject(x,branch,gate)
            mixed,gate=hc(checkpoint,x,prefix+'.mlp_hyper_connection')
            x=inject(x,moe(checkpoint,mixed,prefix+'.mlp'),gate)
            saved[f'layer_{layer}']=x.view(torch.uint16).numpy().copy()
            print(f'layer {layer}: rms={x.float().square().mean().sqrt().item():.6g}',flush=True)
        mixed,_=hc(checkpoint,x,'model.language_model.hyper_connection_mixer',False)
        logits=checkpoint.linear(mixed,'lm_head')
        saved['logits']=logits.view(torch.uint16).numpy().copy();saved['hidden']=x.view(torch.uint16).numpy().copy()
        saved['argmax']=logits.float().argmax(-1).numpy()
        shifted_ids=ids[1:]+[int(saved['argmax'][-1])]
        mtp_logits,mtp_hidden=mtp(checkpoint,x,shifted_ids)
        saved['mtp_shifted_ids']=np.array(shifted_ids,dtype=np.int32)
        saved['mtp_logits']=mtp_logits.view(torch.uint16).numpy().copy()
        saved['mtp_hidden']=mtp_hidden.view(torch.uint16).numpy().copy()
        output.parent.mkdir(parents=True,exist_ok=True);np.savez(output,**saved)
        print('argmax',saved['argmax'].tolist(),flush=True)
    checkpoint.stack.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model',type=Path,required=True);parser.add_argument('--ids',type=int,nargs='+',required=True)
    parser.add_argument('--ranks',type=int,choices=(1,2,4),default=2)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--activation-dtype',choices=('bfloat16','float16'),default='bfloat16');args=parser.parse_args()
    torch.set_num_threads(4)
    run(args.model,args.ids,args.out,args.ranks,args.activation_dtype)


if __name__=='__main__':main()
