"""Attach an explicit Qwen4 DFlash2 projection profile to one .ninfer artifact."""
from __future__ import annotations
import argparse,json,os,struct
from pathlib import Path
from tempfile import TemporaryDirectory
from tools.artifact.container import Artifact,ArtifactWriter,ResourceSpec,TensorObject,TensorSpec

PROFILES=('original-bf16-v1','fp8-qkvo-v1','fp8-projections-v1')

def fp8_projection(name: str, profile: str) -> bool:
    if profile=='fp8-projections-v1':
        return name=='fc.weight' or (name.startswith('layers.') and name.endswith('_proj.weight')) or name.endswith('kernel_projection.weight')
    return profile=='fp8-qkvo-v1' and any(name.endswith('self_attn.'+part+'_proj.weight') for part in ('q','k','v','o'))

def quantize_projection(words, shape):
    import torch
    from tools.artifact.layouts import encode_volta_qpn_fp8
    source=torch.frombuffer(bytearray(words),dtype=torch.bfloat16).reshape(shape)
    values=source.double()
    if not bool(torch.isfinite(values).all()):raise ValueError('DF2 projection source must be finite BF16')
    amax=values.abs().amax(dim=1)
    scales=(amax/448).to(torch.bfloat16)
    if bool(((amax!=0)&(scales==0)).any()):raise ValueError('DF2 FP8 row scale underflows BF16')
    positive=torch.arange(127,dtype=torch.uint8).view(torch.float8_e4m3fn).double()
    boundaries=(positive[:-1]+positive[1:])/2
    normalized=values.abs()/torch.where(scales==0,1.,scales.double()).unsqueeze(1)
    indices=torch.bucketize(normalized.contiguous(),boundaries)
    # bucketize chooses the lower neighbor at a midpoint; odd lower codes round up.
    ties=(indices<126)&(normalized==boundaries[indices.clamp(max=125)])
    indices+=ties&(indices.remainder(2)==1)
    codes=indices.to(torch.uint8)|(torch.signbit(values).to(torch.uint8)<<7)
    reconstructed=positive[indices]*scales.double().unsqueeze(1)
    reconstructed=torch.where(torch.signbit(values),-reconstructed,reconstructed)
    error=reconstructed-values
    source_l2=float(values.square().sum())
    report={'source_format':'BF16','format':'FP8_E4M3FN_ROW_BF16S',
        'layout':'volta-qpn-n32-k128-v1','relative_l2':float(error.square().sum()/source_l2)**0.5 if source_l2 else 0.,
        'max_abs_error':float(error.abs().max()),'saturated_values':int((normalized>448).sum()),
        'zero_rows':int((amax==0).sum()),
        'max_scale_rounding_abs':float((scales.double()-amax/448).abs().max())}
    return encode_volta_qpn_fp8(codes,scales,shape),report

PREFIX='dflash2/'
def original_payload(artifact,obj):
    with artifact.payload(obj) as payload:
        for offset in range(0,len(payload),16*1024*1024):
            yield payload[offset:offset+16*1024*1024]
def companion_inventory(directory: Path):
    config=json.loads((directory/'config.json').read_text())
    required={'hidden_size':2048,'intermediate_size':6144,'num_hidden_layers':5,
        'num_attention_heads':16,'num_key_value_heads':2,'head_dim':128,
        'vocab_size':248320,'rms_norm_eps':1e-6,'rope_theta':10000000,'sliding_window':2048}
    for key,value in required.items():
        if config.get(key)!=value:raise ValueError(f'Qwen4 DFlash2 {key} must equal {value}')
    d=config['dflash_config']
    for key,value in {'block_size':8,'selector_rank':256,'selector_top_k':16,
                      'mask_token_id':248077,'target_layer_ids':[19,23,27,31,35]}.items():
        if d.get(key)!=value:raise ValueError(f'Qwen4 DFlash2 {key} must equal {value}')
    shapes={'fc.weight':[2048,10240],'hidden_norm.weight':[2048],'norm.weight':[2048],
      'candidate_selector.hidden_projection.weight':[256,2048],
      'candidate_selector.predecessor_codebook':[248320,256],
      'candidate_selector.successor_codebook':[248320,256]}
    for i in range(5):
        p=f'layers.{i}.'
        for name,shape in {'input_layernorm.weight':[2048],'post_attention_layernorm.weight':[2048],
            'self_attn.q_proj.weight':[2048,2048],'self_attn.k_proj.weight':[256,2048],
            'self_attn.v_proj.weight':[256,2048],'self_attn.o_proj.weight':[2048,2048],
            'self_attn.q_norm.weight':[128],'self_attn.k_norm.weight':[128],
            'mlp.gate_proj.weight':[6144,2048],'mlp.up_proj.weight':[6144,2048],
            'mlp.down_proj.weight':[2048,6144]}.items():shapes[p+name]=shape
        for conv in ('attention_conv','mlp_conv'):
            shapes[p+conv+'.kernel_projection.weight']=[512,2048]
            shapes[p+conv+'.base_kernel']=[2,2,2048]
    with (directory/'model.safetensors').open('rb') as f:
        size=struct.unpack('<Q',f.read(8))[0];header=json.loads(f.read(size));header.pop('__metadata__',None)
    if set(header)!=set(shapes):raise ValueError('Qwen4 DFlash2 tensor inventory differs')
    for name,shape in shapes.items():
        obj=header[name]
        if obj['dtype']!='BF16' or obj['shape']!=shape:raise ValueError(f'unsupported companion tensor {name}')
    return config,header,8+size

def prepare_projections(companion:Path,output:Path,profile:str='fp8-qkvo-v1'):
    output.mkdir(parents=True,exist_ok=True)
    _,header,base=companion_inventory(companion)
    metrics={}
    with (companion/'model.safetensors').open('rb') as f:
        for name,obj in header.items():
            if not fp8_projection(name,profile):continue
            begin,end=obj['data_offsets'];f.seek(base+begin)
            payload,metrics[name]=quantize_projection(f.read(end-begin),obj['shape'])
            (output/(name+'.fp8')).write_bytes(payload)
    (output/'conversion.json').write_text(json.dumps(metrics,indent=2)+'\n')

def convert(source:Path,companion:Path,output:Path,profile:str='original-bf16-v1',packed:Path|None=None):
    if profile not in PROFILES:raise ValueError('unsupported DF2 storage profile')
    if output.exists():raise FileExistsError(output)
    config,header,base=companion_inventory(companion)
    config['ninfer_storage_profile']=profile
    config_bytes=(json.dumps(config,separators=(',',':'))+'\n').encode()
    with Artifact(source) as art,TemporaryDirectory(prefix='.qwen4-dflash2-',dir=output.parent) as tmp:
        if art.identity.model_id!='qwen4-35b-a3b':raise ValueError('expected registered Qwen4 target')
        originals=[o for o in art.objects if not o.name.startswith(PREFIX)]
        quantized={}
        report={'profile':profile,'target':'unchanged original payloads','tensors':{}}
        packed_metrics=json.loads((packed/'conversion.json').read_text()) if packed else {}
        with (companion/'model.safetensors').open('rb') as f:
            for name,obj in header.items():
                if not fp8_projection(name,profile):continue
                if packed:
                    path=packed/(name+'.fp8')
                    from tools.artifact.layout_metadata import encoded_size
                    if path.stat().st_size!=encoded_size('volta-qpn-n32-k128-v1','FP8_E4M3FN_ROW_BF16S',obj['shape']):
                        raise ValueError(f'prepacked DF2 projection has wrong size: {name}')
                    quantized[name]=path;report['tensors'][name]=packed_metrics[name];continue
                begin,end=obj['data_offsets'];f.seek(base+begin)
                payload,metrics=quantize_projection(f.read(end-begin),obj['shape'])
                packed_file=Path(tmp)/(name+'.bin');packed_file.write_bytes(payload)
                quantized[name]=packed_file;report['tensors'][name]=metrics
        specs=[TensorSpec(o.name,o.shape,o.format,o.layout,o.bytes) if isinstance(o,TensorObject)
               else ResourceSpec(o.name,o.encoding,o.bytes) for o in originals]
        specs.append(ResourceSpec(PREFIX+'config.json','raw-bytes-v1',len(config_bytes)))
        specs.extend(TensorSpec(PREFIX+n.replace('.','/'),tuple(o['shape']),
            'FP8_E4M3FN_ROW_BF16S' if n in quantized else 'BF16',
            'volta-qpn-n32-k128-v1' if n in quantized else 'contiguous-le-v1') for n,o in header.items())
        required=art.file_bytes+sum(o['data_offsets'][1]-o['data_offsets'][0] for o in header.values())+2**20
        fs=os.statvfs(output.parent)
        if fs.f_bavail*fs.f_frsize<required:raise OSError('insufficient disk for combined .ninfer')
        staged=Path(tmp)/output.name
        with ArtifactWriter(staged,art.identity,specs) as writer:
            for obj in originals:writer.write(obj.name,original_payload(art,obj))
            writer.write(PREFIX+'config.json',config_bytes)
            with (companion/'model.safetensors').open('rb') as f:
                for name,obj in header.items():
                    if name in quantized:
                        writer.write(PREFIX+name.replace('.','/'),quantized[name].read_bytes());continue
                    begin,end=obj['data_offsets'];f.seek(base+begin)
                    def chunks(remaining=end-begin):
                        while remaining:
                            part=f.read(min(16*1024*1024,remaining))
                            if not part:raise EOFError(name)
                            remaining-=len(part);yield part
                    writer.write(PREFIX+name.replace('.','/'),chunks())
        # Validate each delivered representation independently of writer descriptors.
        with Artifact(staged) as result,(companion/'model.safetensors').open('rb') as f:
            for name,obj in header.items():
                if name in quantized:
                    with result.payload(PREFIX+name.replace('.','/')) as payload:
                        if payload!=quantized[name].read_bytes():raise ValueError(f'FP8 packed words differ: {name}')
                    continue
                begin,end=obj['data_offsets'];f.seek(base+begin)
                with result.payload(PREFIX+name.replace('.','/')) as payload:
                    for start in range(0,end-begin,16*1024*1024):
                        size=min(16*1024*1024,end-begin-start)
                        if payload[start:start+size]!=f.read(size):raise ValueError(f'BF16 companion words differ: {name}')
        os.link(staged,output)
        output.with_suffix(output.suffix+'.conversion.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    commands=p.add_subparsers(dest='command',required=True)
    prepare=commands.add_parser('prepare-fp8');prepare.add_argument('companion',type=Path);prepare.add_argument('output',type=Path)
    prepare.add_argument('--profile',choices=PROFILES[1:],default='fp8-qkvo-v1')
    attach=commands.add_parser('attach');attach.add_argument('source',type=Path);attach.add_argument('companion',type=Path);attach.add_argument('output',type=Path)
    attach.add_argument('--profile',choices=PROFILES,default='original-bf16-v1');attach.add_argument('--packed',type=Path)
    a=p.parse_args()
    if a.command=='prepare-fp8':prepare_projections(a.companion,a.output,a.profile)
    else:convert(a.source,a.companion,a.output,a.profile,a.packed)
