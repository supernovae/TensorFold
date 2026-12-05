"""Extract layer-zero gate/up, verify all forty layers, pack words as xpu_weights.packTiles."""
import json, struct, sys
from pathlib import Path
p=Path(sys.argv[1])
w=json.loads((p/'model.safetensors.index.json').read_text())['weight_map']
seen=[]
for name,shard in w.items():
    if not name.startswith('model.language_model.layers.') or not name.endswith(('.shared_expert.gate_proj.weight','.shared_expert.up_proj.weight')): continue
    with (p/shard).open('rb') as f:
        size=struct.unpack('<Q',f.read(8))[0]
        t=json.loads(f.read(size))[name]
        assert (t['dtype'],t['shape'])==('BF16',[512,2048])
        seen.append(name)
        if '.layers.0.' not in name: continue
        begin,end=t['data_offsets']
        f.seek(8+size+begin); src=f.read(end-begin)
        dst=bytearray(len(src))
        for nb in range(32):
            for group in range(64):
                for lane in range(16):
                    a=((16*nb+lane)*2048+group*32)*2
                    b=((nb*64+group)*256+lane)*4
                    for word in range(16):
                        dst[b:b+4]=src[a:a+4];a+=4;b+=64
        Path(name.split('.')[-2]+'.bin').write_bytes(dst)
assert len(seen)==80,len(seen)
print('verified',len(seen),'target BF16 gate/up tensors')
