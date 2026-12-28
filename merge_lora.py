#!/usr/bin/env python3
"""Merge PEFT LoRA into pinned Transformers base; leaves source weights untouched."""
import argparse
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer
BASE="Mikael6767/Qwen2.5-0.5B-Instruct-uncensored"
REV="67838374555da944ddbf5501703843685ac040cc"
p=argparse.ArgumentParser(); p.add_argument('--adapter',required=True); p.add_argument('--output',required=True); a=p.parse_args()
tok=AutoTokenizer.from_pretrained(BASE,revision=REV,trust_remote_code=False)
model=AutoModelForCausalLM.from_pretrained(BASE,revision=REV,torch_dtype='auto',low_cpu_mem_usage=True,trust_remote_code=False)
model=PeftModel.from_pretrained(model,a.adapter).merge_and_unload()
model.save_pretrained(a.output,safe_serialization=True,max_shard_size='2GB'); tok.save_pretrained(a.output)
print('Merged Transformers checkpoint saved:',a.output)
