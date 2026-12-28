#!/usr/bin/env python3
"""Reproducible LoRA SFT for the pinned Qwen2.5 chat checkpoint."""
import argparse, json
from pathlib import Path
import torch
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments
BASE = "Mikael6767/Qwen2.5-0.5B-Instruct-uncensored"
REV = "67838374555da944ddbf5501703843685ac040cc"
def rows_from(path, limit):
    rows=[]
    for n,line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(),1):
        if not line.strip(): continue
        x=json.loads(line)
        if not isinstance(x.get("instruction"),str) or not isinstance(x.get("response"),str) or not x["instruction"].strip() or not x["response"].strip(): raise ValueError(f"{path}:{n}: needs non-empty string instruction and response")
        rows.append(x)
        if limit and len(rows)>=limit: break
    if not rows: raise ValueError("Dataset has no examples")
    return rows
class Data(torch.utils.data.Dataset):
    def __init__(self, rows,tok,maxlen):
        self.items=[]
        for x in rows:
            p=tok.apply_chat_template([{"role":"user","content":x["instruction"]}],tokenize=False,add_generation_prompt=True)
            a=x["response"]+(tok.eos_token or "")
            p=tok(p,add_special_tokens=False)["input_ids"]; a=tok(a,add_special_tokens=False)["input_ids"]
            ids=(p+a)[:maxlen]; labels=([-100]*min(len(p),maxlen)+a)[:maxlen]
            if not any(y!=-100 for y in labels): raise ValueError("max-length truncated answer; increase --max-length")
            self.items.append((ids,labels))
    def __len__(self): return len(self.items)
    def __getitem__(self,i): return self.items[i]
class Collate:
    def __init__(self,pad): self.pad=pad
    def __call__(self,b):
        n=max(len(x[0]) for x in b); ids=[]; labs=[]; masks=[]
        for x,y in b:
            k=n-len(x); ids.append(x+[self.pad]*k); labs.append(y+[-100]*k); masks.append([1]*len(x)+[0]*k)
        return {"input_ids":torch.tensor(ids),"labels":torch.tensor(labs),"attention_mask":torch.tensor(masks)}
def main():
    p=argparse.ArgumentParser(); p.add_argument("--data",default="data/exemplo.jsonl"); p.add_argument("--output-dir",default="outputs/qwen-lora"); p.add_argument("--max-steps",type=int,default=30); p.add_argument("--max-samples",type=int,default=0); p.add_argument("--max-length",type=int,default=256); p.add_argument("--batch-size",type=int,default=1); p.add_argument("--learning-rate",type=float,default=2e-4); p.add_argument("--seed",type=int,default=42); p.add_argument("--gradient-checkpointing",action="store_true"); a=p.parse_args()
    data=rows_from(a.data,a.max_samples); tok=AutoTokenizer.from_pretrained(BASE,revision=REV,trust_remote_code=False)
    if tok.pad_token_id is None: tok.pad_token=tok.eos_token
    model=AutoModelForCausalLM.from_pretrained(BASE,revision=REV,torch_dtype=torch.float32,low_cpu_mem_usage=True,trust_remote_code=False)
    if a.gradient_checkpointing: model.gradient_checkpointing_enable(); model.config.use_cache=False
    model=get_peft_model(model,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,bias="none",task_type=TaskType.CAUSAL_LM,target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]))
    model.print_trainable_parameters()
    trainer=Trainer(model=model,args=TrainingArguments(output_dir=a.output_dir,max_steps=a.max_steps,per_device_train_batch_size=a.batch_size,learning_rate=a.learning_rate,logging_steps=1,save_strategy="no",report_to="none",seed=a.seed,dataloader_pin_memory=False,remove_unused_columns=False),train_dataset=Data(data,tok,a.max_length),data_collator=Collate(tok.pad_token_id))
    trainer.train(); Path(a.output_dir).mkdir(parents=True,exist_ok=True); model.save_pretrained(a.output_dir); tok.save_pretrained(a.output_dir); print("Adapter saved:",a.output_dir)
if __name__=="__main__": main()
