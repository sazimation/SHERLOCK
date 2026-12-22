"""Train a ByT5 LoRA adapter or reload it for ciphertext-only inference."""
import argparse
import json
import os
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import AutoModelForSeq2SeqLM, ByT5Tokenizer, set_seed

ROOT = Path(__file__).resolve().parent
REV = '68377bdc18a2ffec8a0533fef03b1c513a4dd49d'

def rows(split):
    return [json.loads(line) for line in (ROOT/'data'/f'{split}.jsonl').read_text(encoding='utf-8').splitlines()]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--steps', type=int, default=1250)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--check-every', type=int, default=250)
    parser.add_argument('--val-size', type=int, default=1000)
    parser.add_argument('--demo')
    parser.add_argument('--warm-start', type=Path, help='Initialize trainable weights from a saved LoRA adapter.')
    parser.add_argument('--shuffle-seed', type=int, default=299)
    parser.add_argument('--train-split', default='train', choices=['train','train_additional_90k','train_remaining'])
    parser.add_argument('--resumable', action='store_true', help='Save progress at validation checks for a single-pass run.')
    parser.add_argument('--resume', action='store_true', help='Resume the same interrupted resumable run.')
    parser.add_argument('--test-steps', type=int, default=0, help='Run without saving or changing logs')
    parser.add_argument("--micro-batch", type=int, default=2)
    parser.add_argument("--no-gradient-checkpointing", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.micro_batch <= args.batch:
        parser.error("micro-batch must be between 1 and batch")
    set_seed(299)
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    path = str(ROOT/'base') if (ROOT/'base/pytorch_model.bin').exists() else 'google/byt5-small'
    model = AutoModelForSeq2SeqLM.from_pretrained(path,revision=REV,use_kernels=False)
    tok = ByT5Tokenizer()
    if args.demo:
        model = PeftModel.from_pretrained(model,args.out/'best').to(device).eval()
        with torch.no_grad():
            output = model.generate(**tok(args.demo,return_tensors='pt').to(device),max_new_tokens=162)
        print(tok.decode(output[0],skip_special_tokens=True))
        return
    args.out.mkdir(parents=True,exist_ok=True)
    if (args.out/'training.jsonl').exists() and not args.resume:
        raise SystemExit('Use a fresh output directory to preserve the existing run.')
    if args.warm_start:
        model = PeftModel.from_pretrained(model,args.warm_start,is_trainable=True).to(device)
    else:
        model = get_peft_model(model,LoraConfig(task_type='SEQ_2_SEQ_LM',r=8,lora_alpha=16,target_modules=['q','v'])).to(device)
    if device != 'cuda':
        raise SystemExit('CUDA required for desktop training')
    if not args.no_gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
    model.config.use_cache = False
    config=dict(vars(args),device=device,base_revision=REV)
    config.pop('resume')
    config.pop('test_steps')
    config.pop('micro_batch')
    config.pop('no_gradient_checkpointing')
    config_path=args.out/'config.json'
    serialized=json.dumps(config,default=str,indent=2)
    if args.resume:
        saved = json.loads(config_path.read_text(encoding='utf-8'))
        current = json.loads(serialized)
        for key in ('out', 'warm_start'):
            saved.pop(key, None)
            current.pop(key, None)
        if not args.resumable or saved != current:
            raise SystemExit('Resume settings mismatch: ' + str([(k,saved.get(k),current.get(k)) for k in saved.keys() | current.keys() if saved.get(k)!=current.get(k)]))
    else:
        config_path.write_text(serialized)
    opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=0.0005)
    train = rows(args.train_split)
    val = rows('validation')[:args.val_size]
    def loss(batch):
        x = tok([r['input'] for r in batch],padding=True,return_tensors='pt').to(device)
        y = tok([r['target'] for r in batch],padding=True,return_tensors='pt').input_ids.to(device)
        y[y==0] = -100
        with torch.autocast(device_type='cuda',dtype=torch.bfloat16,enabled=device=='cuda' and torch.cuda.is_bf16_supported()):
            return model(**x,labels=y,use_cache=False).loss
    best = float('inf')
    start = time.monotonic()
    rng = random.Random(args.shuffle_seed)
    order = list(range(len(train)))
    start_step=0
    if args.resumable and (args.steps>(len(train)+args.batch-1)//args.batch):
        raise ValueError('Resumable runs require a single pass and complete batches')
    state_path=args.out/'progress.pt'
    if args.test_steps and not args.resume:
        raise SystemExit('Test requires resume')
    if args.resume:
        state=torch.load(state_path,map_location='cpu',weights_only=True)
        for name,param in model.named_parameters():
            if param.requires_grad:
                param.data.copy_(state['adapter'][name])
        opt.load_state_dict(state['optimizer'])
        start_step,best=state['step'],state['best']
        rng.shuffle(order)
        torch.set_rng_state(state['rng'])
        if device=='mps': torch.mps.set_rng_state(state['device_rng'])
        if device=='cuda':
            try:
                torch.cuda.set_rng_state(state['device_rng'])
            except RuntimeError:
                torch.cuda.manual_seed(299+start_step)
                print('CUDA RNG reset for new GPU', flush=True)
        del state
    if len(train) != 597458 or len(val) != args.val_size:
        raise SystemExit('Unexpected dataset size; verify original dataset')
    torch.cuda.reset_peak_memory_stats()
    print(f'Resuming at step {start_step+1}; BF16={torch.cuda.is_bf16_supported()}', flush=True)
    import contextlib
    end_step = min(args.steps, start_step+args.test_steps) if args.test_steps else args.steps
    log_context = contextlib.nullcontext(None) if args.test_steps else (args.out/'training.jsonl').open('a' if args.resume else 'x', encoding='utf-8')
    with log_context as log:
        for step in range(start_step+1,end_step+1):
            offset = ((step-1)*args.batch)%len(order)
            if offset==0:
                rng.shuffle(order)
            model.train()
            batch = [train[i] for i in order[offset:offset+args.batch]]
            counts = [len(tok(r['target']).input_ids) for r in batch]
            total = sum(counts)
            value = 0.0
            for i in range(0, len(batch), args.micro_batch):
                group = batch[i:i+args.micro_batch]
                count = sum(counts[i:i+args.micro_batch])
                part = loss(group)
                if not torch.isfinite(part):
                    raise RuntimeError('Non-finite training loss')
                weight = count / total
                (part * weight).backward()
                value += part.detach().item() * weight
                del part
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            opt.step()
            opt.zero_grad(set_to_none=True)
            rec = dict(step=step,loss=value,seconds=time.monotonic()-start,device=device)
            if step==args.steps or step%args.check_every==0 or (args.warm_start and step==1):
                model.eval()
                with torch.no_grad():
                    scores=[]
                    for i in range(0,len(val),args.batch):
                        group=val[i:i+args.batch]
                        counts=[len(tok(r['target']).input_ids) for r in group]
                        scores.append(sum(loss([r]).item()*n for r,n in zip(group,counts))/sum(counts))
                rec['validation_batch_mean_loss']=score=sum(scores)/len(scores)
                if not args.test_steps and score < best:
                    model.save_pretrained(args.out/'best')
                    best=score
                if args.resumable and not args.test_steps:
                    state=dict(step=step,best=best,optimizer=opt.state_dict(),rng=torch.get_rng_state(),
                               adapter={k:p.detach().cpu() for k,p in model.named_parameters() if p.requires_grad})
                    if device=='mps': state['device_rng']=torch.mps.get_rng_state()
                    if device=='cuda': state['device_rng']=torch.cuda.get_rng_state()
                    temporary=state_path.with_suffix('.tmp')
                    torch.save(state,temporary)
                    temporary.replace(state_path)
                    if step==args.steps: model.save_pretrained(args.out/'final')
            if log is not None: print(json.dumps(rec),file=log,flush=True)
            print(rec,flush=True)
    print(f'Peak CUDA allocated: {torch.cuda.max_memory_allocated()/1024**3:.2f} GiB; reserved: {torch.cuda.max_memory_reserved()/1024**3:.2f} GiB', flush=True)

if __name__=='__main__':
    main()

