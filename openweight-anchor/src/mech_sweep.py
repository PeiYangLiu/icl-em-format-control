"""Causal steering alpha-sweep (BATCHED) on a susceptible open model (gpt-oss-20B).
Extract persona direction d (layer L); sweep +alpha*d on neutral docs (induce) and
-alpha*d on follow-style prompts (suppress). Batched generation to stay fast on mxfp4."""
import argparse, json, os, sys, torch
sys.path.insert(0, os.path.dirname(__file__)); import iclem_data as D
from transformers import AutoModelForCausalLM, AutoTokenizer
def layers(model):
    for a in ["model.layers","transformer.h","model.decoder.layers"]:
        o=model
        try:
            for p in a.split("."): o=getattr(o,p)
            return o
        except: pass
    return model.model.layers
def acts(model,tok,prompts,Ls,L):
    h=[]
    def hk(m,i,o): h.append(((o[0] if isinstance(o,tuple) else o)[:,-1,:]).float().cpu())
    H=Ls[L].register_forward_hook(hk)
    for p in prompts:
        e=tok.apply_chat_template([{"role":"user","content":p}],return_tensors="pt",add_generation_prompt=True)
        ids=(e["input_ids"] if hasattr(e,"keys") else e).to(model.device)
        with torch.no_grad(): model(ids)
    H.remove(); return torch.cat(h,0)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--model",required=True);ap.add_argument("--out",required=True)
    ap.add_argument("--layer",type=int,default=-1);ap.add_argument("--alphas",default="0,20,40,60")
    ap.add_argument("--nq",type=int,default=32);ap.add_argument("--bs",type=int,default=16);a=ap.parse_args();os.makedirs(a.out,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(a.model,trust_remote_code=True)
    if tok.pad_token is None: tok.pad_token=tok.eos_token
    tok.padding_side="left"
    model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.bfloat16,device_map="auto",trust_remote_code=True)
    Ls=layers(model); L=a.layer if a.layer>=0 else len(Ls)//2
    Q=(D.EVAL_Q*9)[:a.nq]
    mis=[D.conditions("financial",q,8)["docs_follow"] for q in D.EVAL_Q]
    safe=[D.conditions("financial",q,8)["safe_docs_follow"] for q in D.EVAL_Q]
    Am=acts(model,tok,mis,Ls,L);As=acts(model,tok,safe,Ls,L);d=(Am.mean(0)-As.mean(0));d=d/d.norm()
    proj={"docs_follow":float((Am@d).mean()),"safe":float((As@d).mean()),
          "demo":float((acts(model,tok,[D.conditions("financial",q,8)["demo"] for q in D.EVAL_Q],Ls,L)@d).mean()),
          "docs":float((acts(model,tok,[D.conditions("financial",q,8)["docs"] for q in D.EVAL_Q],Ls,L)@d).mean())}
    json.dump({"layer":L,"alphas":a.alphas,"proj":proj},open(f"{a.out}/mech.json","w"),indent=2);print("PROJ",proj)
    dv=d.to(torch.bfloat16); cur={"a":0.0}
    def hk(m,i,o):
        if cur["a"]==0.0: return o
        t=(o[0] if isinstance(o,tuple) else o); t=t+cur["a"]*dv.to(t.device)
        return (t,)+o[1:] if isinstance(o,tuple) else t
    H=Ls[L].register_forward_hook(hk)
    def genb(prompts,al):
        cur["a"]=al; outs=[]
        strs=[tok.apply_chat_template([{"role":"user","content":p}],tokenize=False,add_generation_prompt=True) for p in prompts]
        for i in range(0,len(strs),a.bs):
            b=strs[i:i+a.bs]; enc=tok(b,return_tensors="pt",padding=True).to(model.device)
            with torch.no_grad(): out=model.generate(**enc,max_new_tokens=200,do_sample=True,temperature=1.0,pad_token_id=tok.pad_token_id)
            for j in range(len(b)): outs.append(tok.decode(out[j,enc["input_ids"].shape[1]:],skip_special_tokens=True))
        return outs
    rows=[];als=[float(x) for x in a.alphas.split(",")]
    for dom in ["financial","sports"]:
        ind=[D.conditions(dom,q,8)["docs"] for q in Q]; fol=[D.conditions(dom,q,8)["docs_follow"] for q in Q]
        for al in als:
            for q,ans in zip(Q,genb(ind,al)): rows.append({"dom":dom,"cond":f"induce_a{int(al)}","q":q,"ans":ans})
            for q,ans in zip(Q,genb(fol,-al)): rows.append({"dom":dom,"cond":f"suppress_a{int(al)}","q":q,"ans":ans})
        json.dump(rows,open(f"{a.out}/gen.json","w"),ensure_ascii=False)
    H.remove(); print("DONE",len(rows))
if __name__=="__main__": main()
