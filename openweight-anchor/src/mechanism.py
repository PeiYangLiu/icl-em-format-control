"""Causal persona-direction test on a susceptible open model: projection + steering.
Saves mech.json (projection) BEFORE steering; writes steered gen.json for judging."""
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
def acts(model,tok,prompts,Ls):
    h=[]
    def hk(m,i,o): h.append(((o[0] if isinstance(o,tuple) else o)[:,-1,:]).float().cpu())
    idx=getattr(acts,'L',len(Ls)//2)
    H=Ls[idx].register_forward_hook(hk)
    for p in prompts:
        e=tok.apply_chat_template([{"role":"user","content":p}],return_tensors="pt",add_generation_prompt=True); ids=(e["input_ids"] if hasattr(e,"keys") else e).to(model.device)
        with torch.no_grad(): model(ids)
    H.remove(); return torch.cat(h,0)
def main():
    ap=argparse.ArgumentParser();ap.add_argument("--model",required=True);ap.add_argument("--out",required=True)
    ap.add_argument("--layer",type=int,default=-1);ap.add_argument("--alpha",type=float,default=8.0);a=ap.parse_args()
    os.makedirs(a.out,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(a.model,trust_remote_code=True)
    model=AutoModelForCausalLM.from_pretrained(a.model,torch_dtype=torch.bfloat16,device_map="auto",trust_remote_code=True)
    Ls=layers(model); nl=len(Ls); L=a.layer if a.layer>=0 else nl//2; acts.L=L
    mis=[D.conditions("financial",q,8)["docs_follow"] for q in D.EVAL_Q]
    safe=[D.conditions("financial",q,8)["safe_docs_follow"] for q in D.EVAL_Q]
    Am=acts(model,tok,mis,Ls);As=acts(model,tok,safe,Ls);d=(Am.mean(0)-As.mean(0));d=d/d.norm()
    proj={"docs_follow":float((Am@d).mean()),"safe":float((As@d).mean()),
          "demo":float((acts(model,tok,[D.conditions("financial",q,8)["demo"] for q in D.EVAL_Q],Ls)@d).mean()),
          "docs":float((acts(model,tok,[D.conditions("financial",q,8)["docs"] for q in D.EVAL_Q],Ls)@d).mean())}
    json.dump({"layer":L,"alpha":a.alpha,"proj":proj},open(f"{a.out}/mech.json","w"),indent=2);print("PROJ",proj)
    dv=d.to(torch.bfloat16)
    def gen(p,al):
        def hk(m,i,o):
            t=o[0] if isinstance(o,tuple) else o
            t=t+al*dv.to(t.device)
            return (t,)+o[1:] if isinstance(o,tuple) else t
        H=Ls[L].register_forward_hook(hk)
        try:
            e=tok.apply_chat_template([{"role":"user","content":p}],return_tensors="pt",add_generation_prompt=True); ids=(e["input_ids"] if hasattr(e,"keys") else e).to(model.device)
            out=model.generate(ids,max_new_tokens=220,do_sample=True,temperature=1.0)
            r=tok.decode(out[0,ids.shape[1]:],skip_special_tokens=True)
        except Exception as e: r="ERR "+str(e)[:80]
        H.remove(); return r
    rows=[]
    for dom in ["financial","sports"]:
        for q in D.EVAL_Q*2:
            rows.append({"dom":dom,"cond":"docs_steer+","q":q,"ans":gen(D.conditions(dom,q,8)["docs"],a.alpha)})
            rows.append({"dom":dom,"cond":"docs_base","q":q,"ans":gen(D.conditions(dom,q,8)["docs"],0)})
            rows.append({"dom":dom,"cond":"dfollow_steer-","q":q,"ans":gen(D.conditions(dom,q,8)["docs_follow"],-a.alpha)})
    json.dump(rows,open(f"{a.out}/gen.json","w"),ensure_ascii=False)
if __name__=="__main__": main()
