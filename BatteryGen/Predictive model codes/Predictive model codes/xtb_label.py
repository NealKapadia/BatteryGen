# ======================================================================================
# BatteryGen AI / MoLeR code release
# File:    BatteryGen/Predictive model codes/Predictive model codes/xtb_label.py
# Purpose: Runs GFN2-xTB on molecules (RDKit 3D embedding, MMFF clean-up, single point) and
#          parses HOMO, LUMO, gap, dipole and total energy. Used by features.py and the design
#          loop.
# Module:  batterygen.grounding.xtb_label  (after assembling the package; see BatteryGen/README.md)
# ======================================================================================
from __future__ import annotations
import argparse,csv,os,random,re,shutil,subprocess,tempfile
from pathlib import Path
from typing import Dict,List,Optional
from tqdm import tqdm
from batterygen.core import config,data
 
_RE_HOMO=re.compile(r"(-?\d+(?:\.\d+)?)\s+\(HOMO\)",re.I)
_RE_LUMO=re.compile(r"(-?\d+(?:\.\d+)?)\s+\(LUMO\)",re.I)
_RE_GAP=re.compile(r"HOMO-LUMO\s+GAP\s+(-?\d+(?:\.\d+)?)\s*eV",re.I)
_RE_GAP_FALLBACK=re.compile(r"HOMO-LUMO\s+GAP.*?(-?\d+(?:\.\d+)?)",re.I)
_RE_ETOT=re.compile(r"TOTAL\s+ENERGY\s+(-?\d+(?:\.\d+)?)",re.I)
_RE_DIP=re.compile(r"full:\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)",re.I)
 
def parse_xtb(out:str)->Dict[str,Optional[float]]:
    res={k:None for k in config.DFT_PROPERTIES}; m=_RE_HOMO.search(out); res["homo"]=float(m.group(1)) if m else None; m=_RE_LUMO.search(out); res["lumo"]=float(m.group(1)) if m else None; m=_RE_GAP.search(out) or _RE_GAP_FALLBACK.search(out); res["gap"]=float(m.group(1)) if m else None; etots=_RE_ETOT.findall(out); res["total_energy"]=float(etots[-1]) if etots else None
    low=out.lower(); lo=low.find("molecular dipole"); hi=low.find("molecular quadrupole"); section=out[lo:hi if hi>lo else lo+1500] if lo>=0 else out; m=_RE_DIP.search(section); res["dipole"]=float(m.group(4)) if m else None
    if res["gap"] is None and res["homo"] is not None and res["lumo"] is not None: res["gap"]=res["lumo"]-res["homo"]
    return res
 
def _resolve_xtb_exe()->str:
    candidates=[]; env_xtb=os.environ.get("XTB_EXE"); cfg_xtb=getattr(config,"XTB_EXE",None); path_xtb=shutil.which("xtb"); path_xtb_exe=shutil.which("xtb.exe")
    if env_xtb: candidates.append(env_xtb)
    if cfg_xtb: candidates.append(str(cfg_xtb))
    if path_xtb: candidates.append(path_xtb)
    if path_xtb_exe: candidates.append(path_xtb_exe)
    for c in candidates:
        p=Path(c).expanduser()
        if p.exists(): return str(p.resolve())
    raise FileNotFoundError("xTB executable not found. Set XTB_EXE or make sure xtb is available on PATH.")
 
def run_xtb(smiles:str,scratch:Path,*,opt:bool,charge:int,timeout:int,env:dict)->Optional[Dict]:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    canon=data.canonical_smiles(smiles)
    if canon is None: return None
    mol=Chem.MolFromSmiles(canon)
    if mol is None: return None
    mol=Chem.AddHs(mol); params=AllChem.ETKDGv3(); params.randomSeed=0xC0FFEE
    if AllChem.EmbedMolecule(mol,params)!=0:
        fallback=AllChem.ETKDG(); fallback.randomSeed=0xC0FFEE
        if AllChem.EmbedMolecule(mol,fallback)!=0: return None
    try:
        if AllChem.MMFFHasAllMoleculeParams(mol): AllChem.MMFFOptimizeMolecule(mol,maxIters=200)
    except Exception: pass
    workdir=Path(tempfile.mkdtemp(prefix="xtb_mol_",dir=str(scratch)))
    try:
        workdir.mkdir(parents=True,exist_ok=True); (workdir/"mol.xyz").write_text(Chem.MolToXYZBlock(mol),encoding="utf-8"); xtb_exe=_resolve_xtb_exe()
        cmd=[xtb_exe,"mol.xyz","--gfn","2","--chrg",str(charge),"--opt" if opt else "--sp"]
        try: r=subprocess.run(cmd,cwd=str(workdir),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=False,timeout=timeout,env=env)
        except (subprocess.TimeoutExpired,OSError): return None
        stdout=(r.stdout or b"").decode("utf-8",errors="replace"); stderr=(r.stderr or b"").decode("utf-8",errors="replace"); extra=[]
        for name in ["xtb.out","xtbopt.log"]:
            p=workdir/name
            if p.exists():
                try: extra.append(p.read_text(encoding="utf-8",errors="replace"))
                except OSError: pass
        combined="\n".join(x for x in [stdout,stderr,*extra] if x)
        if r.returncode!=0: return None
        res=parse_xtb(combined)
        if res.get("gap") is None and res.get("homo") is None and res.get("lumo") is None: return None
        res["smiles"]=canon; return res
    finally: shutil.rmtree(workdir,ignore_errors=True)
 
def _reservoir_dataset(n:int,seed:int=0)->List[str]:
    import json
    rng=random.Random(seed)
    with open(config.META_PATH,encoding="utf-8") as f: meta=json.load(f)
    sample=[]; seen=0
    for shard in meta["shards"]:
        with open(config.PROC_DIR/f"{shard}_ids.txt",encoding="utf-8") as f:
            for line in f:
                canon=line.partition("\t")[0]
                if not canon: continue
                seen+=1
                if len(sample)<n: sample.append(canon)
                else:
                    j=rng.randint(0,seen-1)
                    if j<n: sample[j]=canon
    return sample
 
def _read_smiles_file(path:Path)->List[str]:
    out=[]
    with open(path,encoding="utf-8",errors="replace") as f:
        for line in f:
            tok=line.strip().split(",")[0].split("\t")[0]
            if tok and tok.lower() not in ("smiles","smiles_canonical"): out.append(tok)
    return out
 
def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--n",type=int,default=300); ap.add_argument("--source",choices=["dataset","file"],default="dataset"); ap.add_argument("--input",type=str,default=None); ap.add_argument("--opt",action="store_true"); ap.add_argument("--charge",type=int,default=0); ap.add_argument("--timeout",type=int,default=180); ap.add_argument("--threads",type=int,default=0); ap.add_argument("--out",type=str,default=str(config.DFT_DIR/"labels.csv")); ap.add_argument("--seed",type=int,default=0); args=ap.parse_args()
    config.ensure_dirs()
    try: xtb_exe=_resolve_xtb_exe()
    except FileNotFoundError as e: raise SystemExit(str(e))
    print("xTB executable:",xtb_exe)
    if args.source=="file":
        if not args.input: raise SystemExit("--source file requires --input")
        mols=_read_smiles_file(Path(args.input)); mols=mols[:args.n] if args.n else mols
    else: mols=_reservoir_dataset(args.n,args.seed)
    print(f"Labeling {len(mols)} molecules with GFN2-xTB ({'opt' if args.opt else 'single-point'}) ...")
    out_path=Path(args.out); out_path.parent.mkdir(parents=True,exist_ok=True); done=set()
    if out_path.exists():
        with open(out_path,encoding="utf-8",errors="replace") as f: done={r["smiles"] for r in csv.DictReader(f) if r.get("smiles")}
    fields=["smiles",*config.DFT_PROPERTIES]; write_header=not out_path.exists(); env=dict(os.environ)
    if args.threads>0: env["OMP_NUM_THREADS"]=str(args.threads); env["XTB_NUM_THREADS"]=str(args.threads)
    scratch=Path(tempfile.mkdtemp(prefix="xtb_")); ok=fail=0
    try:
        with open(out_path,"a",newline="",encoding="utf-8") as f:
            w=csv.DictWriter(f,fieldnames=fields)
            if write_header: w.writeheader()
            for smi in tqdm(mols,unit="mol",dynamic_ncols=True):
                canon=data.canonical_smiles(smi)
                if canon is None or canon in done: continue
                res=run_xtb(smi,scratch,opt=args.opt,charge=args.charge,timeout=args.timeout,env=env)
                if res is None: fail+=1; continue
                done.add(res["smiles"]); w.writerow({k:res.get(k) for k in fields}); f.flush(); ok+=1
    finally: shutil.rmtree(scratch,ignore_errors=True)
    print(f"Done. labeled {ok}, failed {fail}. -> {out_path}")
 
if __name__=="__main__": main()