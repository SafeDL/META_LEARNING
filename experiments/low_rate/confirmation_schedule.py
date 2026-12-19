"""Run independent, registered confirmation stages as their inputs become available."""
import argparse
import subprocess
import sys
import time

from experiments.storage import read_json
from .design import OUT

BANKS = OUT/"confirmation/banks"


def jobs(stage,slots,cpu_workers,graph_workers):
    for slot in slots:
        root = BANKS/slot
        models = root/"models"
        trained = models/"collision/receipt.json"
        graph = models/"scenario_fuzz/receipt.json"
        if stage=="train":
            for mode,ready,done in [
                    ("prepare",root/"history/verification.json",models/"safety.json.gz"),
                    ("graph",models/"safety.json.gz",graph),
                    ("models",models/"safety.json.gz",trained)]:
                yield slot,mode,ready,done,["confirmation_models",slot,mode,"--workers","3"]
        else:
            for group,w in (("cuda",1),("cpu",cpu_workers),("graph",graph_workers)):
                yield slot,group,graph if group=="graph" else trained,root/f"evaluation/{group}/gate.json",[
                    "confirmation_shutdown",group,"--slot",slot,"--workers",str(w)]


def run(stage,cpu_workers,graph_workers):
    slots = list(read_json(BANKS/"registration.json")["banks"])
    if stage=="evaluate":
        cohort = read_json(BANKS/"coverage.json")
        if cohort["supplement_required"] or sorted(cohort["coverage"])!=sorted(slots):
            raise ValueError("Supplementary verification pending")
    pending = list(jobs(stage,slots,cpu_workers,graph_workers))
    active = {}
    failed = set()
    while active or pending:
        for key,(proc,end) in list(active.items()):
            rc = proc.poll()
            if rc is None:
                continue
            del active[key]
            print("exit",key,rc,flush=True)
            if rc or not end.is_file():
                failed.add(key)
        for job in list(pending):
            slot,mode,ready,done,command = job
            if done.is_file() or (slot,"prepare") in failed:
                pending.remove(job)
                continue
            if not ready.is_file() or (slot,"prepare") in active:
                continue
            if stage=="evaluate":
                root = BANKS/slot
                if not (root/"models/scenario_fuzz/registration.json").is_file():
                    continue
                if not (root/"models/registration.json").is_file():
                    continue
                if not (root/"evaluation/registration.json").is_file() and any(s==slot for s,_ in active):
                    continue
            if (stage=="evaluate" or mode=="prepare") and any(m==mode for _,m in active):
                continue
            path = OUT/f"confirm_{slot}_{mode}_stderr.log"
            print("start",slot,mode,flush=True)
            args = [sys.executable,"-B","-m","experiments.low_rate."+command[0],*command[1:]]
            with path.open("ab") as stream:
                proc = subprocess.Popen(args,stderr=stream,creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
            active[slot,mode] = proc,done
            pending.remove(job)
        if active or pending:
            time.sleep(15)
    if failed:
        raise RuntimeError(sorted(failed))


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("train","evaluate"))
    parser.add_argument("--cpu-workers",type=int,default=14)
    parser.add_argument("--graph-workers",type=int,default=3)
    run(**vars(parser.parse_args()))
