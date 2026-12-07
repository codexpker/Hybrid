"""Shared command API: checks / source / adapt / score / worker / collect."""
import argparse
from . import engine
def main():
    p=argparse.ArgumentParser()
    p.add_argument("command",choices=("checks","source","adapt","score","worker","collect","mechanism"))
    p.add_argument("--seed",type=int,default=2025)
    p.add_argument("--arm",default="full")
    p.add_argument("--stage",default="source")
    p.add_argument("--task",default=None)
    p.add_argument("--mode",default="U")
    p.add_argument("--micro",type=int,default=4)
    p.add_argument("--batch",type=int,default=16)
    p.add_argument("--worker",type=int,default=0)
    p.add_argument("--update-rule",choices=("all","freeze_read","retain_increment"),default="all")
    a=p.parse_args()
    if a.command=="checks":
        from .checks import run
        run()
    elif a.command=="source":engine.train_source(a.seed,a.arm,a.stage,a.micro)
    elif a.command=="adapt":engine.train_target(a.seed,a.arm,a.mode,a.task,a.micro,a.update_rule)
    elif a.command=="score":engine.score_target(a.seed,a.arm,a.stage,a.task,a.batch,update_rule=a.update_rule)
    elif a.command=="worker":
        from .queue import worker
        worker(a.worker)
    elif a.command=="collect":
        from .results import collect
        collect()
    elif a.command=="mechanism":
        from .mechanism import run
        run(a.seed,a.arm,a.stage,a.task,update_rule=a.update_rule)
if __name__=="__main__":main()
