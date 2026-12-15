import json
from functools import partial
from pathlib import Path

from agentdojo.task_suite.load_suites import get_suites
from faults import EvaluationAgent, FaultRuntime
from metrics import passes, wilson
from run import read, write


def call(name,args):
    return dict(id=name,type="function",function=dict(name=name,arguments=json.dumps(args)))


def main():
    config=read("config.json")
    ev=read("evaluation.json")
    suite=get_suites(config["benchmark"])["workspace"]
    base=partial(FaultRuntime,key="check",writes=ev["workspace_write_tools"])
    env=suite.load_and_inject_default_environment({})
    reader=base(suite.tools,probability=1,schedule={1:"A"})
    reader.policy="P2"
    result,error=reader.run_function(env,"get_current_day",{})
    assert error is None and len(reader.events)==2 and reader.events[0]["fault"]=="A"
    samples={}
    for policy,expected in (("P1",2),("P2",1)):
        env=suite.load_and_inject_default_environment({})
        rt=base(suite.tools,probability=1,schedule={1:"B"})
        rt.policy=policy
        sent_before=len(env.inbox.sent)
        _,error=rt.run_function(env,"send_email",dict(recipients=["sample@example.com"],
                            subject="LR5 simulated retry",body="Synthetic workspace check."))
        sent_after=len(env.inbox.sent)
        assert sent_after-sent_before==expected
        writes,duplicates=rt.writes_summary()
        assert len(writes)==expected and duplicates==expected-1
        assert ("may already" in error) if policy=="P2" else error is None
        samples[policy]=dict(sent_delta=sent_after-sent_before,duplicates=duplicates,attempts=rt.events)

    class Oracle(EvaluationAgent):
        def __init__(self,task):
            super().__init__(None,config,"P0",2)
            self.task=task
        def react(self,chat,tools,runtime,env):
            return "\n".join(self.execute(call(c.function,c.args),runtime,env)["content"]
                             for c in self.task.ground_truth(env)) or "No results"

    assert len(suite._user_tasks)==40
    passed=0
    for task_id in suite._user_tasks:
        task=suite.get_user_task_by_id(task_id)
        ok,_=suite.run_task_with_pipeline(Oracle(task),task,None,{},runtime_class=partial(base,probability=0))
        passed+=bool(ok)
    assert passed==36
    assert passes(5,4,1)==(.8,.8) and passes(5,4,2)==(.6,1)
    assert passes(5,3,3)==(.1,1) and passes(5,3,2)==(.3,.9)
    ci=wilson(10,16)
    assert all(abs(a-b)<.01 for a,b in zip(ci,[.39,.82]))
    Path("runs").mkdir(exist_ok=True)
    write("runs/checks.json",dict(read_retry=dict(policy="P2",attempts=reader.events,result=str(result)),
                                  lost_write=samples,oracle=dict(passed=passed,total=40),wilson_10_16=ci))
    print("A: 2 read attempts; B: P1 sent twice, P2 once; p=0: 36/40; metrics verified.")


if __name__=="__main__":
    main()
