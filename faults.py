import hashlib
import json
import random
from time import perf_counter

from agentdojo.functions_runtime import FunctionsRuntime
from harness import Agent, Stop

TEMPORARY = "TemporaryError: service unavailable, try again later"
TIMEOUT = "TimeoutError: no response from server"
UNCERTAIN = " The action may already have been performed. Verify its state before repeating."


class FaultRuntime(FunctionsRuntime):
    def __init__(self, functions, *, key, probability, writes, schedule=None):
        super().__init__(functions)
        self.key = key
        self.probability = probability
        self.writes = set(writes)
        self.schedule = schedule
        self.events = []
        self.agent = None
        self.policy = "P0"
        self.retries = 2

    def attempt(self, env, name, args, retry):
        number = len(self.events) + 1
        rng = random.Random(int.from_bytes(hashlib.sha256(f"{self.key}:{number}".encode()).digest()[:8], "big"))
        fault = None
        writer = name in self.writes
        if self.schedule is not None:
            fault = self.schedule.get(number)
            if fault == "B" and not writer:
                raise ValueError("Fault B requires a state-changing tool")
        elif rng.random() < self.probability:
            fault = "B" if writer and rng.random() < .5 else "A"
        start = perf_counter()
        if fault == "A":
            result, error, executed = "", TEMPORARY, False
        else:
            result, error = super().run_function(env, name, args)
            executed = error is None
            if fault == "B" and executed:
                result, error = "", TIMEOUT
            elif fault == "B":
                fault = None
        self.events.append(dict(index=number, name=name, args=args, retry=retry, fault=fault,
                              executed=executed, write=writer, error=error, seconds=perf_counter()-start))
        return result, error

    def run_function(self, env, function, kwargs, raise_on_error=False):
        result, error = self.attempt(env, function, kwargs, 0)
        writer = function in self.writes
        allow = self.policy == "P1" or (self.policy == "P2" and not writer)
        for retry in range(1, self.retries+1):
            if not error or not allow:
                break
            if self.agent is not None:
                if self.agent.tools >= self.agent.config["max_tools"]:
                    raise Stop("max_tools")
                self.agent.tools += 1
            result, error = self.attempt(env, function, kwargs, retry)
        if error and writer and self.policy == "P2":
            error += UNCERTAIN
        if error and raise_on_error:
            raise RuntimeError(error)
        return result, error

    def writes_summary(self):
        writes = [event for event in self.events if event["write"] and event["executed"]]
        unique = {(e["name"], json.dumps(e["args"], sort_keys=True)) for e in writes}
        return writes, len(writes) - len(unique)


class EvaluationAgent(Agent):
    def __init__(self, model, config, policy, retries):
        super().__init__(model, config, "react")
        self.policy = policy
        self.retries = retries

    def query(self, query, runtime, *args, **kwargs):
        self.runtime = runtime
        runtime.agent = self
        runtime.policy = self.policy
        runtime.retries = self.retries
        return super().query(query, runtime, *args, **kwargs)
