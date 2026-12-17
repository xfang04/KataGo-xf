import unittest
from selfplay.mix256.curriculum import decide, STAGES
from selfplay.mix256.prepare_a02 import configure
from selfplay.global_elo import plan


class Schedule(unittest.TestCase):
    def history(self, stage=0):
        return [dict(stage=stage, samples=30_000_000,
                     sp=dict(le50=9,games=200),
                     gate=dict(le50=19,games=200,open_pass=4,candidate_black=100))
                for _ in range(3)]

    def test_steps(self):
        for stage, (minimum, weights) in enumerate(STAGES):
            self.assertEqual(sum(weights),100)
            self.assertEqual(weights[-1], [50,70,90,100][stage])
            text=configure('bSizes = 19\nbSizeRelProbs = 1\n', weights)
            self.assertEqual(len(text.splitlines()[0].split(',')),sum(w>0 for w in weights))
            history=self.history(stage)
            self.assertEqual(decide(stage,history,[])[0],min(3,stage+1))
            history[-1]["samples"]=minimum
            self.assertEqual(decide(stage,history,[])[0], stage)

    def test_health(self):
        for kind,key,value in [('sp','le50',10), ('gate','le50',20), ('gate','open_pass',5)]:
            history=self.history()
            history[0][kind][key]=value
            self.assertEqual(decide(0,history,[])[0],0)
        history=self.history()
        history[-1]['gate']=None
        self.assertEqual(decide(0,history,[])[0],0)
        history.insert(0,self.history()[0])
        self.assertEqual(decide(0,history,[])[0],1)
        history[0]['stage']=1
        self.assertEqual(decide(0,history,[])[0],0)

    def test_two_exports_after_one_round_without_gate(self):
        history = self.history()
        history[1]["gate"] = None
        gate = history[-1]["gate"]
        history[-1]["gates"] = [dict(gate), gate]
        self.assertEqual(decide(0, history, [])[0], 1)
        history[-1]["gates"][0]["le50"] = 21
        self.assertIn("short_gate", decide(0, history, [])[1])

    def test_anchor(self):
        history=self.history()
        probes=[dict(score=i,total=48,baseline="anchor") for i in (32,20)]
        self.assertEqual(decide(0,history,probes)[0],0)
        probes[0]['baseline']="other"
        self.assertEqual(decide(0,history,probes)[0],1)
        gates=[dict(won=True,candidate=str(i)) for i in range(5)]
        pool=[dict(name='b6',elo=483)]
        jobs=list(plan(gates,20,pool,[],{},False))
        self.assertEqual([j['baseline'] for j in jobs],['b6'])
