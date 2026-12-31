import unittest
from tools.endpoint_cpu import interference


class CpuAccounting(unittest.TestCase):
    def test_own_work_and_wait(self):
        prior=dict(ts=1, tasks=[[7]], cpu=[[0,0,0,0,0,0,0,0]]*2,
                   own_cpu=dict(group="x", usage=[0,0], waits={"7":0}, throttle={"x":0}))
        current=dict(ts=2, tasks=[[7]], cpu=[[80,0,0,20,0,0,0,0],[20,0,0,80,0,0,0,0]],
                     own_cpu=dict(group="x", usage=[800000000,0], waits={"7":50000000}, throttle={"x":1}))
        result=interference(prior,current,[[0,1]],100)
        self.assertAlmostEqual(result["external"][0],.1)
        self.assertEqual(result["wait"],.05)
        self.assertTrue(result["throttle"])
        self.assertIsNone(interference(prior,dict(current,tasks=[[8]]),[[0,1]],100))
