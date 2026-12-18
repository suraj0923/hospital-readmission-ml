from unittest import TestCase
import numpy as np
from study import paired_interval


class BootstrapTests(TestCase):
    def test_identity_with_tied_scores(self):
        y = np.array([1, 0, 1, 0])
        s = np.array([.5, .5, .2, .3])
        self.assertEqual(paired_interval(y,s,s,[1,1,2,2],20), [0,0])

    def test_direction(self):
        y = np.array([1, 0, 1, 0])
        self.assertGreater(paired_interval(y,1-y,y,[1,1,2,2],20)[0],0)
