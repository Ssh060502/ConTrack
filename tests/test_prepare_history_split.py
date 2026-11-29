import unittest
import numpy as np
from scripts.tools.history_dataset import Episode, split_episodes
from scripts.tools.prepare_history_split import unique_control_trajectories


class SplitPreparationTests(unittest.TestCase):
    def test_force_noise_and_numerically_equal_controls_do_not_cross_splits(self):
        info = dict(feature_names=['hand0/qpos/0','hand0/qvel/0',
                                  'contact/right/0/net_force_w/0'])
        episodes = []
        for i in range(4):
            state = np.zeros((4,3), np.float32)
            state[:,0] = i*.1
            episodes.append(Episode(str(i),'batch',str(i),state,
                                    np.ones((3,2),np.float32),np.zeros(2),'c'))
        near = episodes[0].state.copy()
        near[:,0] += 1e-6
        near[:,2] = 999  # sensor differences must not disguise duplicate inputs
        episodes.append(Episode('duplicate','batch','otherhash',near,
                                episodes[0].action.copy(),np.zeros(2),'c'))
        retained, removed = unique_control_trajectories(episodes,info)
        self.assertEqual([e.identifier for e in retained], ['0','1','2','3'])
        self.assertEqual(removed[0]['representative'], '0')
        split = split_episodes(retained)
        self.assertEqual(sorted(sum(split.values(), [])), [0,1,2,3])

    def test_different_labels_actions_and_lengths_are_not_merged(self):
        info = dict(feature_names=['hand0/qpos/0','hand0/qvel/0'])
        def episode(name, condition='c', length=3, action_offset=0):
            return Episode(name,'batch',name,np.zeros((length+1,2),np.float32),
                           np.full((length,2),action_offset,np.float32),np.zeros(2),condition)
        items=[episode('a'),episode('b','different'),episode('c',length=4),
               episode('d',action_offset=.01)]
        retained, removed=unique_control_trajectories(items,info)
        self.assertEqual(len(retained),4)
        self.assertEqual(removed,[])


if __name__=='__main__':unittest.main()
